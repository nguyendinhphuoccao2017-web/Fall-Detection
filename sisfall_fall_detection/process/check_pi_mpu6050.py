"""Check MPU6050/MPU6500 sampling on the Pi and optionally record a pilot CSV."""

import argparse
import csv
import errno
import json
import math
import os
import platform
import re
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile


REGISTERS = {
    "WHO_AM_I": 0x75,
    "PWR_MGMT_1": 0x6B,
    "PWR_MGMT_2": 0x6C,
    "CONFIG": 0x1A,
    "SMPLRT_DIV": 0x19,
    "ACCEL_CONFIG": 0x1C,
    "GYRO_CONFIG": 0x1B,
    "INT_ENABLE": 0x38,
}
MPU6500_REGISTERS = {**REGISTERS, "ACCEL_CONFIG2": 0x1D}
SENSOR_MODELS = {0x68: "MPU6050", 0x70: "MPU6500"}
ACCEL_RANGES = (2, 4, 8, 16)
GYRO_RANGES = (250, 500, 1000, 2000)
GYRO_SCALES = (131.0, 65.5, 32.8, 16.4)


class I2CTransferError(OSError):
    def __init__(self, phase, error):
        super().__init__(error.errno, error.strerror or str(error))
        self.phase = phase


def configuration(registers):
    accel = (registers["ACCEL_CONFIG"] >> 3) & 3
    gyro = (registers["GYRO_CONFIG"] >> 3) & 3
    dlpf = registers["CONFIG"] & 7
    divisor = 1 + registers["SMPLRT_DIV"]
    if "ACCEL_CONFIG2" in registers:
        # On the MPU6500, the divider applies to the 1 kHz filtered mode.
        gyro_filtered = (registers["GYRO_CONFIG"] & 3) == 0 and 0 < dlpf < 7
        accel_filtered = (registers["ACCEL_CONFIG2"] & 8) == 0
        nominal_hz = 1000 / divisor if gyro_filtered and accel_filtered else None
    else:
        internal_hz = 8000 if dlpf == 0 else 1000
        nominal_hz = None if dlpf == 7 else internal_hz / divisor
    return {
        "registers": {name: f"0x{value:02x}" for name, value in registers.items()},
        "sleep": bool(registers["PWR_MGMT_1"] & 0x40),
        "accelerometer_range_g": ACCEL_RANGES[accel],
        "accelerometer_lsb_per_g": 32768 / ACCEL_RANGES[accel],
        "gyro_range_dps": GYRO_RANGES[gyro],
        "gyro_lsb_per_dps": GYRO_SCALES[gyro],
        "dlpf_cfg": dlpf,
        "nominal_output_hz": nominal_hz,
    }


def summarize(rows, accel_scale, gyro_scale):
    if not rows:
        return {"rows": 0}
    magnitudes = [math.hypot(*row[:3]) / accel_scale for row in rows]
    return {
        "rows": len(rows),
        "accel_norm_g_min_median_max": [round(x, 4) for x in (min(magnitudes), statistics.median(magnitudes), max(magnitudes))],
        "accel_axis_mean_g": [round(statistics.mean(row[i] for row in rows) / accel_scale, 4) for i in range(3)],
        "gyro_axis_mean_dps": [round(statistics.mean(row[i] for row in rows) / gyro_scale, 3) for i in range(3, 6)],
        "peak_abs_raw_per_axis": [max(abs(row[i]) for row in rows) for i in range(6)],
        "rows_at_adc_limits": sum(any(x in (-32768, 32767) for x in row) for row in rows),
        "identical_consecutive_rows": sum(a == b for a, b in zip(rows, rows[1:])),
    }


def measure(bus, address, seconds, settings, *, data_ready, poll_hz=200, read_burst=None, capture=None):
    if read_burst is None:
        read_burst = bus.read_i2c_block_data
    period = 1 / poll_hz
    rows, times = [], []
    attempts = Counter()
    failures = Counter()
    transfer_failures = Counter()
    skipped_slots = 0
    planned_slots = round(seconds * poll_hz)
    start = time.monotonic()
    end = start + seconds
    deadline = start
    if capture is not None:
        capture.update(start_ns=round(start * 1e9), slots=planned_slots, sample_period_ns=round(period * 1e9), events={})
    while time.monotonic() < end and (data_ready or attempts["sample_burst"] + skipped_slots < planned_slots):
        try:
            if data_ready:
                stage = "int_status"
                attempts[stage] += 1
                if not (bus.read_byte_data(address, 0x3A) & 1):
                    time.sleep(0.00035)
                    continue
            stage = "sample_burst"
            slot = attempts[stage] + skipped_slots
            attempts[stage] += 1
            buffer = read_burst(address, 0x3B, 14)
            sample = struct.unpack(">hhhhhhh", bytes(buffer))
            completed = time.monotonic()
            axes = sample[:3] + sample[4:]
            times.append(completed)
            rows.append(axes)
            if capture is not None:
                capture["events"][slot] = (round(completed * 1e9), "ok", "", "", axes)
        except (OSError, struct.error) as exc:
            reason = "invalid_sample_length"
            if isinstance(exc, OSError):
                reason = errno.errorcode.get(exc.errno, f"errno_{exc.errno}")
            failures[(stage, reason)] += 1
            if isinstance(exc, I2CTransferError):
                transfer_failures[(exc.phase, reason)] += 1
            if capture is not None:
                capture["events"][slot] = (
                    round(time.monotonic() * 1e9), "read_error", reason, getattr(exc, "phase", stage), (None,) * 6,
                )
            if data_ready:
                time.sleep(period)
        if not data_ready:
            deadline += period
            late = min(time.monotonic(), end) - deadline
            if late > 0:
                remaining_slots = planned_slots - attempts["sample_burst"] - skipped_slots
                missed = min(math.ceil(late / period), remaining_slots)
                skipped_slots += missed
                deadline += missed * period
            time.sleep(max(0, deadline - time.monotonic()))

    result = summarize(rows, settings["accelerometer_lsb_per_g"], settings["gyro_lsb_per_dps"])
    result["i2c_read_errors"] = sum(failures.values())
    result["read_attempts"] = dict(attempts)
    result["read_errors_by_operation"] = {
        stage: {reason: count for (op, reason), count in failures.items() if op == stage}
        for stage in attempts
    }
    if transfer_failures:
        result["read_errors_by_transfer_phase"] = {
            phase: {reason: count for (step, reason), count in transfer_failures.items() if step == phase}
            for phase in sorted({step for step, _ in transfer_failures})
        }
    if not data_ready:
        result.update(scheduled_poll_hz=poll_hz, scheduled_slots_skipped=planned_slots - attempts["sample_burst"])
    if len(times) >= 2:
        gaps = [b - a for a, b in zip(times, times[1:])]
        ordered = sorted(gaps)
        p95 = ordered[math.ceil(0.95 * len(ordered)) - 1]
        gap_count = sum(x > 1.5 * period for x in gaps)
        result.update(
            measured_hz=round((len(times) - 1) / (times[-1] - times[0]), 3),
            interval_ms_median_p95_max=[round(1000 * x, 3) for x in (statistics.median(gaps), p95, max(gaps))],
            long_gap_threshold_ms=round(1.5 * period * 1000, 3),
            long_gap_count=gap_count,
        )
        if poll_hz == 200:
            result["intervals_over_7_5_ms"] = gap_count
    return result


def save_pilot_csv(path, capture, report):
    """Publish a complete CSV without overwriting an existing trial."""
    settings = report["trial_configuration"]
    metadata = (
        report["sensor_model"], report["device"], report["i2c_adapter"]["driver"],
        settings["nominal_output_hz"], settings["accelerometer_lsb_per_g"], settings["gyro_lsb_per_dps"],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            writer = csv.writer(file)
            writer.writerow((
                "sample_index", "scheduled_monotonic_ns", "read_complete_monotonic_ns", "status", "error", "error_phase",
                "ax_raw", "ay_raw", "az_raw", "gx_raw", "gy_raw", "gz_raw",
                "sensor_model", "i2c_device", "i2c_driver", "nominal_hz", "accel_lsb_per_g", "gyro_lsb_per_dps",
            ))
            for index in range(capture["slots"]):
                scheduled = capture["start_ns"] + index * capture["sample_period_ns"]
                completed, status, error, phase, axes = capture["events"].get(index, (None, "skipped", "", "", (None,) * 6))
                writer.writerow((index, scheduled, completed, status, error, phase, *axes, *metadata))
            file.flush()
            os.fsync(file.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"path": str(path), "planned_rows": capture["slots"]}


def sample_file(path, settings):
    rows = []
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            fields = line.strip().removesuffix(";").split(",")
            if len(fields) != 6:
                raise ValueError(f"{path.name}:{number}: expected six raw columns, got {len(fields)}")
            row = tuple(int(x) for x in fields)
            if any(not -32768 <= x <= 32767 for x in row):
                raise ValueError(f"{path.name}:{number}: sample outside int16 range")
            rows.append(row)
    return {
        "filename": path.name,
        "scope": "Six-column raw file. Physical values assume the active sensor ranges; timestamps are unavailable.",
        **summarize(rows, settings["accelerometer_lsb_per_g"], settings["gyro_lsb_per_dps"]),
    }


def occupants(device):
    if shutil.which("fuser") is None:
        return None
    result = subprocess.run(["fuser", str(device)], capture_output=True, text=True, timeout=3)
    return [int(word) for word in result.stdout.split() if word.isdigit()]


def adapter_info(adapter):
    info = {"name": None, "driver": None, "configured_scl_hz": None}
    try:
        info["name"] = (adapter / "name").read_text().strip()
    except OSError:
        pass
    controller = adapter / "device"
    controller_parent = adapter.resolve().parent
    for candidate in (controller, controller_parent):
        driver = candidate / "driver"
        if driver.is_symlink():
            info["driver"] = driver.resolve().name
            break
    for node in (adapter / "of_node", controller / "of_node"):
        try:
            frequency = (node / "clock-frequency").read_bytes()
        except OSError:
            continue
        if len(frequency) == 4:
            info["configured_scl_hz"] = int.from_bytes(frequency, "big")
            break
    return info


@contextmanager
def temporary_gpio_i2c(report):
    devices = Path("/sys/bus/i2c/devices")
    hardware = devices / "i2c-1"
    software_number = 42
    software = devices / f"i2c-{software_number}"
    software_device = Path(f"/dev/i2c-{software_number}")
    hardware_device = Path("/dev/i2c-1")
    controller = hardware.resolve(strict=True).parent
    driver_link = controller / "driver"
    driver = driver_link.resolve(strict=True)
    if driver.name != "i2c-bcm2835" or not controller.name.endswith(".i2c"):
        raise RuntimeError("GPIO I2C test requires the BCM2835 controller on bus 1")
    if software.exists() or software_device.exists():
        raise RuntimeError(f"I2C bus {software_number} is already in use")
    clients = [path.name for path in devices.glob("1-*") if re.fullmatch(r"1-[0-9a-f]{4}", path.name)]
    if clients:
        raise RuntimeError(f"Bus 1 has kernel-managed clients: {', '.join(clients)}")

    subprocess.run(["sudo", "-v"], check=True)
    users = subprocess.run(["sudo", "-n", "fuser", str(hardware_device)], capture_output=True, text=True, timeout=5)
    if users.returncode != 1 or users.stdout.strip() or users.stderr.strip():
        raise RuntimeError("Could not confirm bus 1 is idle; stop its applications and check fuser")

    def privileged(*args, data=None):
        result = subprocess.run(["sudo", "-n", *args], input=data, capture_output=True, text=True, timeout=15)
        if result.returncode:
            raise RuntimeError(f"{' '.join(args)}: {result.stderr.strip() or result.stdout.strip() or result.returncode}")
        return result.stdout

    def overlays():
        return re.findall(r"(?m)^\s*(\d+):[ \t]+([\w-]+)", privileged("dtoverlay", "-l"))

    before = overlays()
    if any(name == "i2c-gpio" for _, name in before):
        raise RuntimeError("A runtime i2c-gpio overlay is already active")
    info = report["gpio_i2c_test"] = {"hardware_bus": 1, "software_bus": software_number,
                                     "pins_bcm": {"sda": 2, "scl": 3}, "delay_us": 2, "restore_errors": []}
    added = False

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGHUP, signal.SIGTERM)}
    try:
        privileged("tee", str(driver / "unbind"), data=controller.name + "\n")
        if driver_link.is_symlink():
            raise RuntimeError("The hardware controller is still bound")
        added = True
        privileged("dtoverlay", "i2c-gpio", f"bus={software_number}", "i2c_gpio_sda=2", "i2c_gpio_scl=3", "i2c_gpio_delay_us=2")
        for _ in range(50):
            if os.access(software_device, os.R_OK | os.W_OK) and adapter_info(software)["driver"] == "i2c-gpio":
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(f"The i2c-gpio adapter did not become accessible at {software_device}")
        yield software_number
    finally:
        if added:
            try:
                current = overlays()
                if len(current) == len(before) + 1 and current[:-1] == before and current[-1][1] == "i2c-gpio":
                    privileged("dtoverlay", "-r", current[-1][0])
                elif current != before:
                    raise RuntimeError("The overlay stack changed; cannot safely remove the test overlay")
                if overlays() != before or software.exists():
                    raise RuntimeError("The software adapter was not removed")
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                info["restore_errors"].append(str(exc))
        if not info["restore_errors"] and not driver_link.is_symlink():
            try:
                privileged("tee", str(driver / "bind"), data=controller.name + "\n")
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                info["restore_errors"].append(str(exc))
        info["hardware_restored"] = driver_link.is_symlink() and hardware.exists()
        if not info["hardware_restored"] and not info["restore_errors"]:
            info["restore_errors"].append("The hardware adapter did not return on bus 1")
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def kernel_i2c_debug(report):
    parameter = Path("/sys/module/i2c_bcm2835/parameters/debug")
    if report["i2c_adapter"]["driver"] != "i2c-bcm2835" or not parameter.is_file():
        raise RuntimeError("The i2c-bcm2835 runtime debug parameter is unavailable on this Pi")
    original = parameter.read_text().strip()
    info = report["kernel_i2c_debug"] = {"original_level": int(original)}
    subprocess.run(["sudo", "-v"], check=True)
    since = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
    change_level = int(original) == 0
    write_level = ["sudo", "-n", "tee", str(parameter)]

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGHUP, signal.SIGTERM)}
    try:
        if change_level:
            subprocess.run(write_level, input="1\n", text=True, stdout=subprocess.DEVNULL, check=True)
        yield
    finally:
        try:
            if change_level:
                subprocess.run(write_level, input=original + "\n", text=True, stdout=subprocess.DEVNULL, check=True)
            info["restored_level"] = int(parameter.read_text().strip())
            if info["restored_level"] != info["original_level"]:
                info["restore_error"] = "Driver debug level did not match its original value"
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            info["restore_error"] = str(exc)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        try:
            log = subprocess.run(
                ["sudo", "-n", "journalctl", "-k", "--since", since, "--no-pager", "-o", "cat"],
                capture_output=True, text=True, check=True, timeout=10,
            )
            masks = Counter(
                int(value, 16) for value in re.findall(
                    r"(?m)^.*\bi2c-bcm2835\b[^\n]*i2c transfer failed: (?:0x)?([0-9a-fA-F]+)\b", log.stdout
                )
            )
            info["status_counts"] = {f"0x{mask:x}": count for mask, count in masks.items()}
        except (OSError, subprocess.SubprocessError) as exc:
            info["log_error"] = str(exc)


def register_operation(action, stage, name, register, retries=None):
    for attempt in range(1, 4):
        try:
            return action()
        except OSError as exc:
            reason = errno.errorcode.get(exc.errno, f"errno_{exc.errno}")
            if retries is None or attempt == 3 or reason not in {"EIO", "EREMOTEIO", "ETIMEDOUT", "EAGAIN"}:
                raise OSError(exc.errno, f"{stage} {name} (0x{register:02x}): {exc.strerror or exc}") from exc
            retries.append({"stage": stage, "register": name, "attempt": attempt, "error": reason})
            time.sleep(0.01)


def read_register_byte(bus, address, register, read_registers):
    if read_registers is None:
        return bus.read_byte_data(address, register)
    return read_registers(address, register, 1)[0]


def snapshot(bus, address, register_map, *, read_registers=None, stage="read configuration", retries=None):
    return {
        name: register_operation(
            lambda: read_register_byte(bus, address, register, read_registers), stage, name, register, retries,
        )
        for name, register in register_map.items()
    }


def identify_sensor(bus, bus_number, report, *, read_registers=None, retries=None):
    checks = report["identity_checks"] = {}
    for address in (0x68, 0x69):
        check = checks[f"0x{address:02x}"] = {}
        driver = Path(f"/sys/bus/i2c/devices/{bus_number}-{address:04x}/driver")
        if driver.is_symlink():
            check["kernel_driver"] = driver.resolve().name
        try:
            register = REGISTERS["WHO_AM_I"]
            who = register_operation(
                lambda: read_register_byte(bus, address, register, read_registers),
                f"identify at 0x{address:02x}", "WHO_AM_I", register, retries,
            )
        except OSError as exc:
            check.update(status="read_error", errno=exc.errno, errno_name=errno.errorcode.get(exc.errno), detail=str(exc))
            continue

        check["who_am_i"] = f"0x{who:02x}"
        model = SENSOR_MODELS.get(who)
        if model is not None:
            check.update(status="match", sensor_model=model)
            return address, model
        check["status"] = "unexpected_id"

    raise RuntimeError("MPU6050 or MPU6500 identity was not confirmed; see identity_checks for both addresses")


def compare_transfers(bus, address, seconds, expected_id):
    """Alternate reads of a stable register with and without a repeated START."""
    register = REGISTERS["WHO_AM_I"]
    attempts = Counter()
    matches = Counter()
    failures = {"repeated_start": Counter(), "separate_stop": Counter()}
    unexpected = {method: Counter() for method in failures}
    # ABBA balances ordering while the bus and electrical conditions are shared.
    order = ("repeated_start", "separate_stop", "separate_stop", "repeated_start")
    index = 0
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        method = order[index % len(order)]
        index += 1
        attempts[method] += 1
        operation = "read_byte_data"
        try:
            if method == "repeated_start":
                value = bus.read_byte_data(address, register)
            else:
                # A single byte selects the register address without writing register data.
                operation = "set_register_pointer"
                bus.write_byte(address, register)
                operation = "read_byte"
                value = bus.read_byte(address)
        except OSError as exc:
            reason = errno.errorcode.get(exc.errno, f"errno_{exc.errno}")
            failures[method][f"{operation}:{reason}"] += 1
        else:
            if value == expected_id:
                matches[method] += 1
            else:
                unexpected[method][f"0x{value:02x}"] += 1
        time.sleep(0.005)

    return {
        "register": f"0x{register:02x}",
        "expected_value": f"0x{expected_id:02x}",
        "methods": {
            method: {
                "attempts": attempts[method],
                "valid_reads": matches[method],
                "i2c_errors": sum(failures[method].values()),
                "errors_by_operation": dict(failures[method]),
                "unexpected_values": dict(unexpected[method]),
            }
            for method in failures
        },
    }


def raw_register_reader(bus, *, split_transfer):
    try:
        from smbus2 import i2c_msg
    except ImportError as exc:
        raise RuntimeError("The raw sample burst test requires the smbus2 module on the Pi") from exc
    if not hasattr(bus, "i2c_rdwr"):
        raise RuntimeError("The raw sample burst test requires an smbus2 bus with i2c_rdwr")

    def read_registers(device_address, register, length):
        pointer = i2c_msg.write(device_address, [register])
        message = i2c_msg.read(device_address, length)
        if split_transfer:
            try:
                bus.i2c_rdwr(pointer)
            except OSError as exc:
                raise I2CTransferError("write_register_pointer", exc) from exc
            try:
                bus.i2c_rdwr(message)
            except OSError as exc:
                raise I2CTransferError("read_bytes", exc) from exc
        else:
            bus.i2c_rdwr(pointer, message)
        return bytes(message)

    return read_registers


def measure_sample_burst(bus, address, seconds, settings, *, read_registers, retries=None, capture=None):
    validation = {}
    for register_name in ("WHO_AM_I", "CONFIG"):
        expected = settings["registers"][register_name]
        register = REGISTERS[register_name]
        try:
            value = register_operation(
                lambda: read_registers(address, register, 1), "validate burst reader", register_name, register, retries,
            )
        except OSError as exc:
            validation[register_name] = {"expected": expected, "error": str(exc)}
        else:
            validation[register_name] = {"expected": expected, "actual": f"0x{value.hex()}"}

    result = {"validation": validation}
    if all(entry.get("actual") == entry["expected"] for entry in validation.values()):
        if capture is not None:
            if capture.get("start_on_enter"):
                with open("/dev/tty", encoding="utf-8") as terminal:
                    print("Pilot recording ready. Press Enter to start.", file=sys.stderr, flush=True)
                    if not terminal.readline():
                        raise RuntimeError("The terminal closed before recording started")
            else:
                print("Pilot recording starts in 3 seconds.", file=sys.stderr, flush=True)
                time.sleep(3)
            print("Recording started.", file=sys.stderr, flush=True)
        result["poll"] = measure(bus, address, seconds, settings, data_ready=False, read_burst=read_registers, capture=capture)
    return result


def probe(bus, address, register_map, original, seconds, report, *, compare_poll_hz=None, compare_odr_hz=None,
          compare_burst=False, split_reader=None, capture=None):
    trial = {"PWR_MGMT_1": 1, "PWR_MGMT_2": 0, "CONFIG": 3, "SMPLRT_DIV": 4,
             "ACCEL_CONFIG": 0x18, "GYRO_CONFIG": 0x18}
    if "ACCEL_CONFIG2" in register_map:
        # Enable the MPU6500 accelerometer's separate 41 Hz low-pass filter.
        trial["ACCEL_CONFIG2"] = (original["ACCEL_CONFIG2"] & 0xF0) | 0x03
    trial["INT_ENABLE"] = 1
    updated = []
    retries = report.setdefault("setup_retries", []) if split_reader is not None else None
    try:
        for name, value in trial.items():
            updated.append(name)
            register = register_map[name]
            register_operation(lambda: bus.write_byte_data(address, register, value), "write trial", name, register, retries)
        settings = configuration(snapshot(
            bus, address, register_map, read_registers=split_reader, stage="read trial", retries=retries,
        ))
        report["trial_configuration"] = settings
        if settings["nominal_output_hz"] != 200 or any(
            int(settings["registers"][name], 16) != value for name, value in trial.items()
        ):
            raise RuntimeError("200 Hz configuration readback did not match")
        time.sleep(0.15)
        if split_reader is not None:
            result = measure_sample_burst(
                bus, address, seconds, settings, read_registers=split_reader, retries=retries, capture=capture,
            )
            report["split_burst_validation"] = result
            if "poll" not in result:
                raise RuntimeError("Split burst register validation failed")
            return
        bus.read_byte_data(address, 0x3A)
        report["mpu_data_ready_poll"] = measure(bus, address, seconds, settings, data_ready=True)
        report["pi_scheduled_poll"] = measure(bus, address, seconds, settings, data_ready=False)
        if compare_poll_hz is not None:
            report["pi_compare_poll"] = measure(bus, address, seconds, settings, data_ready=False, poll_hz=compare_poll_hz)
        if compare_burst:
            comparison = report["sample_burst_comparison"] = {}
            for name, split in (("repeated_start", False), ("separate_stop", True)):
                reader = raw_register_reader(bus, split_transfer=split)
                comparison[name] = measure_sample_burst(bus, address, seconds, settings, read_registers=reader)
        if compare_odr_hz is not None:
            # Change the sensor divider only. Keep the Pi's read schedule at 200 Hz.
            divider = 1000 // compare_odr_hz - 1
            divider_register = register_map["SMPLRT_DIV"]
            bus.write_byte_data(address, divider_register, divider)
            if bus.read_byte_data(address, divider_register) != divider:
                raise RuntimeError(f"{compare_odr_hz} Hz sensor divider readback did not match")
            time.sleep(0.15)
            report["pi_compare_odr"] = {
                "imu_nominal_output_hz": compare_odr_hz,
                "smplrt_div": f"0x{divider:02x}",
                **measure(bus, address, seconds, settings, data_ready=False),
            }
    finally:
        errors = []
        for name in reversed(updated):
            register = register_map[name]
            try:
                register_operation(
                    lambda: bus.write_byte_data(address, register, original[name]), "restore", name, register, retries,
                )
            except OSError as exc:
                errors.append(f"{name}: {exc}")
        try:
            restored = snapshot(bus, address, register_map, read_registers=split_reader, stage="verify restore", retries=retries)
            errors.extend(f"{name}: restore readback mismatch" for name in updated if restored[name] != original[name])
        except OSError as exc:
            errors.append(f"Restore readback: {exc}")
        report["restore_errors"] = errors


def check_bus(args, report, number, *, capture=None):
    device = Path(f"/dev/i2c-{number}")
    report["device"] = str(device)
    if not os.access(device, os.R_OK | os.W_OK):
        raise RuntimeError(f"Missing or inaccessible I2C device {device}")
    report["i2c_adapter"] = adapter_info(Path(f"/sys/bus/i2c/devices/i2c-{number}"))
    report["bus_users"] = occupants(device)
    if report["bus_users"]:
        raise RuntimeError("An application is already using the I2C bus; stop its collection before this check")
    try:
        from smbus2 import SMBus
    except ImportError:
        from smbus import SMBus

    bus = SMBus(number)
    try:
        split_reader = raw_register_reader(bus, split_transfer=True) if args.validate_split_burst else None
        retries = report.setdefault("setup_retries", []) if split_reader is not None else None
        address, model = identify_sensor(bus, number, report, read_registers=split_reader, retries=retries)
        report["address"] = f"0x{address:02x}"
        report["sensor_model"] = model
        if args.compare_transfer:
            expected_id = int(report["identity_checks"][report["address"]]["who_am_i"], 16)
            report["transfer_comparison"] = compare_transfers(bus, address, args.seconds, expected_id)
        else:
            register_map = MPU6500_REGISTERS if model == "MPU6500" else REGISTERS
            original = snapshot(bus, address, register_map, read_registers=split_reader, stage="read original", retries=retries)
            settings = configuration(original)
            report["original_configuration"] = settings
            if args.probe_200hz or args.validate_split_burst:
                debug = kernel_i2c_debug(report) if args.kernel_debug else nullcontext()
                with debug:
                    probe(
                        bus, address, register_map, original, args.seconds, report,
                        compare_poll_hz=args.compare_poll_hz, compare_odr_hz=args.compare_odr_hz,
                        compare_burst=args.compare_burst, split_reader=split_reader, capture=capture,
                    )
            elif not settings["sleep"]:
                report["pi_scheduled_poll"] = measure(bus, address, args.seconds, settings, data_ready=False)
            if args.sample:
                report["existing_sample"] = sample_file(args.sample, settings)
    finally:
        bus.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bus", type=int, default=1)
    parser.add_argument(
        "--seconds", type=int, default=6, metavar="SECONDS",
        help="duration from 2 to 60 seconds, or up to 100 seconds with --record-pilot",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--probe-200hz", action="store_true", help="temporarily set the documented 200 Hz configuration and restore it")
    modes.add_argument("--compare-transfer", action="store_true", help="compare register reads with a repeated START or a separate STOP")
    modes.add_argument("--validate-split-burst", action="store_true", help="test only the 200 Hz 14-byte burst with a separate STOP")
    parser.add_argument("--compare-poll-hz", type=int, choices=(50, 100), help="add a slower Pi read test while the IMU stays at 200 Hz")
    parser.add_argument("--compare-odr-hz", type=int, choices=(50, 100), help="lower the IMU output rate while the Pi continues reading at 200 Hz")
    parser.add_argument("--compare-burst", action="store_true", help="compare 14-byte sample reads with a repeated START or a separate STOP")
    parser.add_argument("--kernel-debug", action="store_true", help="capture i2c-bcm2835 error status during the probe using sudo")
    parser.add_argument("--gpio-i2c-test", action="store_true", help="temporarily use i2c-gpio on BCM pins 2 and 3 instead of hardware bus 1")
    parser.add_argument("--record-pilot", type=Path, metavar="CSV", help="save the split-burst pilot with timestamps and missing slots")
    parser.add_argument("--start-on-enter", action="store_true", help="wait for Enter after preparing the pilot recording")
    parser.add_argument("--sample", type=Path, help="review an existing six-column raw recording")
    args = parser.parse_args()
    if args.compare_poll_hz is not None and not args.probe_200hz:
        parser.error("--compare-poll-hz requires --probe-200hz")
    if args.compare_odr_hz is not None and not args.probe_200hz:
        parser.error("--compare-odr-hz requires --probe-200hz")
    if args.compare_burst and not args.probe_200hz:
        parser.error("--compare-burst requires --probe-200hz")
    if args.kernel_debug and not (args.probe_200hz or args.validate_split_burst):
        parser.error("--kernel-debug requires --probe-200hz or --validate-split-burst")
    if args.gpio_i2c_test and (not args.validate_split_burst or args.bus != 1 or args.kernel_debug):
        parser.error("--gpio-i2c-test requires --validate-split-burst on bus 1 without --kernel-debug")
    if args.record_pilot is not None and not args.validate_split_burst:
        parser.error("--record-pilot requires --validate-split-burst")
    if args.start_on_enter and args.record_pilot is None:
        parser.error("--start-on-enter requires --record-pilot")
    max_seconds = 100 if args.record_pilot is not None else 60
    if not 2 <= args.seconds <= max_seconds:
        parser.error(f"--seconds must be between 2 and {max_seconds} in this mode")
    if args.compare_transfer and args.sample is not None:
        parser.error("--sample cannot be combined with --compare-transfer")
    report = {"device": f"/dev/i2c-{args.bus}", "board": None}
    try:
        capture = None
        if args.record_pilot is not None:
            pilot_path = args.record_pilot.expanduser().absolute()
            if pilot_path.suffix.lower() != ".csv":
                raise ValueError("Pilot output must use a .csv extension")
            if pilot_path.exists() or pilot_path.is_symlink():
                raise FileExistsError(f"Pilot output already exists: {pilot_path}")
            capture = {"start_on_enter": args.start_on_enter}
        model = Path("/proc/device-tree/model")
        if model.exists():
            report["board"] = model.read_text().strip("\0\n")
        if shutil.which("vcgencmd"):
            health = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=3)
            report["power_flags"] = health.stdout.strip() or None
        report["kernel_release"] = platform.release()
        bus_context = temporary_gpio_i2c(report) if args.gpio_i2c_test else nullcontext(args.bus)
        with bus_context as bus_number:
            check_bus(args, report, bus_number, capture=capture)
        if capture is not None:
            report["pilot_recording"] = save_pilot_csv(pilot_path, capture, report)
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        report["error"] = str(exc)
    except KeyboardInterrupt:
        report["error"] = "Interrupted"
    print(json.dumps(report, indent=2))
    debug_report = report.get("kernel_i2c_debug", {})
    restore_errors = report.get("gpio_i2c_test", {}).get("restore_errors")
    return int(any((report.get("error"), report.get("restore_errors"), restore_errors,
                    debug_report.get("restore_error"), debug_report.get("log_error"))))


if __name__ == "__main__":
    raise SystemExit(main())

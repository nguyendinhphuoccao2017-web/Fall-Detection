"""Record two held poses and find the MPU-to-SisFall rotation."""

import argparse
import csv
import json
import math
import os
import statistics
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from check_pi_mpu6050 import check_bus, save_pilot_csv, temporary_gpio_i2c


POSE_SECONDS = 6
POSES = (
    ("upright", "Đứng thẳng, nhìn về trước, giữ túi cố định ở thắt lưng."),
    ("forward_lean", "Nghiêng cả thân nhẹ về trước khoảng 15–25 độ từ hông. "
                     "Giữ túi cố định theo thân và nhìn thẳng trước mặt."),
)


def unit(vector):
    length = math.hypot(*vector)
    if length < 1e-9:
        raise ValueError("Không xác định được hướng từ tư thế đã ghi.")
    return tuple(value / length for value in vector)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def sensor_to_sisfall(upright, forward_lean):
    up = unit(upright)
    leaned_up = unit(forward_lean)
    cosine = max(-1.0, min(1.0, sum(a * b for a, b in zip(up, leaned_up))))
    angle = math.degrees(math.acos(cosine))
    if not 10 <= angle <= 40:
        raise ValueError(f"Hai tư thế chênh {angle:.1f} độ. Hãy nghiêng thân khoảng 15–25 độ và thu lại.")
    # The accelerometer's up direction gains a backward component during a forward lean.
    forward = unit(tuple(cosine * a - b for a, b in zip(up, leaned_up)))
    down = tuple(-value for value in up)
    right = unit(cross(down, forward))
    return (right, down, cross(right, down)), angle


def summarize_pose(name, capture, settings):
    samples = [event[4] for event in capture["events"].values() if event[1] == "ok"]
    if len(samples) < 0.95 * capture["slots"]:
        raise ValueError(f"{name}: dưới 95% mẫu hợp lệ.")
    ax, ay, az, gx, gy, gz = zip(*samples)
    accel_scale = settings["accelerometer_lsb_per_g"]
    gyro_scale = settings["gyro_lsb_per_dps"]
    accel = tuple(statistics.median(axis) / accel_scale for axis in (ax, ay, az))
    accel_motion = math.hypot(*(statistics.pstdev(axis) / accel_scale for axis in (ax, ay, az)))
    gyro_motion = math.hypot(*(statistics.pstdev(axis) / gyro_scale for axis in (gx, gy, gz)))
    if not 0.8 <= math.hypot(*accel) <= 1.2 or accel_motion > 0.035 or gyro_motion > 4:
        raise ValueError(f"{name}: túi hoặc thân người chuyển động trong lúc ghi. Hãy giữ nguyên tư thế đủ 6 giây.")
    return {"accel_median_g": accel, "valid_samples": len(samples), "planned_samples": capture["slots"],
            "accel_motion_g": accel_motion, "gyro_motion_dps": gyro_motion}


def save_calibration(output, recordings):
    # Reuse the normal recorder CSV schema and add a pose label to each row.
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        temporary = Path(temp_dir)
        combined = temporary / "combined.csv"
        with combined.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.writer(destination)
            for index, (name, capture, report) in enumerate(recordings):
                pose_csv = temporary / f"{name}.csv"
                save_pilot_csv(pose_csv, capture, report)
                with pose_csv.open(encoding="utf-8", newline="") as source:
                    rows = csv.reader(source)
                    heading = next(rows)
                    if index == 0:
                        writer.writerow(["pose", *heading])
                    writer.writerows([name, *row] for row in rows)
            destination.flush()
            os.fsync(destination.fileno())
        os.link(combined, output)


def record(output):
    if not output.is_absolute():
        output = output.absolute()
    matrix_path = output.with_suffix(".json")
    if any(p.exists() or p.is_symlink() for p in (output, matrix_path)):
        raise FileExistsError("Tên CSV hoặc JSON đã tồn tại. Chọn mã lượt hiệu chuẩn mới.")
    output.parent.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(seconds=POSE_SECONDS, validate_split_burst=True, probe_200hz=False,
                           compare_transfer=False, kernel_debug=False, compare_poll_hz=None,
                           compare_odr_hz=None, compare_burst=False, sample=None)
    adapter_report = {}
    recordings = []
    with temporary_gpio_i2c(adapter_report) as bus:
        for number, (name, instruction) in enumerate(POSES, 1):
            print(f"Tư thế {number}/{len(POSES)} — {instruction}", file=sys.stderr, flush=True)
            print(f"Nhấn Enter khi đã giữ yên. Giữ nguyên trong {POSE_SECONDS} giây.", file=sys.stderr, flush=True)
            report, capture = {}, {"start_on_enter": True}
            check_bus(args, report, bus, capture=capture)
            recordings.append((name, capture, report))
    save_calibration(output, recordings)
    print(f"Đã lưu dữ liệu thô: {output}", flush=True)

    restore_errors = adapter_report["gpio_i2c_test"]["restore_errors"]
    restore_errors = restore_errors + [error for _, _, report in recordings for error in report["restore_errors"]]
    if restore_errors:
        raise RuntimeError("Không khôi phục được cấu hình I2C: " + "; ".join(restore_errors))
    summary = {name: summarize_pose(name, capture, report["trial_configuration"])
               for name, capture, report in recordings}
    rotation, tilt = sensor_to_sisfall(summary["upright"]["accel_median_g"], summary["forward_lean"]["accel_median_g"])
    result = {"recording": output.name, "sensor_model": recordings[0][2]["sensor_model"],
              "sisfall_axis_directions": ["right", "down", "forward"],
              "rotation_sensor_to_sisfall": rotation, "pose_angle_deg": tilt, "poses": summary}
    with TemporaryDirectory(dir=matrix_path.parent) as temp_dir:
        temporary = Path(temp_dir) / matrix_path.name
        temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        os.link(temporary, matrix_path)
    print(f"Đã lưu ma trận chuyển trục: {matrix_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="CSV mới để ghi hai tư thế")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv":
        parser.error("Tên tệp hiệu chuẩn phải có đuôi .csv")
    try:
        record(args.output.expanduser())
    except KeyboardInterrupt:
        print("Đã dừng hiệu chuẩn.", file=sys.stderr)
        return 130
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

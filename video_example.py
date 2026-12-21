#!/usr/bin/env python3
"""Сквозной пример: VFR -> PTS -> равномерная выборка -> тензор -> движение.

Без аргумента --input создаёт короткий воспроизводимый VFR-ролик.
Требуются ffmpeg, ffprobe, numpy, Pillow и torch. Рассчитан на короткие клипы.
"""

import argparse
from bisect import bisect_left
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F


def command(args):
    return subprocess.run(args, check=True, capture_output=True).stdout


def make_demo(path):
    command([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=4",
        "-vf", "select='not(eq(mod(n,7),0))'", "-fps_mode", "vfr",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
        str(path),
    ])


def inspect_video(path):
    raw = command([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_streams", "-show_frames", "-show_entries",
        "stream=width,height,time_base,avg_frame_rate,r_frame_rate,color_space,color_primaries,color_transfer:frame=best_effort_timestamp_time",
        "-of", "json", str(path),
    ])
    data = json.loads(raw)
    if not data.get("streams"):
        raise ValueError("В файле нет видеопотока")
    stream = data["streams"][0]
    times = [float(f["best_effort_timestamp_time"])
             for f in data["frames"] if "best_effort_timestamp_time" in f]
    if len(times) < 2 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Нужны хотя бы два кадра с возрастающими PTS")
    return stream, times


def nearest_indices(times, targets):
    result = []
    for target in targets:
        right = bisect_left(times, target)
        if right == 0:
            result.append(0)
        elif right == len(times):
            result.append(len(times) - 1)
        else:
            left = right - 1
            result.append(left if target - times[left] <= times[right] - target else right)
    return result


def decode_rgb(path, width, height, expected_frames):
    raw = command([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ])
    frame_bytes = width * height * 3
    if len(raw) % frame_bytes:
        raise ValueError("Размер декодированного потока не кратен размеру кадра")
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
    if len(frames) != expected_frames:
        raise ValueError(f"ffprobe видит {expected_frames} кадров, ffmpeg вернул {len(frames)}")
    return frames


def save_contact_sheet(frames, indices, times, path):
    width, height = frames.shape[2], frames.shape[1]
    sheet = Image.new("RGB", (width * 4, (height + 28) * 2), "white")
    draw = ImageDraw.Draw(sheet)
    for slot, index in enumerate(indices):
        x = (slot % 4) * width
        y = (slot // 4) * (height + 28)
        sheet.paste(Image.fromarray(frames[index]), (x, y + 28))
        draw.text((x + 8, y + 7), f"#{index}  PTS={times[index]:.3f} s", fill="black")
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Короткий видеоролик вместо встроенного примера")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "demo_run")
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples должен быть не меньше 2")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    source = args.input or args.out_dir / "demo_vfr.mp4"
    if args.input is None:
        make_demo(source)
    if not source.is_file():
        parser.error(f"Файл не найден: {source}")

    t0 = time.perf_counter()
    stream, times = inspect_video(source)
    probe_ms = (time.perf_counter() - t0) * 1000
    intervals = np.diff(times)
    targets = np.linspace(times[0], times[-1], args.samples).tolist()
    indices = nearest_indices(times, targets)
    selected_times = [times[i] for i in indices]

    t0 = time.perf_counter()
    frames = decode_rgb(source, stream["width"], stream["height"], len(times))
    decode_ms = (time.perf_counter() - t0) * 1000
    selected = np.ascontiguousarray(frames[indices])
    tensor = torch.from_numpy(selected).permute(3, 0, 1, 2).unsqueeze(0).float() / 255

    # Фиксированная временная 3D-свёртка: разность соседних RGB-кадров.
    # Это демонстрация входа модели, а не обученный классификатор.
    weight = torch.zeros((1, 3, 2, 1, 1), dtype=tensor.dtype)
    weight[0, :, 0, 0, 0] = -1 / 3
    weight[0, :, 1, 0, 0] = 1 / 3
    t0 = time.perf_counter()
    scores = F.conv3d(tensor, weight).abs().mean(dim=(0, 1, 3, 4)).tolist()
    inference_ms = (time.perf_counter() - t0) * 1000

    save_contact_sheet(frames, indices, times, args.out_dir / "sampled_frames.png")
    report = {
        "source": str(source),
        "metadata": {
            "width": stream["width"], "height": stream["height"],
            "frame_count": len(times), "time_base": stream.get("time_base"),
            "avg_frame_rate": stream.get("avg_frame_rate"),
            "r_frame_rate": stream.get("r_frame_rate"),
            "color_space": stream.get("color_space", "unknown"),
            "color_primaries": stream.get("color_primaries", "unknown"),
            "color_transfer": stream.get("color_transfer", "unknown"),
        },
        "timing": {
            "interval_min_ms": round(float(intervals.min() * 1000), 3),
            "interval_max_ms": round(float(intervals.max() * 1000), 3),
            "interval_mean_ms": round(float(intervals.mean() * 1000), 3),
        },
        "sample": {
            "requested_timestamps_s": [round(t, 4) for t in targets],
            "selected_timestamps_s": [round(t, 4) for t in selected_times],
            "selected_indices": indices,
            "max_abs_error_ms": round(max(abs(a - b) for a, b in zip(targets, selected_times)) * 1000, 3),
        },
        "tensor_shape": list(tensor.shape),
        "inference": {
            "method": "fixed temporal Conv3D difference, no trained weights",
            "motion_scores": [round(float(x), 5) for x in scores],
            "peak_pair": int(np.argmax(scores)),
        },
        "performance": {
            "probe_ms": round(probe_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "inference_ms": round(inference_ms, 2),
            "decode_fps": round(len(times) / (decode_ms / 1000), 1),
        },
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

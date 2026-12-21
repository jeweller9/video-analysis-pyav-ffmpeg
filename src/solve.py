"""Seminar 1 experiments. Requires ffmpeg and ffprobe on PATH."""
import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import av
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

HERE = Path(__file__).resolve().parents[1]
SRC = HERE / "src"

def run(args, check=True):
    return subprocess.run([str(x) for x in args], capture_output=True, text=True, check=check)

def ff(*args, check=True):
    return run(["ffmpeg", "-hide_banner", "-y", *args], check)

def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")

def write_csv(path, rows):
    if not rows:
        raise ValueError("Empty table")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def probe(path):
    result = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
                  "-show_frames", "-show_entries",
                  "stream=width,height,time_base,avg_frame_rate,r_frame_rate:frame=best_effort_timestamp_time",
                  "-of", "json", path])
    data = json.loads(result.stdout)
    times = np.array([float(f["best_effort_timestamp_time"]) for f in data["frames"]
                      if "best_effort_timestamp_time" in f])
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("Missing or non-increasing PTS")
    return data["streams"][0], times

def extract_frames(path, T, mode="uniform", seed=42):
    if T < 2 or mode not in ("uniform", "random"):
        raise ValueError("T >= 2 and mode uniform or random required")
    with av.open(str(path)) as container:
        frames = list(container.decode(video=0))
    times = np.array([float(f.time) for f in frames])
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid frame timestamps")
    targets = (np.linspace(times[0], times[-1], T) if mode == "uniform"
               else np.sort(np.random.default_rng(seed).uniform(times[0], times[-1], T)))
    indices = np.abs(times[:, None] - targets[None, :]).argmin(axis=0)
    return np.stack([frames[i].to_ndarray(format="rgb24") for i in indices]), targets, times[indices], indices

class Clips(Dataset):
    def __init__(self, path, times, count=12, T=8):
        self.path, self.times, self.count, self.T = str(path), times, count, T
    def __len__(self):
        return self.count
    def __getitem__(self, i):
        start = time.perf_counter()
        frames, _, _, _ = extract_frames(self.path, self.T)
        pixels = np.ascontiguousarray(frames.transpose(3, 0, 1, 2), dtype=np.float32) / 255
        return pixels, (time.perf_counter() - start) * 1000

def collate_arrays(items):
    # NumPy serialization also works in environments that restrict shared memory.
    pixels, ms = zip(*items)
    return np.stack(pixels), np.asarray(ms)

def benchmark(path, times, out, worker_context=None):
    torch.set_num_threads(1)
    rows = []
    for workers in (0, 2, 4):
        loader = DataLoader(Clips(path, times), batch_size=2, num_workers=workers,
                            pin_memory=False, collate_fn=collate_arrays, **({"multiprocessing_context": worker_context} if workers and worker_context else {}))
        for repeat in range(2):
            print(f"Benchmark workers={workers} repeat={repeat}", flush=True)
            t0 = time.perf_counter()
            latencies, count = [], 0
            for batch, ms in loader:
                tensor = torch.from_numpy(batch)
                if torch.cuda.is_available():
                    tensor = tensor.pin_memory()
                count += len(tensor)
                latencies.extend(ms.tolist())
            elapsed = time.perf_counter() - t0
            rows.append(dict(workers=workers, repeat=repeat, pin_memory_requested=True,
                cuda_available=torch.cuda.is_available(), pin_memory_effective=torch.cuda.is_available(), clips=count, elapsed_s=elapsed,
                clip_fps=count / elapsed, frame_fps=count*8/elapsed,
                mean_load_ms=float(np.mean(latencies)), jitter_ms=float(np.std(latencies))))
            write_csv(out / "pipeline.csv", rows)
    write_csv(out / "pipeline.csv", rows)
    return rows

def dataset(videos, out, fps=30, seconds=2):
    out.mkdir(exist_ok=True)
    records, checks = [], []
    for video in videos:
        try:
            meta, pts = probe(video)
        except (ValueError, KeyError, subprocess.CalledProcessError) as exc:
            checks.append(dict(video=video.name, probe_error=str(exc)))
            continue
        delta = np.diff(pts)
        median = float(np.median(delta))
        anomalies = np.flatnonzero(delta > 3 * median).tolist()
        decoded = ff("-v", "error", "-i", video, "-f", "null", "-", check=False)
        checks.append(dict(video=video.name, decode_returncode=decoded.returncode,
                           decode_errors=decoded.stderr.strip(), median_interval_s=median,
                           large_gap_after_frame=anomalies))
        if decoded.returncode or decoded.stderr.strip():
            continue
        duration = float(pts[-1] - pts[0] + median)
        count = round(fps*seconds)
        # FFmpeg performs timestamp-based FPS conversion, then emits complete clips.
        temp = out / (video.stem + "_normalized")
        temp.mkdir(exist_ok=True)
        ff("-i", video, "-vf", f"fps={fps}", "-start_number", "0", temp / "%06d.png")
        paths = sorted(temp.glob("*.png"))
        for j in range(len(paths)//count):
            dest = out / f"{video.stem}_clip_{j}"
            dest.mkdir(exist_ok=True)
            import shutil
            for k, src in enumerate(paths[j*count:(j+1)*count]):
                shutil.copyfile(src, dest / f"{k:04d}.png")
            assert len(list(dest.glob("*.png"))) == count
            records.append(dict(video=video.name, clip=dest.name, start_s=j*seconds,
                                end_s=(j+1)*seconds, fps=fps, frames=count))
        import shutil
        shutil.rmtree(temp)
    if records:
        write_csv(out / "clips.csv", records)
    write_json(out / "decode_checks.json", checks)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--flow-python", default=sys.executable)
    parser.add_argument("--videos", nargs="+", type=Path)
    parser.add_argument("--worker-context", choices=("spawn", "fork", "forkserver"))
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Run the supplied example first.
    example = run([sys.executable, SRC / "video_example.py", "--out-dir", out / "demo_run"])
    (out / "example_stdout.json").write_text(example.stdout)
    vfr = out / "demo_run/demo_vfr.mp4"
    cfr = out / "demo_cfr.mp4"
    ff("-i", vfr, "-vf", "fps=30", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", cfr)
    metadata = {}
    fig, ax = plt.subplots(figsize=(9, 3))
    for label, path in [("VFR", vfr), ("CFR", cfr)]:
        stream, pts = probe(path)
        metadata[label] = dict(stream=stream, frames=len(pts),
            first_pts=float(pts[0]), last_pts=float(pts[-1]),
            interval_min_ms=float(np.diff(pts).min()*1000),
            interval_max_ms=float(np.diff(pts).max()*1000))
        ax.plot(np.arange(1, len(pts)), np.diff(pts)*1000, label=label)
        write_csv(out / f"pts_{label}.csv", [dict(frame=i, pts_s=float(t)) for i,t in enumerate(pts)])
    ax.set(xlabel="Frame", ylabel="PTS interval, ms")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "pts_intervals.png"); plt.close(fig)
    write_json(out / "streams.json", metadata)

    samples = {}
    for mode in ("uniform", "random"):
        frames, targets, actual, indices = extract_frames(vfr, 8, mode)
        rows = [dict(target_s=float(a), actual_s=float(b), index=int(i),
                     error_ms=float(abs(a-b)*1000)) for a,b,i in zip(targets, actual, indices)]
        write_csv(out / f"samples_{mode}.csv", rows)
        samples[mode] = max(r["error_ms"] for r in rows)
    write_json(out / "sampling_errors_ms.json", samples)

    benchmarks = []
    _, pts = probe(vfr)
    for accel in ("software", "cuda", "vaapi", "videotoolbox"):
        opts = [] if accel == "software" else ["-hwaccel", accel]
        t0 = time.perf_counter()
        result = ff("-benchmark", *opts, "-i", vfr, "-f", "null", "-", check=False)
        elapsed = time.perf_counter() - t0
        (out / f"decode_{accel}.log").write_text(result.stderr)
        fallback = bool(re.search(r"Failed setup for format|Hardware device setup failed|No device available|Device creation failed|Unrecognized hwaccel", result.stderr, re.I))
        valid = result.returncode == 0 and not fallback
        benchmarks.append(dict(accel=accel, returncode=result.returncode, wall_s=elapsed,
            status="fallback_or_unavailable" if fallback else ("ok" if valid else "failed"),
            frames=len(pts) if valid else None,
            fps=len(pts)/elapsed if valid else None,
            ms_per_frame=elapsed*1000/len(pts) if valid else None))
    write_json(out / "decode_benchmark.json", benchmarks)

    quality = []
    for crf in (18, 23, 28, 35):
        encoded = out / f"crf_{crf}.mp4"
        # Normalize both sides to CFR for frame-aligned quality measurements.
        ff("-i", cfr, "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", encoded)
        values = {}
        for metric, pattern in [("psnr", r"average:([\d.]+|inf)"), ("ssim", r"All:([\d.]+)")]:
            result = ff("-i", cfr, "-i", encoded, "-lavfi",
                f"{metric}=stats_file={out / (metric+'_'+str(crf)+'.log')}", "-f", "null", "-")
            match = re.search(pattern, result.stderr)
            if not match:
                raise RuntimeError(result.stderr[-2000:])
            values[metric] = float(match.group(1))
        quality.append(dict(crf=crf, bytes=encoded.stat().st_size, **values))
    write_csv(out / "quality.csv", quality)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot([r["crf"] for r in quality], [r["psnr"] for r in quality], marker="o")
    ax.set(xlabel="CRF", ylabel="PSNR, dB")
    fig.tight_layout(); fig.savefig(out / "psnr_crf.png"); plt.close(fig)

    run([args.flow_python, SRC / "flow.py", vfr, out / "flow.csv"])
    with (out / "flow.csv").open() as f:
        flow = list(csv.DictReader(f))
    write_json(out / "flow_peaks.json", sorted(flow, key=lambda x: float(x["mean_magnitude_px"]), reverse=True)[:5])
    benchmark(vfr, pts, out, args.worker_context)
    dataset(args.videos or [vfr, cfr], out / "clips")
    print(f"Results saved in {out}")

if __name__ == "__main__":
    main()

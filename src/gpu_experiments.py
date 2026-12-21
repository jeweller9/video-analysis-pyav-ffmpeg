"""Colab experiments for seminar 1, tasks 3 and 6."""
import csv
import json
import re
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path

import av
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

OUT = Path("seminar1_gpu_results")

def command(args):
    return subprocess.run([str(x) for x in args], capture_output=True, text=True)

def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

def make_video():
    path = OUT / "demo_vfr.mp4"
    r = command(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=4",
        "-vf", "select='not(eq(mod(n,7),0))'", "-fps_mode", "vfr",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", path])
    if r.returncode:
        raise RuntimeError(r.stderr)
    return path

def power_sampler(stop, samples):
    if not shutil.which("nvidia-smi"):
        return
    while not stop.is_set():
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=power.draw",
                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
            if r.returncode == 0:
                samples.append((time.perf_counter(), float(r.stdout.splitlines()[0].strip())))
        except (ValueError, IndexError, subprocess.TimeoutExpired):
            pass
        stop.wait(0.2)

def decode_benchmark(video, loops=300):
    probe = command(["ffprobe", "-v", "error", "-select_streams", "v:0",
                     "-count_frames", "-show_entries", "stream=nb_read_frames",
                     "-of", "json", video])
    if probe.returncode:
        raise RuntimeError(probe.stderr)
    expected = int(json.loads(probe.stdout)["streams"][0]["nb_read_frames"]) * loops
    rows = []
    for mode in ("software", "cuda"):
        opts = [] if mode == "software" else ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        filt = "format=nv12" if mode == "software" else "hwdownload,format=nv12"
        args = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostats",
                "-progress", "pipe:1", "-stream_loop", str(loops-1), *opts,
                "-i", str(video), "-vf", filt, "-f", "null", "-"]
        stop, samples = threading.Event(), []
        sampler = threading.Thread(target=power_sampler, args=(stop, samples), daemon=True)
        sampler.start()
        start = time.perf_counter()
        r = command(args)
        elapsed = time.perf_counter() - start
        stop.set()
        sampler.join()
        (OUT / f"decode_{mode}.log").write_text(r.stderr)
        counts = re.findall(r"^frame=(\d+)", r.stdout, re.M)
        frames = int(counts[-1]) if counts else 0
        bad = re.search(r"Failed setup for format|Hardware device setup failed|No device available|Error initializing|Device creation failed", r.stderr, re.I)
        ok = r.returncode == 0 and not bad and frames == expected
        energy = None
        if len(samples) >= 2:
            energy = sum((b[0]-a[0])*(a[1]+b[1])/2 for a,b in zip(samples,samples[1:]))
        with (OUT / f"power_{mode}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["elapsed_s", "gpu_board_w"])
            w.writerows((t-start, watts) for t, watts in samples)
        rows.append(dict(mode=mode, success=ok, returncode=r.returncode, frames=frames,
            expected_frames=expected, wall_s=elapsed, fps=frames/elapsed if ok else None,
            ms_per_frame=elapsed*1000/frames if ok else None,
            gpu_power_samples=len(samples), sampled_gpu_board_energy_j=energy,
            power_scope="whole GPU board during sampled interval; excludes CPU and other system energy"))
    save_json(OUT / "decode_benchmark.json", rows)
    return rows

class Clips(Dataset):
    def __init__(self, path, count=24):
        self.path, self.count = str(path), count
    def __len__(self):
        return self.count
    def __getitem__(self, index):
        start = time.perf_counter()
        with av.open(self.path) as container:
            frames = list(container.decode(video=0))
        pts = np.array([float(f.time) for f in frames])
        target = np.linspace(pts[0], pts[-1], 8)
        ids = np.abs(pts[:,None] - target[None,:]).argmin(axis=0)
        pixels = np.stack([frames[i].reformat(width=112, height=112, format="rgb24").to_ndarray()
                           for i in ids])
        tensor = torch.from_numpy(pixels).permute(3,0,1,2).contiguous().float() / 255
        return tensor, (time.perf_counter()-start)*1000

def loader_benchmark(video):
    rows = []
    torch.set_num_threads(1)
    for workers, pin in [(0,True), (2,True), (4,True), (2,False)]:
        loader = DataLoader(Clips(video), batch_size=2, num_workers=workers, pin_memory=pin,
                            **({"multiprocessing_context": "spawn", "timeout": 120} if workers else {}))
        for repeat in range(2):
            torch.cuda.synchronize()
            start = time.perf_counter()
            latencies, transfers, pinned, count = [], [], [], 0
            for batch, ms in loader:
                pinned.append(batch.is_pinned())
                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                t0.record()
                gpu_batch = batch.to("cuda", non_blocking=True)
                t1.record()
                torch.cuda.synchronize()
                transfers.append(t0.elapsed_time(t1))
                count += len(batch)
                latencies.extend(ms.tolist())
                del gpu_batch
            elapsed = time.perf_counter()-start
            rows.append(dict(workers=workers, pin_requested=pin, repeat=repeat,
                pinned=all(pinned), clips=count, elapsed_s=elapsed, clips_s=count/elapsed,
                frames_s=count*8/elapsed, jitter_ms=float(np.std(latencies)),
                mean_load_ms=float(np.mean(latencies)),
                transfer_median_ms=float(np.median(transfers))))
    with (OUT / "pipeline_gpu.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows

def main():
    OUT.mkdir(exist_ok=True)
    env = dict(cuda_available=torch.cuda.is_available(), torch=str(torch.__version__),
        pyav=av.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        ffmpeg=command(["ffmpeg", "-version"]).stdout.splitlines()[0],
        hwaccels=command(["ffmpeg", "-hwaccels"]).stdout)
    save_json(OUT / "environment.json", env)
    video = make_video()
    print(json.dumps(decode_benchmark(video), ensure_ascii=False, indent=2), flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select a GPU runtime in Colab.")
    print(json.dumps(loader_benchmark(video), ensure_ascii=False, indent=2), flush=True)

if __name__ == "__main__":
    main()

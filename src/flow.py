"""Farneback flow between adjacent decoded frames."""
import argparse, csv
from pathlib import Path
import cv2
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {args.video}")
    prev, i, rows = None, 0, []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            rows.append((i-1, i, float(np.mean(mag))))
        prev = gray
        i += 1
    cap.release()
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["previous_frame", "frame", "mean_magnitude_px"])
        writer.writerows(rows)

if __name__ == "__main__":
    main()

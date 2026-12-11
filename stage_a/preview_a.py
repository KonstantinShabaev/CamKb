#!/usr/bin/env python3
"""
Overlay aligned key labels on the video to eyeball the sync.

    python preview_a.py --video IMG_0001.MOV --aligned data/A_20261118_1530 --start 60 --dur 30

What to look for: the red label appears on the frame where the finger hits the key bottom.
If labels are consistently early/late by N frames, re-run align_a.py (or pass --shift-ms to check).
"""
import argparse
import csv
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--aligned", required=True, help="output dir of align_a.py")
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--dur", type=float, default=30.0, help="seconds")
    ap.add_argument("--shift-ms", type=float, default=0.0, help="extra shift to test")
    ap.add_argument("--hold-ms", type=float, default=120.0, help="how long a keydown label stays")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ev = list(csv.DictReader(open(os.path.join(args.aligned, "events.csv"), encoding="utf-8")))
    downs = [(float(e["t_video_s"]) + args.shift_ms / 1000, e["code"]) for e in ev if e["type"] == "down"]
    held = []  # (t_down, t_up, code)
    open_downs = {}
    for e in ev:
        t = float(e["t_video_s"]) + args.shift_ms / 1000
        if e["type"] == "down" and e["repeat"] == "0":
            open_downs[e["code"]] = t
        elif e["type"] == "up" and e["code"] in open_downs:
            held.append((open_downs.pop(e["code"]), t, e["code"]))

    pts = np.load(os.path.join(args.aligned, "frame_pts.npy"))
    cap = cv2.VideoCapture(args.video)
    i0 = int(np.searchsorted(pts, pts[0] + args.start))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    out_path = args.out or os.path.join(args.aligned, f"preview_{int(args.start)}s.mp4")
    writer = None
    fi = i0
    while fi < len(pts) and pts[fi] < pts[0] + args.start + args.dur:
        ok, frame = cap.read()
        if not ok:
            break
        t = pts[fi]
        h, w = frame.shape[:2]
        scale = args.width / w
        frame = cv2.resize(frame, (args.width, int(h * scale)))
        if writer is None:
            fps = (len(pts) - 1) / (pts[-1] - pts[0])
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (frame.shape[1], frame.shape[0]))
        # keys currently held (grey) and just pressed (red, big)
        cur = [c for (td, tu, c) in held if td <= t < tu]
        fresh = [c for (td, c) in downs if 0 <= t - td < args.hold_ms / 1000]
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (0, 0, 0), -1)
        cv2.putText(frame, f"t={t:8.3f}s  f={fi}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, "held: " + " ".join(cur), (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1)
        if fresh:
            cv2.putText(frame, " ".join(fresh), (frame.shape[1] // 2, 55), cv2.FONT_HERSHEY_SIMPLEX,
                        1.4, (40, 40, 255), 3)
        writer.write(frame)
        fi += 1
    if writer:
        writer.release()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

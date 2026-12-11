#!/usr/bin/env python3
"""
Stage A: align a keylog session (collect_a.html JSON) with the phone video.

    python align_a.py --video IMG_0001.MOV --session A_20261118_1530.json --out data/A_20261118_1530

Steps
  1. Extract the video's audio track (ffmpeg) and the presentation time of every video frame (ffprobe).
     Phones record with variable frame rate, so frame index is looked up from real timestamps, not t*fps.
  2. Find the 5-beep sync patterns (start/end) with a matched filter in the 3 kHz band.
  3. Linear map  t_video = a * t_perf + b  from start/end beeps (corrects offset + clock drift).
  4. Fine-tune the offset (+-80 ms) by maximising audio onset strength at the keydown times
     (Magic Keyboard clicks are audible, so the keys themselves are a second sync signal).
  5. Write events.csv (one row per keydown/keyup, with video time and frame index),
     phrases.csv and meta.json (sync quality numbers you should check).
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np
from scipy import signal

SR = 48000
ENV_RATE = 1000  # envelope sample rate, Hz (1 ms resolution)


# ----------------------------------------------------------------- media io
def ffprobe_json(path, *args):
    out = subprocess.run(["ffprobe", "-v", "error", "-of", "json", *args, path],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def load_audio(path):
    info = ffprobe_json(path, "-select_streams", "a:0", "-show_entries", "stream=start_time")
    if not info.get("streams"):
        sys.exit("В видео нет звуковой дорожки — синхронизация невозможна.")
    start = float(info["streams"][0].get("start_time") or 0.0)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-map", "a:0", "-ac", "1",
                          "-ar", str(SR), "-f", "s16le", "-"],
                         check=True, capture_output=True).stdout
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return x, start


def frame_times(path):
    info = ffprobe_json(path, "-select_streams", "v:0", "-show_entries",
                        "packet=pts_time:stream=avg_frame_rate,width,height,nb_frames")
    pts = np.array(sorted(float(p["pts_time"]) for p in info["packets"] if "pts_time" in p))
    st = info["streams"][0]
    return pts, st


# ----------------------------------------------------------------- sync beeps
def band_envelope(x, f0, bw=300):
    sos = signal.butter(6, [f0 - bw, f0 + bw], btype="bandpass", fs=SR, output="sos")
    y = np.abs(signal.sosfilt(sos, x).astype(np.float32))  # causal: keeps onset timing honest
    hop = SR // ENV_RATE
    return y[: len(y) // hop * hop].reshape(-1, hop).max(axis=1)


def beep_template(beep):
    dur = int(beep["dur_ms"])
    offs = [int(round(o)) for o in beep["offsets_ms"]]
    n = offs[-1] + dur + 200
    tpl = np.full(n, -0.25, dtype=np.float32)  # negative between beeps: penalise sustained noise
    for o in offs:
        tpl[o:o + dur] = 1.0
    return tpl - tpl.mean()


def find_patterns(env, tpl, n_expected=2, min_sep_s=5.0):
    e = env / (np.percentile(env, 99.5) + 1e-9)
    e = np.clip(e, 0, 1.5)
    score = signal.correlate(e, tpl, mode="valid")
    # local normalisation so a loud keyboard burst does not win over a clean beep pattern
    win = len(tpl)
    energy = np.sqrt(signal.convolve(e ** 2, np.ones(win), mode="valid") + 1e-9)
    score = score / energy
    peaks = []
    s = score.copy()
    sep = int(min_sep_s * ENV_RATE)
    for _ in range(n_expected):
        i = int(np.argmax(s))
        peaks.append((i, float(score[i])))
        s[max(0, i - sep): i + sep] = -np.inf
    peaks.sort()
    noise = float(np.median(score)), float(np.std(score))
    return peaks, noise


def refine_onset(env, approx_idx, search=15):
    """Sub-pattern refinement: first sample where envelope crosses 50% of the beep peak."""
    lo = max(0, approx_idx - search)
    seg = env[lo: approx_idx + search + 80]
    thr = 0.5 * seg.max()
    k = int(np.argmax(seg > thr))
    return lo + k


# ----------------------------------------------------------------- key onsets
def onset_envelope(x):
    """1 ms grid: rise of log high-band energy (key clicks are sharp broadband transients)."""
    sos = signal.butter(4, 1500, btype="highpass", fs=SR, output="sos")
    y = signal.sosfilt(sos, x).astype(np.float32)
    hop = SR // ENV_RATE
    e = np.sqrt((y[: len(y) // hop * hop].reshape(-1, hop) ** 2).mean(axis=1))
    le = np.log(e + 1e-5)
    prev = np.maximum.reduce([np.roll(le, k) for k in (2, 3, 4)])  # vs. a few ms before
    rise = np.maximum(0, le - prev)
    rise[:5] = 0
    return rise


def fine_offset(onset_env, key_t_video, audio_start, max_shift_ms=80, tol_ms=4):
    idx = np.round((key_t_video - audio_start) * 1000).astype(int)
    shifts = np.arange(-max_shift_ms, max_shift_ms + 1)
    maxf = signal.convolve(onset_env, np.ones(2 * tol_ms + 1), mode="same")
    scores = []
    for s in shifts:
        j = idx + s
        j = j[(j >= 0) & (j < len(maxf))]
        scores.append(maxf[j].mean() if len(j) else 0.0)
    scores = np.array(scores)
    best = int(np.argmax(scores))
    far = np.abs(shifts - shifts[best]) > 12  # compare the peak against shifts well away from it
    ref = scores[far]
    mad = np.median(np.abs(ref - np.median(ref))) * 1.4826 + 1e-9
    contrast = (scores[best] - np.median(ref)) / mad
    return shifts[best] / 1000.0, float(contrast), scores


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-fine", action="store_true", help="skip keystroke-sound refinement")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sess = json.load(open(args.session, encoding="utf-8"))
    beep = sess["beep"]
    print(f"session {sess['session_id']}: {len(sess['events'])} key events, {len(sess['phrases'])} phrases")

    x, audio_start = load_audio(args.video)
    pts, vstream = frame_times(args.video)
    print(f"video: {len(pts)} frames, {pts[-1] - pts[0]:.1f} s, "
          f"~{(len(pts) - 1) / (pts[-1] - pts[0]):.2f} fps, {vstream.get('width')}x{vstream.get('height')}")

    # --- coarse sync
    env = band_envelope(x, beep["freq_hz"])
    tpl = beep_template(beep)
    n_sync = len(sess["sync"])
    peaks, (nmed, nstd) = find_patterns(env, tpl, n_expected=n_sync)
    sync_pairs = []  # (perf_ms of first beep, video time of first beep)
    for (i, sc), rec in zip(peaks, sess["sync"]):
        z = (sc - nmed) / (nstd + 1e-9)
        onset = refine_onset(env, i)
        tv = audio_start + onset / ENV_RATE
        print(f"  sync '{rec['label']}': video t={tv:.3f}s  match z-score={z:.1f}"
              + ("   <-- СЛАБО, проверь громкость/запись" if z < 8 else ""))
        sync_pairs.append((rec["beeps_perf_ms"][0], tv, z))

    if len(sync_pairs) >= 2:
        (p0, v0, _), (p1, v1, _) = sync_pairs[0], sync_pairs[-1]
        a = (v1 - v0) / ((p1 - p0) / 1000.0)
        b = v0 - a * p0 / 1000.0
    else:
        p0, v0, _ = sync_pairs[0]
        a, b = 1.0, v0 - p0 / 1000.0
    drift_ppm = (a - 1.0) * 1e6
    print(f"  clock map: t_video = {a:.8f} * t_perf + {b:.4f}   (drift {drift_ppm:+.1f} ppm)")
    if abs(drift_ppm) > 500:
        print("  !! дрейф >500 ppm — скорее всего пик синхронизации найден неверно")

    def to_video(t_perf_ms):
        return a * np.asarray(t_perf_ms, dtype=np.float64) / 1000.0 + b

    # --- fine sync on keystroke sounds
    downs = [e for e in sess["events"] if e["type"] == "down" and not e.get("repeat")]
    t_down_v = to_video([e["t"] for e in downs])
    fine, contrast = 0.0, None
    if not args.no_fine and len(downs) > 30:
        oenv = onset_envelope(x)
        fine, contrast, _ = fine_offset(oenv, t_down_v, audio_start)
        print(f"  fine offset from key sounds: {fine * 1000:+.0f} ms  (peak contrast {contrast:.1f}"
              + (", ненадёжно — оставь 0" if contrast < 6 else "") + ")")
        if contrast < 6:
            fine = 0.0
    b += fine

    # --- write events
    fps_est = (len(pts) - 1) / (pts[-1] - pts[0])
    rows = []
    for e in sess["events"]:
        tv = float(to_video(e["t"]))
        fi = int(np.searchsorted(pts, tv, side="right") - 1)
        in_video = 0 <= fi < len(pts) and tv <= pts[-1] + 1.0 / fps_est
        rows.append({
            "type": e["type"], "code": e["code"], "key": e["key"], "phrase_idx": e["phrase_idx"],
            "t_perf_ms": round(e["t"], 3), "t_video_s": round(tv, 5),
            "frame": fi if in_video else -1,
            "frame_offset_ms": round((tv - pts[fi]) * 1000, 2) if in_video else "",
            "repeat": int(bool(e.get("repeat"))), "paused": int(bool(e.get("paused"))),
            "shift": int(e["shift"]), "alt": int(e["alt"]), "ctrl": int(e["ctrl"]), "meta": int(e["meta"]),
        })
    with open(os.path.join(args.out, "events.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(args.out, "phrases.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "kind", "prompt", "typed", "t_shown_video_s", "t_done_video_s"])
        for p in sess["phrases"]:
            w.writerow([p["idx"], p["kind"], p["prompt"], p["typed"],
                        round(float(to_video(p["t_shown"])), 4),
                        round(float(to_video(p["t_done"])), 4) if p["t_done"] else ""])

    np.save(os.path.join(args.out, "frame_pts.npy"), pts)
    n_out = sum(r["frame"] < 0 for r in rows)
    meta = {
        "session_id": sess["session_id"], "video": os.path.abspath(args.video),
        "clock_a": a, "clock_b": b, "drift_ppm": drift_ppm, "fine_offset_ms": fine * 1000,
        "fine_contrast": contrast, "sync_z": [s[2] for s in sync_pairs],
        "n_frames": len(pts), "fps_est": fps_est, "audio_start_s": audio_start,
        "n_keydown": len(downs), "n_events_outside_video": n_out,
        "session_meta": {k: sess.get(k) for k in ("user", "surface", "camera", "notes", "created_at")},
    }
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2, ensure_ascii=False)
    print(f"wrote {len(rows)} events -> {args.out}/events.csv"
          + (f"  ({n_out} вне видео!)" if n_out else ""))


if __name__ == "__main__":
    main()

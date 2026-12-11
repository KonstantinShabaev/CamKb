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


def fit_pattern(env, approx_idx, beep, floor, search_ms=60, tol_ms=6):
    """Find the onset of each of the 5 beeps near where the pattern predicts it, then fit one start time.
    A real pattern has all onsets at the programmed offsets (+-few ms); typing noise does not."""
    offs = np.array([float(o) for o in beep["offsets_ms"]])
    onsets, peaks = [], []
    for o in offs:
        c = int(approx_idx + o)
        lo, hi = max(0, c - search_ms), min(len(env), c + search_ms + int(beep["dur_ms"]))
        seg = env[lo:hi]
        if len(seg) == 0:
            onsets.append(np.nan); peaks.append(0.0); continue
        pk = float(seg.max())
        k = int(np.argmax(seg > 0.3 * pk))  # leading edge (phone audio: sharp onset, then compressed body + reverb tail)
        onsets.append(lo + k); peaks.append(pk / floor)
    onsets, peaks = np.array(onsets), np.array(peaks)
    resid = onsets - offs
    start = float(np.nanmedian(resid))
    dev = np.abs(resid - start)
    ok = (dev <= tol_ms) & (peaks > 6)
    return {"onset": int(round(np.mean(resid[ok]))) if ok.any() else int(round(start)),
            "n_ok": int(ok.sum()), "dev_ms": dev.tolist(), "snr": peaks.tolist()}


def find_patterns(env, tpl, beep, n_expected=2, min_sep_s=5.0, n_cand=15):
    """Matched filter -> top candidates -> keep the ones whose 5 beep onsets fit the programmed timing."""
    score = signal.correlate(env, tpl, mode="valid")
    floor = float(np.median(env)) + 1e-9
    s = score.copy()
    sep = len(tpl)
    cands = []
    for _ in range(n_cand):
        i = int(np.argmax(s))
        if not np.isfinite(s[i]):
            break
        best = max((fit_pattern(env, i + d, beep, floor) for d in (-100, -50, 0)),
                   key=lambda f: (f["n_ok"], -np.mean(f["dev_ms"])))
        best["score"] = float(score[i])
        cands.append(best)
        s[max(0, i - sep): i + sep] = -np.inf
    cands.sort(key=lambda c: (c["n_ok"], c["score"]), reverse=True)
    picked = []
    for c in cands:
        if all(abs(c["onset"] - p["onset"]) > min_sep_s * ENV_RATE for p in picked):
            picked.append(c)
        if len(picked) == n_expected:
            break
    picked.sort(key=lambda c: c["onset"])
    return picked


# ----------------------------------------------------------------- key onsets
FINE_BANDS = [(300, 3000), (1500, 8000), (3000, 12000)]


def onset_envelope(x, lo=1500, hi=None):
    """1 ms grid: rise of log band energy (key clicks are sharp transients)."""
    if hi:
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=SR, output="sos")
    else:
        sos = signal.butter(4, lo, btype="highpass", fs=SR, output="sos")
    y = signal.sosfilt(sos, x).astype(np.float32)
    hop = SR // ENV_RATE
    e = np.sqrt((y[: len(y) // hop * hop].reshape(-1, hop) ** 2).mean(axis=1))
    le = np.log(e + 1e-5)
    prev = np.maximum.reduce([np.roll(le, k) for k in (2, 3, 4)])  # vs. a few ms before
    rise = np.maximum(0, le - prev)
    rise[:5] = 0
    return rise


def onset_peaks(env, distance_ms=25):
    """Binary train of the strongest onsets (top ~ 3 per second) — robust to a few very loud events."""
    nz = env[env > 0]
    thr = np.percentile(nz, 97) if len(nz) else 0
    pk, _ = signal.find_peaks(env, height=thr, distance=distance_ms)
    out = np.zeros_like(env)
    out[pk] = 1.0
    return out


def offset_curve(env, key_t_video, audio_start, max_shift_ms=120, tol_ms=4):
    idx = np.round((key_t_video - audio_start) * 1000).astype(int)
    shifts = np.arange(-max_shift_ms, max_shift_ms + 1)
    maxf = signal.convolve(env, np.ones(2 * tol_ms + 1), mode="same")
    scores = []
    for s in shifts:
        j = idx + s
        j = j[(j >= 0) & (j < len(maxf))]
        scores.append(maxf[j].mean() if len(j) else 0.0)
    return shifts, np.array(scores)


def peak_contrast(shifts, scores, limit_ms=100):
    ok = np.abs(shifts) <= limit_ms  # the peak must not sit on the edge of the search window
    best = int(np.argmax(np.where(ok, scores, -np.inf)))
    far = np.abs(shifts - shifts[best]) > 12
    ref = scores[far]
    mad = np.median(np.abs(ref - np.median(ref))) * 1.4826 + 1e-9
    return int(shifts[best]), float((scores[best] - np.median(ref)) / mad)


def fine_offset(x, key_t_video, audio_start):
    """Try several bands x (envelope, peak-train); accept a strong peak or several agreeing ones."""
    variants = []
    for lo, hi in FINE_BANDS:
        env = onset_envelope(x, lo, hi)
        for kind, e in (("env", env), ("peaks", onset_peaks(env))):
            sh, sc = offset_curve(e, key_t_video, audio_start)
            off, con = peak_contrast(sh, sc)
            variants.append({"band": f"{lo}-{hi}", "kind": kind, "offset_ms": off,
                             "contrast": con, "shifts": sh, "scores": sc})
    best = max(variants, key=lambda v: v["contrast"])
    agree = [v for v in variants if v["contrast"] >= 3 and abs(v["offset_ms"] - best["offset_ms"]) <= 3]
    reliable = best["contrast"] >= 5 or len(agree) >= 3
    return best, agree, reliable, variants


def save_debug_plot(path, env_beep, sync_onsets, beep, variants, chosen_ms):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib не установлен — sync_debug.png не создан: pip install matplotlib)")
        return
    n = len(sync_onsets)
    fig, axes = plt.subplots(1, n + 1, figsize=(5 * (n + 1), 3.6))
    dur, offs = beep["dur_ms"], beep["offsets_ms"]
    for ax, (label, on) in zip(axes, sync_onsets):
        lo = max(0, on - 500)
        seg = env_beep[lo: on + int(offs[-1]) + 600]
        t = (np.arange(len(seg)) + lo - on)
        ax.plot(t, seg, lw=.7)
        for o in offs:
            ax.axvspan(o, o + dur, color="tab:orange", alpha=.25)
        ax.set_title(f"sync '{label}': 3 kHz envelope\n(orange = where beeps should be)")
        ax.set_xlabel("ms from found pattern start")
    ax = axes[-1]
    for v in variants:
        sc = v["scores"]
        sc = (sc - np.median(sc)) / (np.std(sc) + 1e-9)
        ax.plot(v["shifts"], sc, lw=.8, label=f"{v['band']} {v['kind']} ({v['contrast']:.1f})")
    ax.axvline(chosen_ms, color="k", ls="--", lw=.8)
    ax.set_title("fine offset: key sounds vs keydown times")
    ax.set_xlabel("shift, ms")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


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

    fps_now = (len(pts) - 1) / (pts[-1] - pts[0])
    if fps_now < 50:
        print("  !! видео ~30 fps — удар пальца длится 1–2 кадра. Поставь 1080p 60 fps (Настройки → Камера → Запись видео)")
    if (vstream.get("width") or 0) > 1920:
        print("  !  4K не нужно: файлы огромные, обработка медленная. Хватит 1080p")

    # --- coarse sync
    env = band_envelope(x, beep["freq_hz"])
    tpl = beep_template(beep)
    n_sync = len(sess["sync"])
    found = find_patterns(env, tpl, beep, n_expected=n_sync)
    if len(found) < n_sync:
        sys.exit(f"Нашёл только {len(found)} из {n_sync} наборов сигналов синхронизации.")
    sync_pairs = []  # (perf_ms of first beep, video time of first beep, n beeps matched)
    sync_onsets = []
    beeps_ok = True
    for c, rec in zip(found, sess["sync"]):
        beeps_ok &= c["n_ok"] >= 4
        tv = audio_start + c["onset"] / ENV_RATE
        print(f"  sync '{rec['label']}': video t={tv:.3f}s  beeps matched {c['n_ok']}/{len(c['dev_ms'])} "
              f"(timing error ms: {' '.join(f'{d:.0f}' for d in c['dev_ms'])})")
        sync_pairs.append((rec["beeps_perf_ms"][0], tv, c["n_ok"]))
        sync_onsets.append((rec["label"], c["onset"]))

    if len(sync_pairs) >= 2:
        (p0, v0, _), (p1, v1, _) = sync_pairs[0], sync_pairs[-1]
        a = (v1 - v0) / ((p1 - p0) / 1000.0)
        b = v0 - a * p0 / 1000.0
    else:
        p0, v0, _ = sync_pairs[0]
        a, b = 1.0, v0 - p0 / 1000.0
    drift_ppm = (a - 1.0) * 1e6
    print(f"  clock map: t_video = {a:.8f} * t_perf + {b:.4f}   (drift {drift_ppm:+.1f} ppm)")
    drift_ok = abs(drift_ppm) < 300 if len(sync_pairs) >= 2 else True
    if drift_ok and beeps_ok:
        print("  СИНХРОНИЗАЦИЯ OK" + (" (начало и конец согласованы по дрейфу часов)" if len(sync_pairs) >= 2 else ""))
    else:
        print("  !! СИНХРОНИЗАЦИЯ ПОД ВОПРОСОМ: "
              + ("дрейф >300 ppm — пик найден неверно; " if not drift_ok else "")
              + ("не все сигналы различимы — громкость/расстояние до динамиков" if not beeps_ok else ""))

    def to_video(t_perf_ms):
        return a * np.asarray(t_perf_ms, dtype=np.float64) / 1000.0 + b

    # --- fine sync on keystroke sounds
    downs = [e for e in sess["events"] if e["type"] == "down" and not e.get("repeat")]
    t_down_v = to_video([e["t"] for e in downs])
    fine, contrast, variants = 0.0, None, []
    if not args.no_fine and len(downs) > 30:
        best, agree, reliable, variants = fine_offset(x, t_down_v, audio_start)
        contrast = best["contrast"]
        print(f"  fine offset from key sounds: {best['offset_ms']:+d} ms  (best {best['band']} Hz {best['kind']}, "
              f"contrast {contrast:.1f}, agreeing variants {len(agree)}/{len(variants)})"
              + ("" if reliable else "  -> ненадёжно, не применяю"))
        if reliable:
            fine = best["offset_ms"] / 1000.0
    save_debug_plot(os.path.join(args.out, "sync_debug.png"), env, sync_onsets, beep, variants, fine * 1000)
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
        "fine_contrast": contrast, "sync_beeps_found": [s[2] for s in sync_pairs], "sync_ok": bool(drift_ok and beeps_ok),
        "fine_variants": [{k: v[k] for k in ("band", "kind", "offset_ms", "contrast")} for v in variants],
        "n_frames": len(pts), "fps_est": fps_est, "audio_start_s": audio_start,
        "n_keydown": len(downs), "n_events_outside_video": n_out,
        "session_meta": {k: sess.get(k) for k in ("user", "surface", "camera", "notes", "created_at")},
    }
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2, ensure_ascii=False)
    print(f"wrote {len(rows)} events -> {args.out}/events.csv"
          + (f"  ({n_out} вне видео!)" if n_out else ""))


if __name__ == "__main__":
    main()

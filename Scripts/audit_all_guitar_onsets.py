from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from math import gcd
from pathlib import Path
import random
import warnings
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample_poly

STYLES = {"PK": "Picked", "MU": "Muted", "FS": "Fingerstyle"}
TARGET_RATE = 8000
N_SAMPLES = 512
PRE_MS = 8.0
WINDOW_SEC = N_SAMPLES / TARGET_RATE


def local_name(tag):
    return tag.rsplit("}", 1)[-1]


def child_text(el, key):
    for child in el:
        if local_name(child.tag) == key:
            return (child.text or "").strip()
    return ""


def xml_audio_filename(root):
    for element in root.iter():
        if local_name(element.tag) == "globalParameter":
            return child_text(element, "audioFileName")
    return ""


def find_wav(name, index):
    basename = name.strip().strip('"').replace("\\", "/").split("/")[-1]
    if not basename:
        return None
    if not basename.lower().endswith(".wav"):
        basename += ".wav"
    matches = index.get(basename.lower(), [])
    return matches[0] if len(matches) == 1 else None


def load_wav(path):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Chunk .*not understood")
        rate, audio = wavfile.read(path)
    if audio.ndim == 2:
        audio = audio.astype(np.float64).mean(axis=1)
    if np.issubdtype(audio.dtype, np.integer):
        if audio.dtype == np.uint8:
            audio = (audio.astype(np.float64) - 128.0) / 128.0
        else:
            audio = audio.astype(np.float64) / (2 ** (8 * audio.dtype.itemsize - 1))
    else:
        audio = audio.astype(np.float64)
    return rate, audio


def rms_trace(audio, rate, xml_onset):
    left = max(0, round((xml_onset - 0.060) * rate))
    right = min(len(audio), round((xml_onset + 0.130) * rate))
    if right - left < round(0.120 * rate):
        return None
    segment = audio[left:right]
    k = max(3, round(rate * 0.003))
    smooth_power = uniform_filter1d(segment ** 2, size=k, mode="nearest")
    hop = max(1, round(rate * 0.001))
    ii = np.arange(0, len(segment), hop)
    ms = 1000 * ((left + ii) / rate - xml_onset)
    rms = np.sqrt(np.maximum(smooth_power[ii], 0))
    return (left + ii) / rate, ms, rms


def detect_attack(audio, rate, onset):
    trace = rms_trace(audio, rate, onset)
    if trace is None:
        return None, None, "too_close_to_audio_boundary", None
    times, ms, rms = trace
    noise = rms[(ms >= -50) & (ms <= -10)]
    signal = rms[(ms >= 0) & (ms <= 100)]
    if len(noise) < 5 or len(signal) < 5:
        return None, None, "insufficient_context", None
    baseline = float(np.median(noise))
    peak = float(np.max(signal))
    contrast = peak / max(baseline, 1e-10)
    if peak < 1e-5 or contrast < 4:
        return None, contrast, "weak_or_noisy_signal", None
    threshold = max(4 * baseline, 0.12 * peak)
    candidates = np.flatnonzero((ms >= 0) & (ms <= 100))
    for i in candidates:
        if i + 4 <= len(rms) and np.count_nonzero(rms[i:i + 4] > threshold) >= 3:
            return float(times[i]), contrast, "detected", threshold
    return None, contrast, "no_stable_energy_rise", threshold


def overlaps_other(events, own_index, start, end):
    return any(j != own_index and e["onset"] < end and e["offset"] > start
               for j, e in enumerate(events))


def crop_8khz(audio, rate, anchor):
    start = anchor - PRE_MS / 1000
    left = max(0, round((start - 0.05) * rate))
    right = min(len(audio), round((start + WINDOW_SEC + 0.05) * rate))
    if start < 0 or start + WINDOW_SEC > len(audio) / rate:
        return None
    segment = audio[left:right]
    d = gcd(rate, TARGET_RATE)
    down = resample_poly(segment, TARGET_RATE // d, rate // d)
    first = round((start - left / rate) * TARGET_RATE)
    if first < 0 or first + N_SAMPLES > len(down):
        return None
    return down[first:first + N_SAMPLES]


def plot_check(row, audio, rate, output):
    onset, attack = float(row["xml_onset_s"]), float(row["estimated_attack_s"])
    delay = (attack - onset) * 1000
    left = max(0, round((onset - .05) * rate))
    right = min(len(audio), round((onset + .15) * rate))
    x = (np.arange(left, right) / rate - onset) * 1000
    old, new = crop_8khz(audio, rate, onset), crop_8khz(audio, rate, attack)
    trace = rms_trace(audio, rate, onset)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), constrained_layout=True)
    axes[0].plot(x, audio[left:right], lw=.8)
    axes[0].axvline(0, color="darkgreen", ls="--", label="XML onset")
    axes[0].axvline(delay, color="firebrick", ls="--", label="Estimated attack")
    axes[0].axvspan(-8, 56, color="orange", alpha=.13, label="Old crop")
    axes[0].axvspan(delay - 8, delay + 56, color="royalblue", alpha=.10, label="Adjusted crop")
    axes[0].set(ylabel="Amplitude", title=f'{row["class"]}: {Path(row["wav_path"]).name} | shift {delay:.1f} ms')
    axes[0].legend(fontsize=8, loc="upper right")
    if trace:
        _, ms, rms = trace
        axes[1].plot(ms, rms, color="darkorange", lw=1.5)
        axes[1].axvline(0, color="darkgreen", ls="--")
        axes[1].axvline(delay, color="firebrick", ls="--")
        axes[1].set(ylabel="Short-time RMS", xlim=(-50, 110))
    t = np.arange(N_SAMPLES) / TARGET_RATE * 1000 - PRE_MS
    if old is not None:
        axes[2].plot(t, old, label="Before alignment", lw=.9)
    if new is not None:
        axes[2].plot(t, new, label="After alignment", lw=.9)
    axes[2].axvline(0, ls=":", color="firebrick")
    axes[2].legend(fontsize=8)
    axes[2].set(xlabel="ms relative to crop anchor", ylabel="8 kHz signal")
    for ax in axes:
        ax.grid(alpha=.15)
    fig.savefig(output, dpi=130)
    plt.close(fig)


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to extracted IDMT-SMT-GUITAR_V2")
    parser.add_argument("--out", type=Path, default=Path("Results/full_onset_audit"))
    parser.add_argument("--plots-per-class", type=int, default=3)
    args = parser.parse_args()
    if not (args.dataset / "dataset2").is_dir():
        raise SystemExit("Could not find dataset2. Pass the extracted IDMT-SMT-GUITAR_V2 directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    xmls = sorted((args.dataset / "dataset2").rglob("*.xml"))
    wavs = sorted((args.dataset / "dataset2").rglob("*.wav"))
    index = defaultdict(list)
    for p in wavs:
        index[p.name.lower()].append(p)

    summary = Counter()
    rows = []
    plot_pool = defaultdict(list)
    matched_xml = 0
    print(f"Dataset2: {len(xmls)} XML files, {len(wavs)} WAV files")
    for count, xml in enumerate(xmls, 1):
        try:
            root = ET.parse(xml).getroot()
        except ET.ParseError:
            summary["invalid_xml"] += 1
            continue
        wav = find_wav(xml_audio_filename(root), index)
        if wav is None:
            summary["unmatched_xml"] += 1
            continue
        matched_xml += 1
        events = []
        for el in root.iter():
            if local_name(el.tag) != "event":
                continue
            try:
                onset = float(child_text(el, "onsetSec"))
                offset = float(child_text(el, "offsetSec"))
            except ValueError:
                continue
            events.append({"onset": onset, "offset": offset,
                           "style": child_text(el, "excitationStyle"),
                           "expression": child_text(el, "expressionStyle")})
        choices = [(i, e) for i, e in enumerate(events)
                   if e["style"] in STYLES and e["expression"] == "NO"]
        if not choices:
            continue
        try:
            rate, audio = load_wav(wav)
        except (OSError, ValueError) as ex:
            summary["unreadable_wav"] += len(choices)
            print(f"Cannot read {wav}: {ex}")
            continue
        length = len(audio) / rate
        for i, event in choices:
            s, e = event["onset"], event["offset"]
            style = event["style"]
            summary[f"seen_{style}"] += 1
            old_start, old_end = s - PRE_MS / 1000, s - PRE_MS / 1000 + WINDOW_SEC
            old_valid = (0 <= old_start and old_end <= length and old_end <= e and
                         not overlaps_other(events, i, old_start, old_end))
            if old_valid:
                summary[f"old_clean_{style}"] += 1
            record = {"class": STYLES[style], "style": style,
                      "xml_path": str(xml), "wav_path": str(wav),
                      "event_index": i, "xml_onset_s": round(s, 6),
                      "offset_s": round(e, 6), "old_window_clean": int(old_valid),
                      "estimated_attack_s": "", "shift_ms": "", "contrast": "",
                      "status": ""}
            if s < 0 or e <= s or s > length:
                record["status"] = "invalid_event_times"
            elif e - s < WINDOW_SEC:
                record["status"] = "note_too_short"
            else:
                at, contrast, reason, _ = detect_attack(audio, rate, s)
                if contrast is not None:
                    record["contrast"] = round(contrast, 2)
                if at is None:
                    record["status"] = reason
                else:
                    delay = (at - s) * 1000
                    record["estimated_attack_s"] = round(at, 6)
                    record["shift_ms"] = round(delay, 2)
                    crop_start = at - PRE_MS / 1000
                    crop_end = crop_start + WINDOW_SEC
                    if delay > 70:
                        record["status"] = "review_large_shift"
                    elif crop_start < 0 or crop_end > length:
                        record["status"] = "adjusted_audio_boundary"
                    elif crop_end > e:
                        record["status"] = "adjusted_beyond_note_offset"
                    elif overlaps_other(events, i, crop_start, crop_end):
                        record["status"] = "adjusted_overlap_other_note"
                    else:
                        record["status"] = "accepted"
                        plot_pool[style].append(record)
            summary[f"status_{record['status']}"] += 1
            summary[f"{style}_{record['status']}"] += 1
            rows.append(record)
        if count % 50 == 0:
            print(f"Processed {count}/{len(xmls)} XML files ...")

    cols = ["class", "style", "xml_path", "wav_path", "event_index", "xml_onset_s",
            "offset_s", "old_window_clean", "estimated_attack_s", "shift_ms", "contrast", "status"]
    outfile = args.out / "onset_audit_all.csv"
    write_csv(outfile, rows, cols)

    result_lines = [
        f"XML files: {len(xmls)} | matched WAV: {matched_xml} | unmatched: {summary['unmatched_xml']}",
        f"Eligible 'NO' notes in matched audio: {len(rows)}",
        "",
        "Class counts:"
    ]
    for key, name in STYLES.items():
        group = [r for r in rows if r["style"] == key]
        ok = [r for r in group if r["status"] == "accepted"]
        shifts = [float(r["shift_ms"]) for r in ok]
        line = f"  {name:12s} candidates={len(group):4d}, old_clean={summary[f'old_clean_{key}']:4d}, accepted={len(ok):4d}"
        if shifts:
            p05, p50, p95 = np.percentile(shifts, [5, 50, 95])
            line += f", shift p05/median/p95 = {p05:.1f}/{p50:.1f}/{p95:.1f} ms"
        result_lines.append(line)
    result_lines.extend(["", "All statuses:"])
    for reason, n in sorted(((k[7:], v) for k, v in summary.items() if k.startswith("status_")), key=lambda x: -x[1]):
        result_lines.append(f"  {reason}: {n}")

    rng = random.Random(25)
    plots_dir = args.out / "plots"
    plots_dir.mkdir(exist_ok=True)
    made = []
    for style, candidates in plot_pool.items():
        chosen = []
        seen_wavs = set()
        choices = candidates.copy()
        rng.shuffle(choices)
        for row in choices:
            if row["wav_path"] not in seen_wavs:
                chosen.append(row)
                seen_wavs.add(row["wav_path"])
            if len(chosen) >= args.plots_per_class:
                break
        for j, row in enumerate(chosen, 1):
            try:
                rate, audio = load_wav(Path(row["wav_path"]))
                dest = plots_dir / f"{style}_{j:02d}.png"
                plot_check(row, audio, rate, dest)
                made.append(dest)
            except (OSError, ValueError) as exc:
                print(f"Plot failed for {row['wav_path']}: {exc}")

    if rows:
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        any_data = False
        for label, name in STYLES.items():
            shifts = [float(r["shift_ms"]) for r in rows
                      if r["style"] == label and r["status"] == "accepted"]
            if shifts:
                ax.hist(shifts, bins=np.arange(0, 75, 5), alpha=.4, label=name)
                any_data = True
        if any_data:
            ax.set(xlabel="Detected shift after XML onset (ms)", ylabel="Accepted note count",
                   title="Onset alignment delays by guitar technique")
            ax.legend()
            fig.savefig(args.out / "delay_histogram.png", dpi=150)
        plt.close(fig)

    result_lines += ["", f"Saved audit: {outfile}", f"Random unique-WAV review plots: {len(made)} in {plots_dir}"]
    txt = "\n".join(result_lines)
    (args.out / "summary.txt").write_text(txt + "\n", encoding="utf-8")
    print("\n" + txt)


if __name__ == "__main__":
    main()

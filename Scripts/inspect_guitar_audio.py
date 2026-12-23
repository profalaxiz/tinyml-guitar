from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd

LABELS = {"PK": "Picked", "MU": "Muted", "FS": "Fingerstyle"}
TARGET_RATE = 8000
TARGET_SAMPLES = 512
PRE_ONSET_SECONDS = 0.008


def tag_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def child_text(element: ET.Element, name: str) -> str:
    for child in element:
        if tag_name(child.tag) == name:
            return (child.text or "").strip()
    return ""


def metadata_audio_filename(root: ET.Element) -> str:
    for element in root.iter():
        if tag_name(element.tag) == "globalParameter":
            return child_text(element, "audioFileName")
    return ""


def find_wav(metadata_name: str, wav_index: dict[str, list[Path]]) -> tuple[Path | None, str]:
    if not metadata_name:
        return None, "no audioFileName in XML"
    normalized = metadata_name.strip().strip('"').replace("\\", "/")
    basename = normalized.split("/")[-1]
    if not basename.lower().endswith(".wav"):
        basename += ".wav"
    matches = wav_index.get(basename.lower(), [])
    if len(matches) == 1:
        return matches[0], "matched"
    if len(matches) == 0:
        return None, "WAV not found"
    suffix = "/" + normalized.lower().lstrip("./")
    exact = [p for p in matches if p.as_posix().lower().endswith(suffix)]
    if len(exact) == 1:
        return exact[0], "matched"
    return None, "ambiguous WAV basename"


def read_audio(path: Path) -> tuple[int, np.ndarray]:
    sample_rate, data = wavfile.read(path)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        if data.dtype == np.uint8:
            data = (data.astype(np.float64) - 128.0) / 128.0
        else:
            bits = data.dtype.itemsize * 8
            data = data.astype(np.float64) / float(2 ** (bits - 1))
    else:
        data = data.astype(np.float64)
    return sample_rate, data


def plot_note(candidate: dict, out_dir: Path) -> tuple[Path, int]:
    rate, audio = read_audio(candidate["wav"])
    onset = candidate["onset"]
    duration = len(audio) / rate
    if not 0 <= onset < duration:
        raise ValueError(f"Onset {onset} outside WAV duration {duration:.3f}s")

    start = max(0, onset - 0.05)
    stop = min(duration, onset + 0.20)
    i0, i1 = int(round(start * rate)), min(len(audio), int(round(stop * rate)))
    original = audio[i0:i1]
    if len(original) < 20:
        raise ValueError("Audio segment too short")
    downsample_factor = gcd(rate, TARGET_RATE)
    low_rate_audio = resample_poly(original, TARGET_RATE // downsample_factor,
                                   rate // downsample_factor)
    window_start = onset - PRE_ONSET_SECONDS
    read_start = int(round((window_start - i0 / rate) * TARGET_RATE))
    window = np.zeros(TARGET_SAMPLES, dtype=np.float32)
    src = max(read_start, 0)
    dst = max(-read_start, 0)
    copy_count = max(0, min(TARGET_SAMPLES - dst, len(low_rate_audio) - src))
    if copy_count:
        window[dst:dst + copy_count] = low_rate_audio[src:src + copy_count]

    times_ms = 1000 * (np.arange(len(original)) / rate + i0 / rate - onset)
    crop_times_ms = -1000 * PRE_ONSET_SECONDS + 1000 * np.arange(TARGET_SAMPLES) / TARGET_RATE

    fig, axs = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    axs[0].plot(times_ms, original, linewidth=0.75)
    axs[0].axvline(0, linestyle="--", color="darkgreen", label="Annotated onset")
    axs[0].axvspan(-8, 56, alpha=0.15, color="orange", label="Selected 64 ms window")
    axs[0].set(xlabel="Milliseconds relative to onset", ylabel="Amplitude",
               title=f"Original WAV: {rate:,} Hz (showing around the note onset)")
    axs[0].legend(loc="upper right", fontsize=8)
    axs[0].grid(alpha=0.2)

    axs[1].plot(crop_times_ms, window, linewidth=0.85, color="tab:green")
    axs[1].axvline(0, linestyle="--", color="darkgreen")
    axs[1].set(xlabel="Milliseconds relative to onset", ylabel="Amplitude",
               title="Anti-aliased 8,000 Hz: 512 samples (for visual inspection only)")
    axs[1].grid(alpha=0.2)
    fig.suptitle(f"{candidate['class']} / {candidate['wav'].name} / "
                 f"note onset {onset:.3f}s", fontsize=11)
    out_path = out_dir / f"waveform_{candidate['style']}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path, rate


def write_csv(filename: Path, rows: list[dict], columns: list[str]):
    with filename.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path, help="Path to IDMT-SMT-GUITAR_V2 folder")
    ap.add_argument("--out", type=Path, default=Path("Results"))
    args = ap.parse_args()
    subset = args.dataset / "dataset2"
    if not subset.is_dir():
        raise SystemExit(f"Cannot find {subset}. Pass the extracted IDMT-SMT-GUITAR_V2 folder.")
    xml_files = sorted(p for p in subset.rglob("*") if p.suffix.lower() == ".xml")
    wav_files = sorted(p for p in subset.rglob("*") if p.suffix.lower() == ".wav")
    print(f"Dataset 2: {len(xml_files)} XML files, {len(wav_files)} WAV files")
    if not xml_files or not wav_files:
        raise SystemExit("Dataset 2 XML/WAV files not found.")
    wav_index = defaultdict(list)
    for file in wav_files:
        wav_index[file.name.lower()].append(file)

    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    match_rows = []
    all_candidates = []
    style_counts = Counter()
    clean_counts = Counter()
    for xml_path in xml_files:
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError as exc:
            print("XML parse failure:", xml_path, exc)
            continue
        audio_name = metadata_audio_filename(root)
        wav_path, status = find_wav(audio_name, wav_index)
        events = []
        for el in root.iter():
            if tag_name(el.tag) != "event":
                continue
            style = child_text(el, "excitationStyle")
            if style not in LABELS:
                continue
            try:
                onset = float(child_text(el, "onsetSec"))
                offset = float(child_text(el, "offsetSec"))
            except ValueError:
                continue
            events.append({"style": style, "expression": child_text(el, "expressionStyle"),
                           "onset": onset, "offset": offset})
            style_counts[style] += 1

        match_rows.append({"xml_path": str(xml_path), "audioFileName": audio_name,
                           "wav_path": str(wav_path) if wav_path else "", "status": status,
                           "event_count": len(events)})
        if wav_path is None:
            continue
        for i, event in enumerate(events):
            if event["expression"] != "NO" or event["offset"] - event["onset"] < 0.064:
                continue
            start, stop = event["onset"] - PRE_ONSET_SECONDS, event["onset"] + 0.056
            if start < 0:
                continue
            overlaps = any(j != i and other["onset"] < stop and other["offset"] > start
                           for j, other in enumerate(events))
            if overlaps:
                continue
            clean_counts[event["style"]] += 1
            all_candidates.append({**event, "class": LABELS[event["style"]],
                                   "xml": xml_path, "wav": wav_path})

    write_csv(output / "xml_wav_matches.csv", match_rows,
              ["xml_path", "audioFileName", "wav_path", "status", "event_count"])
    print("\nMatching results:", dict(Counter(row["status"] for row in match_rows)))
    for row in match_rows:
        if row["status"] != "matched":
            print("UNRESOLVED:", row["xml_path"], "->", row["audioFileName"], row["status"])
    print("\nRaw dataset2 event counts:", dict(style_counts))
    print("Candidate clean NO notes (matched XML/WAV, nonoverlapping 64ms):", dict(clean_counts))

    selected = []
    for label in ("PK", "MU", "FS"):
        options = [c for c in all_candidates if c["style"] == label]
        if not options:
            print(f"No valid matched clean note for {label} — cannot plot it yet.")
            continue
        for candidate in options:
            try:
                image_path, original_rate = plot_note(candidate, output)
                print(f"{label}: {candidate['xml'].name} / {candidate['wav'].name} "
                      f"onset={candidate['onset']:.3f}s, source={original_rate}Hz -> {image_path}")
                selected.append({"class": candidate["class"], "xml_file": str(candidate["xml"]),
                                 "wav_file": str(candidate["wav"]), "onset_sec": candidate["onset"],
                                 "offset_sec": candidate["offset"], "plot": str(image_path)})
                break
            except (OSError, ValueError) as error:
                print("Plot failed for", candidate["wav"], error)
    write_csv(output / "inspected_notes.csv", selected,
              ["class", "xml_file", "wav_file", "onset_sec", "offset_sec", "plot"])
    print("\nSaved:", output / "xml_wav_matches.csv", ",", output / "inspected_notes.csv")
    print("Plots saved:", len(selected), "/ 3. No model training performed.")


if __name__ == "__main__":
    main()

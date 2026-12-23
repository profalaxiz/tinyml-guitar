from __future__ import annotations

import argparse
import csv
from pathlib import Path
from math import gcd
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample_poly

TARGET_HZ = 8000
WINDOW_SAMPLES = 512
PRE_ATTACK_MS = 8.0


def load_wav(filename: Path):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Chunk .*not understood')
        sr, data = wavfile.read(filename)
    if data.ndim == 2:
        data = data.astype(np.float64).mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        if data.dtype == np.uint8:
            data = (data.astype(np.float64) - 128) / 128.0
        else:
            data = data.astype(np.float64) / (2 ** (8 * data.dtype.itemsize - 1))
    else:
        data = data.astype(np.float64)
    return sr, data


def estimate_attack(audio: np.ndarray, sr: int, annotated: float):
    """Simple short-time RMS onset estimate in [annotation, annotation + 100 ms].

    This is an exploratory heuristic, not a ground-truth acoustic onset detector.
    """
    left = max(0, round((annotated - 0.060) * sr))
    right = min(len(audio), round((annotated + 0.130) * sr))
    snippet = audio[left:right]
    if snippet.size < round(sr * 0.12):
        return None, None, None

    kernel = max(3, int(round(sr * 0.003)))
    smooth_power = uniform_filter1d(snippet ** 2, size=kernel, mode='nearest')
    step = max(1, round(sr * .001))
    indices = np.arange(0, len(snippet), step)
    relative_ms = 1000 * ((left + indices) / sr - annotated)
    rms = np.sqrt(np.maximum(0, smooth_power[indices]))

    noise = rms[(relative_ms >= -50) & (relative_ms <= -10)]
    signal = rms[(relative_ms >= 0) & (relative_ms <= 100)]
    if noise.size < 5 or signal.size < 5:
        return None, None, None
    noise_level = float(np.median(noise))
    peak_level = float(np.max(signal))
    contrast = peak_level / max(noise_level, 1e-10)
    if peak_level < 1e-5 or contrast < 4:
        return None, contrast, None

    threshold = max(4 * noise_level, .12 * peak_level)
    candidate_idx = np.flatnonzero((relative_ms >= 0) & (relative_ms <= 100))
    first_idx = None
    for i in candidate_idx:
        if i + 4 <= len(rms) and np.count_nonzero(rms[i:i + 4] > threshold) >= 3:
            first_idx = i
            break
    if first_idx is None:
        return None, contrast, threshold
    return (left + indices[first_idx]) / sr, contrast, threshold


def get_window(audio, rate, at_s):
    """Resample with extra context around the crop to reduce filter-edge effects."""
    start_s = at_s - PRE_ATTACK_MS / 1000
    left_s = max(0, start_s - .050)
    right_s = min(len(audio) / rate, start_s + .064 + .050)
    left = int(round(left_s * rate))
    right = int(round(right_s * rate))
    if left >= right:
        return None
    segment = audio[left:right]
    factor = gcd(rate, TARGET_HZ)
    low = resample_poly(segment, TARGET_HZ // factor, rate // factor)
    start = int(round((start_s - left / rate) * TARGET_HZ))
    window = np.zeros(WINDOW_SAMPLES, dtype=np.float64)
    dst = max(0, -start)
    src = max(0, start)
    n = max(0, min(len(low) - src, WINDOW_SAMPLES - dst))
    if n:
        window[dst:dst + n] = low[src:src + n]
    return window


def plot_audit(row, rate, audio, detected, out_dir):
    label = row['class']
    annotated = float(row['onset_sec'])
    old_window = get_window(audio, rate, annotated)
    new_window = get_window(audio, rate, detected)
    l = max(0, int(round((annotated - .05) * rate)))
    r = min(len(audio), int(round((annotated + .15) * rate)))
    timeline = (np.arange(l, r) / rate - annotated) * 1000
    delay = (detected - annotated) * 1000

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    axes[0].plot(timeline, audio[l:r], linewidth=.8, color='steelblue')
    axes[0].axvline(0, color='darkgreen', linestyle='--', label='XML onset')
    axes[0].axvline(delay, color='firebrick', linestyle='--', label='Estimated acoustic attack')
    axes[0].axvspan(-8, 56, alpha=.15, color='orange', label='Old 64-ms crop')
    axes[0].axvspan(delay - 8, delay + 56, alpha=.13, color='royalblue', label='Adjusted 64-ms crop')
    axes[0].set(xlabel='Milliseconds relative to XML onset', ylabel='Amplitude',
                title=f'{label}: {Path(row["wav_file"]).name} | estimated shift {delay:.1f} ms')
    axes[0].legend(fontsize=8, loc='upper right')
    axes[0].grid(alpha=.2)

    t_ms = np.arange(WINDOW_SAMPLES) / TARGET_HZ * 1000 - PRE_ATTACK_MS
    axes[1].plot(t_ms, old_window, linewidth=1, label='Before correction')
    axes[1].plot(t_ms, new_window, linewidth=1, label='After correction', alpha=.8)
    axes[1].axvline(0, color='firebrick', linestyle=':', alpha=.8)
    axes[1].set(xlabel='Milliseconds relative to crop anchor', ylabel='Amplitude',
                title='8 kHz / 512 samples: original vs adjusted crop')
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=.2)
    name = f'onset_audit_{label.lower()}.png'
    fig.savefig(out_dir / name, dpi=150)
    plt.close(fig)
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('inventory', type=Path, help='Results/inspected_notes.csv')
    parser.add_argument('--out', type=Path, default=Path('Results/onset_audit'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with args.inventory.open(newline='', encoding='utf-8-sig') as f:
        notes = list(csv.DictReader(f))

    results = []
    for row in notes:
        wav = Path(row['wav_file'])
        if not wav.exists():
            print(f'{row["class"]}: WAV not found: {wav}')
            continue
        rate, audio = load_wav(wav)
        annotated = float(row['onset_sec'])
        found, contrast, _ = estimate_attack(audio, rate, annotated)
        if found is None:
            print(f'{row["class"]}: uncertain attack; review manually (contrast={contrast})')
            results.append({'class': row['class'], 'file': wav.name,
                            'xml_onset_s': annotated, 'estimated_attack_s': '',
                            'shift_ms': '', 'contrast': contrast, 'plot': ''})
            continue
        shift = (found - annotated) * 1000
        image = plot_audit(row, rate, audio, found, args.out)
        results.append({'class': row['class'], 'file': wav.name,
                        'xml_onset_s': annotated, 'estimated_attack_s': round(found, 6),
                        'shift_ms': round(shift, 2), 'contrast': round(contrast, 2), 'plot': image})
        print(f'{row["class"]}: estimated attack {shift:.1f} ms after XML onset '
              f'(contrast={contrast:.1f}); saved {image}')

    report = args.out / 'onset_audit.csv'
    with report.open('w', newline='', encoding='utf-8') as f:
        columns = ['class', 'file', 'xml_onset_s', 'estimated_attack_s',
                   'shift_ms', 'contrast', 'plot']
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)
    print(f'Saved {report}; exploratory audit only, no training data generated.')


if __name__ == '__main__':
    main()

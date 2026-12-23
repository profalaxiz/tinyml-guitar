import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import xml.etree.ElementTree as ET
import numpy as np
from finalize_dataset import (PROJECT_ROOT, GROUPS, LABELS, basename, lick_id,
                              read_csv, write_csv, load_audio, crop, normalize)
from audit_all_guitar_onsets import (rms_trace, child_text, local_name,
                                    overlaps_other, xml_audio_filename, plot_check)


def local_attack(audio, rate, onset, offset):
    trace = rms_trace(audio, rate, onset)
    if trace is None:
        return None, None, 'insufficient_context'
    times, ms, rms = trace
    quiet = rms[(ms >= 0) & (ms <= 12)]
    search = (ms >= 12) & (ms <= 65) & (times < offset)
    if len(quiet) < 8 or np.count_nonzero(search) < 4:
        return None, None, 'insufficient_context'
    floor = max(float(np.percentile(quiet, 80)), 1e-10)
    peak = float(np.max(rms[search]))
    contrast = peak / floor
    if peak < 1e-5 or contrast < 4:
        return None, contrast, 'no_quiet_gap_contrast'
    threshold = max(4 * floor, 0.12 * peak)
    for i in np.flatnonzero(search):
        if i + 4 > len(rms) or not np.all(search[i:i+4]):
            continue
        if rms[i] > threshold and np.count_nonzero(rms[i:i+4] > threshold) >= 3:
            return float(times[i]), contrast, 'detected'
    return None, contrast, 'no_stable_local_rise'


def read_events(xml):
    root = ET.parse(xml).getroot()
    events = []
    for el in root.iter():
        if local_name(el.tag) != 'event':
            continue
        try:
            onset = float(child_text(el, 'onsetSec'))
            offset = float(child_text(el, 'offsetSec'))
        except ValueError:
            continue
        events.append(dict(onset=onset, offset=offset,
                           style=child_text(el, 'excitationStyle'),
                           expression=child_text(el, 'expressionStyle')))
    return basename(xml_audio_filename(root)).lower(), events


def make_index(root, suffix):
    idx = defaultdict(list)
    for p in root.rglob('*'):
        if p.is_file() and p.suffix.lower() == suffix:
            idx[p.name.lower()].append(p)
    return idx


def unique(idx, path):
    matches = idx.get(basename(path).lower(), [])
    if len(matches) != 1:
        raise ValueError(f'Missing or ambiguous source: {path}')
    return matches[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply', action='store_true', help='Apply frozen rule to all splits')
    p.add_argument('--dataset', type=Path, default=PROJECT_ROOT/'Dataset'/'IDMT-SMT-GUITAR_V2')
    p.add_argument('--audit', type=Path, default=PROJECT_ROOT/'Results'/'full_onset_audit'/'onset_audit_all.csv')
    p.add_argument('--out', type=Path, default=PROJECT_ROOT/'Results'/'refined_onsets')
    args = p.parse_args()
    subset = args.dataset/'dataset2'
    if not subset.is_dir(): p.error(f'Missing dataset: {subset}')
    out = args.out / ('all' if args.apply else 'train_review')
    out.mkdir(parents=True, exist_ok=True)
    rows = read_csv(args.audit)
    if not rows: p.error('Empty audit')
    wavs, xmls = make_index(subset, '.wav'), make_index(subset, '.xml')
    groups = {l:s for s, ids in GROUPS.items() for l in ids}
    candidates = defaultdict(list)
    for r in rows:
        r['original_status'] = r['status']
        r['alignment_method'] = 'original_rms' if r['status']=='accepted' else ''
        r['rescue_status'] = 'not_attempted'
        r['local_contrast'] = ''
        split = groups.get(lick_id(r))
        if r['status']=='weak_or_noisy_signal' and split and (args.apply or split=='train'):
            candidates[(r['wav_path'], r['xml_path'])].append(r)
    counts = Counter()
    recovered = defaultdict(list)
    for (wp, xp), group in sorted(candidates.items()):
        wav, xml = unique(wavs, wp), unique(xmls, xp)
        expected, events = read_events(xml)
        if expected not in (wav.name.lower(), wav.stem.lower()):
            raise ValueError(f'XML metadata does not match WAV: {xml} / {wav}')
        rate, audio = load_audio(wav)
        for r in group:
            style = r['style']; counts[(style,'attempted')] += 1
            i = int(r['event_index']); s = float(r['xml_onset_s']); e = float(r['offset_s'])
            if i < 0 or i >= len(events): raise ValueError(f'Event index mismatch: {xml} {i}')
            event = events[i]
            if (abs(event['onset']-s)>1e-6 or abs(event['offset']-e)>1e-6 or
                    event['style']!=style or event['expression']!='NO'):
                raise ValueError(f'Event metadata mismatch: {xml} {i}')
            at, contrast, reason = local_attack(audio, rate, event['onset'], event['offset'])
            if contrast is not None: r['local_contrast'] = round(contrast, 3)
            if at is not None:
                at = round(at, 6); start = at-.008; end = at+.056
                if start < 0 or end > len(audio)/rate: reason = 'audio_boundary'
                elif end > event['offset']: reason = 'beyond_note_offset'
                elif overlaps_other(events, i, start, end): reason = 'overlap_other_note'
                else:
                    try: normalize(crop(rate, audio, at))
                    except ValueError: reason = 'invalid_crop'
                    else:
                        reason = 'recovered'
                        r.update(status='accepted', estimated_attack_s=at,
                                 shift_ms=round((at-event['onset'])*1000,2),
                                 alignment_method='local_quiet_gap_rms')
                        recovered[style].append(r)
            r['rescue_status'] = reason
            counts[(style,reason)] += 1
    write_csv(out/'onset_audit_refined.csv', rows)
    attempted = [r for r in rows if r['rescue_status']!='not_attempted']
    write_csv(out/'rescue_attempts.csv', attempted, list(rows[0]))
    print('Scope:', 'all splits' if args.apply else 'training only')
    for style in LABELS:
        print(f'\n{style}: attempted={counts[style,"attempted"]}, recovered={counts[style,"recovered"]}')
        for (c, reason), n in sorted(counts.items()):
            if c==style and reason not in ('attempted','recovered'): print(f'  {reason}: {n}')
    if not args.apply:
        plots = out/'plots'; plots.mkdir(exist_ok=True)
        rng = random.Random(25)
        for style, rr in recovered.items():
            rng.shuffle(rr); seen = set(); n = 0
            for r in rr:
                name = basename(r['wav_path'])
                if name in seen: continue
                seen.add(name); n += 1
                rate, audio = load_audio(unique(wavs,r['wav_path']))
                plot_check(r,audio,rate,plots/f'{style}_recovered_{n:02d}.png')
                if n>=5: break
        print('Review the recovered training plots before using --apply.')
    else:
        print('\nFinal accepted lick counts:')
        for split in GROUPS:
            c=Counter(r['style'] for r in rows if r['status']=='accepted' and groups.get(lick_id(r))==split)
            print(split, dict(c), 'total=',sum(c.values()))
    print('Saved:', out/'onset_audit_refined.csv')
    print('Original audit unchanged. Lick 11 remains excluded.')

if __name__=='__main__':
    main()

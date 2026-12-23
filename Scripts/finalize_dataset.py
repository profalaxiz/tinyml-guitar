import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from math import gcd
import warnings
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

LABELS = {'PK': 0, 'MU': 1, 'FS': 2}
GROUPS = {'train': [1, 2, 3, 5, 7, 10, 12], 'val': [4, 8], 'test': [6, 9]}
RATE, N, PRE = 8000, 512, 0.008
MAX_GAIN = 20.0
MIN_PEAK = 1e-5
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def basename(path):
    return str(path).replace('\\', '/').split('/')[-1]

def lick_id(row):
    m = re.search(r'(?i)(?:^|_)lick(\d+)(?:_|\.)', basename(row['wav_path']))
    return int(m.group(1)) if m else None

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write_csv(path, rows, fields=None):
    if fields is None: fields = list(rows[0]) if rows else []
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def load_audio(path):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=r'Chunk .*not understood')
        sr, x = wavfile.read(path)
    if x.ndim != 1: raise ValueError(f'Expected mono recording: {path}')
    if x.dtype == np.uint8: x = (x.astype(np.float64)-128)/128
    elif np.issubdtype(x.dtype, np.signedinteger): x = x.astype(np.float64)/(2**(8*x.dtype.itemsize-1))
    elif np.issubdtype(x.dtype, np.floating): x = x.astype(np.float64)
    else: raise ValueError(f'Unsupported audio format: {x.dtype}')
    if not np.isfinite(x).all(): raise ValueError(f'Nonfinite audio: {path}')
    return sr, x

def crop(sr, audio, anchor):
    start = anchor-PRE
    end = start+N/RATE
    if start < 0 or end > len(audio)/sr: raise ValueError('Window outside audio')
    left = max(0, round((start-.05)*sr)); right = min(len(audio), round((end+.05)*sr))
    d = gcd(sr, RATE)
    y = resample_poly(audio[left:right], RATE//d, sr//d)
    first = round((start-left/sr)*RATE)
    if first < 0 or first+N > len(y): raise ValueError('Resampled crop too short')
    return y[first:first+N].astype(np.float32)

def normalize(x):
    peak = float(np.max(np.abs(x)))
    if not np.isfinite(peak) or peak < MIN_PEAK: raise ValueError('Quiet or invalid crop')
    gain = min(1.0/peak, MAX_GAIN)
    return (x*gain).astype(np.float32), peak, gain

def review(rows, index, matches, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.ndimage import uniform_filter1d
    print('\nActual Lick 11 WAV filenames:')
    names = sorted(str(p) for ps in index.values() for p in ps if re.search(r'(?i)lick[_ -]?11(?:\D|$)', p.name))
    print('\n'.join(names) if names else '(none found)')
    print('\nUnmatched XML metadata (for manual verification):')
    for r in matches:
        if r['status'] != 'matched' and re.search(r'(?i)lick11', r['xml_path']):
            print(basename(r['xml_path']), '->', basename(r['audioFileName']))
    rng = np.random.default_rng(25)
    plotdir = out/'review'; plotdir.mkdir(parents=True, exist_ok=True)
    selected = []
    for style in LABELS:
        for status in ('accepted','weak_or_noisy_signal'):
            candidates = [r for r in rows if r['style']==style and r['status']==status and lick_id(r) in GROUPS['train']]
            seen = set(); n = 0
            for i in rng.permutation(len(candidates)):
                r = candidates[i]; name = basename(r['wav_path']).lower()
                if name in seen or len(index.get(name, []))!=1: continue
                seen.add(name)
                sr, audio = load_audio(index[name][0]); onset = float(r['xml_onset_s'])
                lo=max(0,round((onset-.060)*sr)); hi=min(len(audio),round((onset+.130)*sr))
                x=audio[lo:hi]; t=(np.arange(lo,hi)/sr-onset)*1000
                if not len(x): continue
                rms=np.sqrt(np.maximum(0,uniform_filter1d(x*x,size=max(3,round(sr*.003)),mode='nearest')))
                fig, ax=plt.subplots(2,1,figsize=(9,5),sharex=True,layout='constrained')
                ax[0].plot(t,x,lw=.7); ax[1].plot(t,rms,lw=1)
                for a in ax:
                    a.axvline(0,color='black',ls='--',label='XML onset'); a.axvspan(-50,-10,alpha=.15,color='gray')
                    if r['estimated_attack_s']:
                        shift=(float(r['estimated_attack_s'])-onset)*1000
                        a.axvline(shift,color='red',ls=':'); a.axvspan(shift-8,shift+56,alpha=.1,color='green')
                ax[0].set_ylabel('Amplitude'); ax[1].set_ylabel('3-ms RMS'); ax[1].set_xlabel('ms relative to XML onset')
                ax[0].set_title(f'{style} | {status} | {basename(r["wav_path"])} | contrast={r["contrast"]}')
                n+=1; path=plotdir/f'{style}_{status}_{n:02}.png'; fig.savefig(path,dpi=120); plt.close(fig)
                selected.append({**r,'plot':path.name})
                if n>=5: break
    write_csv(plotdir/'review_manifest.csv',selected)
    print(f'\nCreated {len(selected)} review plots in {plotdir}')

def export(rows,index,out):
    out.mkdir(parents=True,exist_ok=True)
    candidates=[]; rejected=[]
    for r in rows:
        lick=lick_id(r)
        if r['status']!='accepted' or lick is None:
            rejected.append({**r,'export_reason':r['status'] if r['status']!='accepted' else 'non_lick'}); continue
        split=next((s for s,ids in GROUPS.items() if lick in ids),None)
        if split is None: raise ValueError(f'Unexpected accepted lick {lick}; reconsider fixed split before exporting.')
        candidates.append((r,lick,split))
    keys=[(basename(r['wav_path']).lower(),r['event_index']) for r,_,_ in candidates]
    if len(set(keys))!=len(keys): raise ValueError('Duplicate source event in audit')
    missing=sorted({name for name,_ in keys if len(index.get(name,[]))!=1})
    if missing: raise ValueError(f'Missing or ambiguous WAV names: {missing[:15]} ({len(missing)} total)')
    X=defaultdict(list); raw=defaultdict(list); Y=defaultdict(list); meta=[]; hashes={}; wav_hashes={}
    grouped=defaultdict(list)
    for r,l,s in candidates: grouped[basename(r['wav_path']).lower()].append((r,l,s))
    for name, group in sorted(grouped.items()):
        path=index[name][0]; sr,audio=load_audio(path)
        source_hash=hashlib.sha256(np.ascontiguousarray(audio).tobytes()).hexdigest()
        split=group[0][2]
        if source_hash in wav_hashes and wav_hashes[source_hash]!=split: raise ValueError('Identical recording across splits')
        wav_hashes[source_hash]=split
        for r,l,s in group:
            anchor=float(r['estimated_attack_s'])
            try:
                if anchor-PRE+N/RATE > float(r['offset_s'])+1e-6: raise ValueError('Crop beyond annotated offset')
                x=crop(sr,audio,anchor); y,peak,gain=normalize(x)
            except ValueError as exc:
                rejected.append({**r,'export_reason':str(exc)}); continue
            digest=hashlib.sha256(y.tobytes()).hexdigest()
            if digest in hashes:
                if hashes[digest]!=(s,r['style']): raise ValueError('Identical normalized crop across splits or conflicting labels')
                rejected.append({**r,'export_reason':'duplicate_normalized_crop'}); continue
            hashes[digest]=(s,r['style'])
            meta.append({**r,'lick_id':l,'instrument':basename(r['wav_path']).split('_')[0],'split':s,'array_index':len(Y[s]),'label':LABELS[r['style']],'raw_peak':peak,'gain':gain,'source_sha256':source_hash,'crop_sha256':digest})
            X[s].append(y); raw[s].append(x); Y[s].append(LABELS[r['style']])
    stats={}
    for s in GROUPS:
        if set(Y[s])!=set(LABELS.values()): raise ValueError(f'Missing class in {s}')
        xx=np.stack(X[s]).astype(np.float32); yy=np.array(Y[s],dtype=np.int64)
        assert xx.shape==(len(yy),N) and np.isfinite(xx).all() and np.max(np.abs(xx))<=1.000001
        stats[s]={'notes':len(yy),'licks':GROUPS[s],'class_counts':{k:int(np.sum(yy==v)) for k,v in LABELS.items()},'shape':list(xx.shape)}
    for s in GROUPS:
        np.save(out/f'X_{s}.npy',np.stack(X[s]).astype(np.float32)); np.save(out/f'X_{s}_raw.npy',np.stack(raw[s]).astype(np.float32)); np.save(out/f'y_{s}.npy',np.array(Y[s],dtype=np.int64))
    write_csv(out/'metadata.csv',meta); write_csv(out/'rejected_notes.csv',rejected)
    (out/'dataset_statistics.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    config={'sample_rate':RATE,'input_samples':N,'pre_attack_ms':PRE*1000,'max_normalization_gain':MAX_GAIN,'min_peak':MIN_PEAK,'labels':LABELS,'groups':GROUPS,'normalization':'min(1/peak, max_gain) per crop','alignment':'existing accepted RMS audit','resampling':'scipy.signal.resample_poly with 50ms context','input_layout':'N x 512; add channel dimension in training'}
    (out/'preprocessing_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(json.dumps(stats,indent=2)); print(f'Exported {len(meta)} notes to {out}')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path, nargs='?',
                   default=PROJECT_ROOT / 'Dataset' / 'IDMT-SMT-GUITAR_V2')
    p.add_argument('audit', type=Path, nargs='?',
                   default=PROJECT_ROOT / 'Results' / 'full_onset_audit' / 'onset_audit_all.csv')
    p.add_argument('--matches', type=Path,
                   default=PROJECT_ROOT / 'Results' / 'xml_wav_matches.csv')
    p.add_argument('--out', type=Path, help='Override output directory')
    p.add_argument('--review', action='store_true', help='Generate review plots instead of exporting arrays')
    args = p.parse_args()
    out = args.out if args.out is not None else (
        PROJECT_ROOT / 'Results' / 'final_review' if args.review
        else PROJECT_ROOT / 'Dataset' / 'Processed')
    subset = args.dataset / 'dataset2'
    if not subset.is_dir():
        p.error(f'Dataset folder not found: {subset}')
    if not args.audit.is_file():
        p.error(f'Onset audit CSV not found: {args.audit}')
    if args.review and not args.matches.is_file():
        p.error(f'XML/WAV matching report not found: {args.matches}')
    index = defaultdict(list)
    for wav in sorted(subset.rglob('*')):
        if wav.is_file() and wav.suffix.lower() == '.wav':
            index[wav.name.lower()].append(wav)
    rows = read_csv(args.audit)
    print(f'Project root: {PROJECT_ROOT}')
    print(f'Dataset: {subset}')
    print(f'Onset audit: {args.audit}')
    print(f'Output: {out}')
    print(f'Found {sum(map(len,index.values()))} WAV files and {len(rows)} audited events.')
    if args.review:
        review(rows, index, read_csv(args.matches), out)
    else:
        export(rows, index, out)

if __name__ == '__main__':
    main()

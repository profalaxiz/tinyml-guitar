import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model_temporal import GuitarCNNTemporal
from data_loader import ROOT, DATA_DIR, CLASSES, load_dataset

SHIFT = 24
DEN = 1 << SHIFT
LAYERS = ('conv1', 'conv2', 'fc')


def round_float(x):
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def quantize_int8(x, scale):
    return np.clip(round_float(np.asarray(x, dtype=np.float64) / scale), -127, 127).astype(np.int8)


def scale_for(max_abs):
    return float(max_abs) / 127 if max_abs > 0 else 1.0


def round_divide(x, denominator):
    x = np.asarray(x, dtype=np.int64)
    return np.sign(x) * ((np.abs(x) + denominator // 2) // denominator)


def requantize(acc, multiplier, relu=False):
    q = round_divide(acc.astype(np.int64) * int(multiplier), DEN)
    return np.clip(q, 0 if relu else -127, 127).astype(np.int8)


def calibrate(model, train):
    maxima = dict(conv1=0.0, conv2=0.0, output=0.0)
    model.eval()
    with torch.no_grad():
        for x, _ in torch.utils.data.DataLoader(train, batch_size=32):
            a = model.relu(model.conv1(x))
            b = model.relu(model.conv2(model.pool(a)))
            logits = model.fc(model.gap(b).flatten(1))
            for name, value in [('conv1', a), ('conv2', b), ('output', logits)]:
                maxima[name] = max(maxima[name], value.abs().max().item())
    return dict(input=1.0/127, **{k: scale_for(v) for k, v in maxima.items()})


def build_quantized(model, scales):
    params = {'shift': np.array(SHIFT, dtype=np.int32)}
    for k, v in scales.items():
        params[k + '_scale'] = np.array(v, dtype=np.float64)
    for name, s_in, s_out in [
        ('conv1', scales['input'], scales['conv1']),
        ('conv2', scales['conv1'], scales['conv2']),
        ('fc', scales['conv2'], scales['output']),
    ]:
        layer = getattr(model, name)
        w = layer.weight.detach().cpu().numpy()
        b = layer.bias.detach().cpu().numpy()
        s_w = scale_for(np.max(np.abs(w)))
        qw = quantize_int8(w, s_w)
        qb = round_float(b.astype(np.float64) / (s_in * s_w))
        bound = 127 * np.abs(qw.astype(np.int64)).reshape(len(qw), -1).sum(1) + np.abs(qb)
        if not np.isfinite(bound).all() or np.any(bound > np.iinfo(np.int32).max):
            raise OverflowError(f'{name}: INT32 accumulator bound exceeded')
        multiplier = int(round_float(s_in * s_w / s_out * DEN))
        if not 0 < multiplier <= np.iinfo(np.int32).max:
            raise ValueError(f'{name}: scale ratio not supported by Q24 multiplier')
        params[name + '_w'] = qw
        params[name + '_b'] = qb.astype(np.int32)
        params[name + '_mult'] = np.array(multiplier, dtype=np.int32)
        params[name + '_weight_scale'] = np.array(s_w, dtype=np.float64)
    return params


def conv_acc(x, w, b, stride):
    k = w.shape[2]
    windows = sliding_window_view(x, k, axis=2)[:, :, ::stride, :]
    n, c, length, _ = windows.shape
    columns = windows.transpose(0, 2, 1, 3).reshape(n, length, c*k).astype(np.int32)
    weights = w.reshape(w.shape[0], -1).astype(np.int32)
    acc = columns @ weights.T + b
    return acc.transpose(0, 2, 1)


def infer_int8(x, p):
    if x.dtype != np.int8 or x.ndim != 3 or x.shape[1:] != (1, 512):
        raise ValueError('Expected INT8 input of shape (N, 1, 512)')
    a = requantize(conv_acc(x, p['conv1_w'], p['conv1_b'], 4), p['conv1_mult'], relu=True)
    a = a.reshape(len(x), 8, 63, 2).max(axis=3)
    b = requantize(conv_acc(a, p['conv2_w'], p['conv2_b'], 2), p['conv2_mult'], relu=True)
    sums = b.reshape(len(x), 12, 3, 10).sum(axis=3, dtype=np.int32)
    pooled = round_divide(sums, 10).astype(np.int8).reshape(len(x), 36)
    logits_acc = pooled.astype(np.int32) @ p['fc_w'].astype(np.int32).T + p['fc_b']
    return requantize(logits_acc, p['fc_mult'])


def metrics(y, pred):
    cm = np.bincount(y.astype(np.int64)*3 + pred.astype(np.int64), minlength=9).reshape(3, 3)
    tp = cm.diagonal()
    f1 = 2*tp / np.maximum(cm.sum(0)+cm.sum(1), 1)
    return dict(accuracy=float(tp.sum()/len(y)), macro_f1=float(f1.mean()),
                confusion_matrix=cm.tolist(), class_f1=dict(zip(CLASSES, f1.tolist())))


def evaluate(model, dataset, p):
    labels, fp_preds, int_preds = [], [], []
    with torch.no_grad():
        for x, y in torch.utils.data.DataLoader(dataset, batch_size=32):
            fp_preds.extend(model(x).argmax(1).tolist())
            qx = quantize_int8(x.numpy(), float(p['input_scale']))
            int_preds.extend(infer_int8(qx, p).argmax(1).tolist())
            labels.extend(y.tolist())
    y, fp, qi = map(np.asarray, (labels, fp_preds, int_preds))
    return metrics(y, fp), metrics(y, qi), float((fp == qi).mean())


def plot_confusion(cm, out):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues', vmin=0)
    fig.colorbar(im, ax=ax, label='Number of notes')
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel='Predicted class', ylabel='True class', title='INT8 CNN: validation confusion matrix')
    for i in range(3):
        for j in range(3):
            v = cm[i, j]
            pct = 100*v/max(cm[i].sum(), 1)
            ax.text(j, i, f'{v}\n({pct:.1f}%)', ha='center', va='center',
                    color='white' if v > cm.max()/2 else 'black')
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA_DIR)
    parser.add_argument('--model', type=Path, default=ROOT/'Models'/'temporal.pth')
    parser.add_argument('--model-out', type=Path, default=ROOT/'Models'/'temporal_int8.npz')
    parser.add_argument('--out', type=Path, default=ROOT/'Results'/'Quantization')
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = GuitarCNNTemporal().eval()
    model.load_state_dict(torch.load(args.model, map_location='cpu', weights_only=True))
    train = load_dataset('train', args.data)
    val = load_dataset('val', args.data)
    print('FP32 checkpoint:', args.model)
    print(f'Calibration: {len(train)} training samples | Evaluation: {len(val)} validation samples')
    scales = calibrate(model, train)
    p = build_quantized(model, scales)
    print('\nActivation scales:')
    for name, s in scales.items():
        print(f'  {name:8s} {s:.9g}')
    print('\nLayer       Weight scale     INT8 weights    INT32 biases    Q24 multiplier')
    for name in LAYERS:
        print(f'{name:8s} {float(p[name+"_weight_scale"]):15.8g} {p[name+"_w"].size:16d} {p[name+"_b"].size:15d} {int(p[name+"_mult"]):17d}')
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.model_out, **p)
    with np.load(args.model_out, allow_pickle=False) as archive:
        p = {key: archive[key] for key in archive.files}
    fp, qi, agreement = evaluate(model, val, p)
    print('\nValidation comparison:')
    print('Model       Accuracy    Macro F1')
    for name, m in [('FP32', fp), ('INT8', qi)]:
        print(f'{name:8s} {m["accuracy"]:10.2%} {m["macro_f1"]:11.4f}')
    print(f'INT8 - FP32 accuracy: {100*(qi["accuracy"]-fp["accuracy"]):+.2f} percentage points')
    print(f'Prediction agreement: {agreement:.2%}')
    print('\nINT8 confusion matrix (true rows, predicted columns; PK/MU/FS):')
    print(np.asarray(qi['confusion_matrix']))
    nw = sum(p[n+'_w'].size for n in LAYERS)
    nb = sum(p[n+'_b'].size for n in LAYERS)
    fp_bytes = (nw+nb)*4
    int_bytes = nw + nb*4
    print('\nParameter payload (excludes scale/multiplier metadata and runtime):')
    print(f'  FP32: {fp_bytes} bytes')
    print(f'  INT8 weights + INT32 biases: {int_bytes} bytes')
    print(f'  Reduction: {1-int_bytes/fp_bytes:.2%}')
    summary = dict(calibration_samples=len(train), validation_samples=len(val), test_loaded=False,
                   fp32=fp, int8=qi, prediction_agreement=agreement, activation_scales=scales,
                   weight_scales={n: float(p[n+'_weight_scale']) for n in LAYERS},
                   q24_multipliers={n: int(p[n+'_mult']) for n in LAYERS},
                   fp32_parameter_bytes=fp_bytes, int8_parameter_bytes=int_bytes,
                   multiplier_bytes=12, parameter_reduction=1-int_bytes/fp_bytes)
    (args.out/'quantization_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    plot_confusion(qi['confusion_matrix'], args.out/'confusion_matrix.png')
    print('\nQuantized model saved:', args.model_out)
    print('Results saved:', args.out)
    print('No retraining. Test split not loaded.')


if __name__ == '__main__':
    main()

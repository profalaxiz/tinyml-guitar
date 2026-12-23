import csv
import json

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from data_loader import ROOT, CLASSES, load_dataset
from model_temporal import GuitarCNNTemporal
from quantize import quantize_int8, infer_int8, metrics

MODELS = (
    ('M1', 'FP32', 'temporal.pth'),
    ('M2', 'INT8', 'temporal_int8.npz'),
    ('M3', 'Pruned FP32', 'temporal_pruned.pth'),
    ('M4', 'Pruned INT8', 'temporal_pruned_int8.npz'),
)


def predict_fp32(path, loader):
    model = GuitarCNNTemporal().eval()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    predictions = []
    with torch.no_grad():
        for x, _ in loader:
            predictions.extend(model(x).argmax(1).tolist())
    return np.asarray(predictions, dtype=np.int64)


def predict_int8(path, loader):
    with np.load(path, allow_pickle=False) as archive:
        params = {key: archive[key] for key in archive.files}
    predictions = []
    for x, _ in loader:
        qx = quantize_int8(x.numpy(), float(params['input_scale']))
        predictions.extend(infer_int8(qx, params).argmax(1).tolist())
    return np.asarray(predictions, dtype=np.int64)


def plot_matrix(cm, title, path):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=int(cm.sum(1).max()))
    fig.colorbar(im, ax=ax, label='Number of notes')
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES,
           yticklabels=CLASSES, xlabel='Predicted class', ylabel='True class',
           title=title + ': test confusion matrix')
    for i in range(3):
        for j in range(3):
            v = cm[i, j]
            pct = 100*v/max(cm[i].sum(), 1)
            ax.text(j, i, f'{v}\n({pct:.1f}%)', ha='center', va='center',
                    color='white' if v > cm.sum(1).max()/2 else 'black')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    test = load_dataset('test')
    loader = torch.utils.data.DataLoader(test, batch_size=32, shuffle=False)
    y = test.tensors[1].numpy()
    counts = np.bincount(y, minlength=3).tolist()
    if len(y) != 181 or counts != [50, 80, 51]:
        raise ValueError(f'Unexpected frozen test split: {len(y)} samples, counts {counts}')
    out = ROOT / 'Results' / 'Test'
    out.mkdir(parents=True, exist_ok=True)
    results, predictions = {}, {}
    print('Independent test set:', len(y), 'samples')
    print('Class counts:', dict(zip(CLASSES, counts)))
    print('No training, calibration or checkpoint selection.')
    print('\nModel                Accuracy    Macro F1    Correct')
    for mid, name, filename in MODELS:
        path = ROOT / 'Models' / filename
        pred = predict_fp32(path, loader) if path.suffix == '.pth' else predict_int8(path, loader)
        m = metrics(y, pred)
        cm = np.asarray(m['confusion_matrix'])
        m.update(name=name, checkpoint=filename, correct=int(cm.trace()),
                 class_recall=dict(zip(CLASSES, (cm.diagonal()/cm.sum(1)).tolist())))
        results[mid] = m
        predictions[mid] = pred
        print(f'{mid+" "+name:20s} {m["accuracy"]:9.2%} {m["macro_f1"]:11.4f} {m["correct"]:6d}/{len(y)}')
        plot_matrix(cm, mid+' '+name, out/f'{mid}_confusion_matrix.png')
    for mid, m in results.items():
        print(f'\n{mid} confusion matrix (true rows, predicted columns; PK/MU/FS):')
        print(np.asarray(m['confusion_matrix']))
    agreement = {mid: float((pred == predictions['M1']).mean()) for mid, pred in predictions.items()}
    print('\nPrediction agreement relative to M1:')
    for mid, v in agreement.items():
        print(f'  {mid}: {v:.2%}')
    summary = dict(test_samples=len(y), class_counts=dict(zip(CLASSES, counts)),
                   models=results, prediction_agreement_vs_M1=agreement)
    (out/'test_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    with (out/'test_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'accuracy', 'macro_f1', 'correct', 'total', 'PK_recall', 'MU_recall', 'FS_recall'])
        for mid, m in results.items():
            writer.writerow([mid, m['accuracy'], m['macro_f1'], m['correct'], len(y), *[m['class_recall'][c] for c in CLASSES]])
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(list(results), [100*m['accuracy'] for m in results.values()])
    ax.bar_label(bars, fmt='%.2f%%', padding=3)
    ax.set(ylim=(0, 110), ylabel='Accuracy (%)', title='Independent test accuracy')
    ax.set_xticks(range(4), [mid+'\n'+m['name'] for mid, m in results.items()])
    fig.tight_layout()
    fig.savefig(out/'test_accuracy.png', dpi=150)
    plt.close(fig)
    print('\nResults saved:', out)
    print('All four frozen model files unchanged. Evaluation completed in Python.')


if __name__ == '__main__':
    main()

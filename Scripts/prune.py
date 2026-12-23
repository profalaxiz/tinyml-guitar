import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import prune
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model_temporal import GuitarCNNTemporal
from data_loader import ROOT, DATA_DIR, CLASSES, make_loaders
from train_temporal import run_epoch
from quantize import metrics

LAYERS = ('conv1', 'conv2', 'fc')
AMOUNT = 0.5
LR = 0.0001


def evaluate(model, loader):
    model.eval()
    labels, predictions = [], []
    loss = 0.0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            loss += nn.functional.cross_entropy(logits, y, reduction='sum').item()
            labels.extend(y.tolist())
            predictions.extend(logits.argmax(1).tolist())
    result = metrics(np.asarray(labels), np.asarray(predictions))
    result['loss'] = loss / len(labels)
    return result


def plot_confusion(cm, path):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues', vmin=0)
    fig.colorbar(im, ax=ax, label='Number of notes')
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES,
           yticklabels=CLASSES, xlabel='Predicted class', ylabel='True class',
           title='Pruned FP32 CNN: validation confusion matrix')
    for i in range(3):
        for j in range(3):
            v = cm[i, j]
            pct = 100 * v / max(cm[i].sum(), 1)
            ax.text(j, i, f'{v}\n({pct:.1f}%)', ha='center', va='center',
                    color='white' if v > cm.max()/2 else 'black')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA_DIR)
    parser.add_argument('--model', type=Path, default=ROOT/'Models'/'temporal.pth')
    parser.add_argument('--model-out', type=Path, default=ROOT/'Models'/'temporal_pruned.pth')
    parser.add_argument('--out', type=Path, default=ROOT/'Results'/'Pruning')
    parser.add_argument('--epochs', type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 0:
        parser.error('--epochs must be nonnegative')
    if args.model.resolve() == args.model_out.resolve():
        parser.error('Output must not overwrite the FP32 reference model')
    torch.manual_seed(42)
    torch.set_num_threads(2)
    train, val = make_loaders(batch_size=32, data_dir=args.data)
    model = GuitarCNNTemporal()
    model.load_state_dict(torch.load(args.model, map_location='cpu', weights_only=True))
    baseline = evaluate(model, val)
    print('Reference:', args.model)
    print(f'Train: {len(train.dataset)} | Validation: {len(val.dataset)}')
    print(f'FP32 reference: accuracy={baseline["accuracy"]:.2%}, macro F1={baseline["macro_f1"]:.4f}')

    pairs = [(getattr(model, name), 'weight') for name in LAYERS]
    prune.global_unstructured(pairs, pruning_method=prune.L1Unstructured, amount=AMOUNT)
    total = sum(layer.weight_mask.numel() for layer, _ in pairs)
    masked = sum(int((layer.weight_mask == 0).sum()) for layer, _ in pairs)
    assert total == 660 and masked == 330
    print('\nGlobal magnitude pruning (biases excluded):')
    for name in LAYERS:
        mask = getattr(model, name).weight_mask
        n = int((mask == 0).sum())
        print(f'  {name:6s}: {n:3d}/{mask.numel():3d} masked ({n/mask.numel():.2%})')
    print(f'  Total: {masked}/{total} masked ({masked/total:.2%})')

    immediate = evaluate(model, val)
    print(f'Immediately after pruning: accuracy={immediate["accuracy"]:.2%}, macro F1={immediate["macro_f1"]:.4f}')
    best = immediate
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    history = []
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    print(f'\nMasked fine-tuning: {args.epochs} epochs | Adam | LR: {LR} | Batch: 32')
    print('Epoch | Train loss | Train acc | Val loss | Val acc | Val macro F1')
    for epoch in range(1, args.epochs + 1):
        tl, ta, tf = run_epoch(model, train, criterion, optimizer)
        result = evaluate(model, val)
        history.append(dict(epoch=epoch, train_loss=tl, train_accuracy=ta, validation=result))
        improved = (result['macro_f1'] > best['macro_f1'] + 1e-8 or
                    (abs(result['macro_f1']-best['macro_f1']) <= 1e-8 and result['loss'] < best['loss'] - 1e-8))
        if improved:
            best, best_epoch = result, epoch
            best_state = copy.deepcopy(model.state_dict())
        print(f'{epoch:5d} | {tl:10.4f} | {ta:9.2%} | {result["loss"]:8.4f} | {result["accuracy"]:7.2%} | {result["macro_f1"]:12.4f}' + (' *' if improved else ''), flush=True)

    model.load_state_dict(best_state)
    layer_stats = {}
    for name in LAYERS:
        layer = getattr(model, name)
        mask = layer.weight_mask.detach().clone()
        prune.remove(layer, 'weight')
        w = layer.weight.detach()
        assert torch.all(w[mask == 0] == 0)
        layer_stats[name] = dict(weights=w.numel(), masked=int((mask == 0).sum()),
                                 zeros=int((w == 0).sum()))
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.model_out)
    restored = GuitarCNNTemporal()
    restored.load_state_dict(torch.load(args.model_out, map_location='cpu', weights_only=True))
    final = evaluate(restored, val)
    assert final['confusion_matrix'] == best['confusion_matrix']
    zeros = sum(v['zeros'] for v in layer_stats.values())
    biases = sum(getattr(restored, name).bias.numel() for name in LAYERS)
    dense_bytes = 4 * (total + biases)
    nonzero_payload = 4 * (total - zeros + biases)
    print('\nValidation comparison:')
    print('Model                  Accuracy   Macro F1')
    for name, result in [('FP32 reference', baseline), ('Pruned, before tuning', immediate), ('Pruned, selected', final)]:
        print(f'{name:22s} {result["accuracy"]:8.2%} {result["macro_f1"]:10.4f}')
    print(f'Best fine-tuning epoch: {best_epoch} (0 = immediately after pruning)')
    print(f'Actual zero weights: {zeros}/{total} ({zeros/total:.2%})')
    print('Final confusion matrix (true rows, predicted columns):')
    print(np.asarray(final['confusion_matrix']))
    print(f'Dense parameter payload: {dense_bytes} bytes (unchanged)')
    print(f'Nonzero weights + biases only: {nonzero_payload} bytes (theoretical; excludes sparse indices)')
    print('Dense MAC count unchanged; no sparse inference used.')
    summary = dict(training_samples=len(train.dataset), validation_samples=len(val.dataset),
                   test_loaded=False, target_sparsity=AMOUNT, weights=total, masked_weights=masked,
                   zero_weights=zeros, actual_sparsity=zeros/total, layer_stats=layer_stats,
                   fp32=baseline, immediately_pruned=immediate, pruned=final,
                   fine_tuning_epochs=args.epochs, best_epoch=best_epoch, learning_rate=LR,
                   dense_parameter_bytes=dense_bytes, theoretical_nonzero_payload_bytes=nonzero_payload,
                   history=history)
    (args.out/'pruning_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    plot_confusion(final['confusion_matrix'], args.out/'confusion_matrix.png')
    print('Pruned model saved:', args.model_out)
    print('Results saved:', args.out)
    print('Original model unchanged. Test split not loaded.')

if __name__ == '__main__':
    main()

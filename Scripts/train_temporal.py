import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn

from model_temporal import GuitarCNNTemporal
from data_loader import make_loaders, DATA_DIR, ROOT


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total = 0
    confusion = torch.zeros((3, 3), dtype=torch.int64)
    with torch.set_grad_enabled(training):
        for x, y in loader:
            if training:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * y.numel()
            total += y.numel()
            predictions = logits.detach().argmax(dim=1)
            confusion += torch.bincount(y * 3 + predictions, minlength=9).reshape(3, 3)
    tp = confusion.diag().float()
    denom = confusion.sum(0) + confusion.sum(1)
    macro_f1 = (2 * tp / denom.clamp_min(1)).mean().item()
    return total_loss / total, confusion.trace().item() / total, macro_f1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--data', type=Path, default=DATA_DIR)
    parser.add_argument('--out', type=Path, default=ROOT / 'Results' / 'Training_V2')
    parser.add_argument('--model-out', type=Path, default=ROOT / 'Models' / 'temporal.pth')
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1:
        parser.error('epochs and patience must be positive')
    torch.manual_seed(42)
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader = make_loaders(batch_size=32, data_dir=args.data)
    model = GuitarCNNTemporal()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_f1 = -1.0
    best_loss = float('inf')
    best_epoch = 0
    stale = 0
    history = []
    print(f'CPU | Train: {len(train_loader.dataset)} | Validation: {len(val_loader.dataset)}')
    print('Adam | LR: 0.001 | Batch: 32 | CrossEntropyLoss | Seed: 42')
    print('Epoch | Train loss | Train acc | Val loss | Val acc | Val macro F1')
    for epoch in range(1, args.epochs + 1):
        tl, ta, tf = run_epoch(model, train_loader, criterion, optimizer)
        vl, va, vf = run_epoch(model, val_loader, criterion)
        history.append(dict(epoch=epoch, train_loss=tl, train_accuracy=ta,
                            train_macro_f1=tf, val_loss=vl, val_accuracy=va, val_macro_f1=vf))
        improved = vf > best_f1 + 1e-8 or (abs(vf - best_f1) <= 1e-8 and vl < best_loss - 1e-8)
        if improved:
            best_f1, best_loss, best_epoch = vf, vl, epoch
            torch.save(model.state_dict(), args.model_out)
            stale = 0
        else:
            stale += 1
        print(f'{epoch:5d} | {tl:10.4f} | {ta:9.2%} | {vl:8.4f} | {va:7.2%} | {vf:12.4f}' + (' *' if improved else ''), flush=True)
        if stale >= args.patience:
            print(f'Early stopping at epoch {epoch}.')
            break
    with (args.out / 'training_history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    epochs = [r['epoch'] for r in history]
    for metric, ylabel, filename in [('loss', 'Cross-entropy loss', 'loss_curve.png'),
                                     ('accuracy', 'Accuracy (%)', 'accuracy_curve.png')]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for split, label in [('train', 'Training'), ('val', 'Validation')]:
            vals = [r[f'{split}_{metric}'] for r in history]
            if metric == 'accuracy':
                vals = [100*v for v in vals]
            ax.plot(epochs, vals, label=label)
        ax.axvline(best_epoch, linestyle='--', color='gray', label=f'Best epoch ({best_epoch})')
        ax.set(xlabel='Epoch', ylabel=ylabel, title=f'Temporal CNN (V2): {metric}')
        ax.legend()
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(args.out / filename, dpi=150)
        plt.close(fig)
    best = history[best_epoch - 1]
    summary = dict(best_epoch=best_epoch, epochs_completed=len(history),
                   train_accuracy=best['train_accuracy'], val_accuracy=best['val_accuracy'],
                   val_loss=best_loss, val_macro_f1=best_f1, seed=42, batch_size=32,
                   learning_rate=0.001, patience=args.patience, test_loaded=False)
    (args.out / 'training_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print('\nBest checkpoint:')
    print(f'  Epoch: {best_epoch}')
    print(f'  Training accuracy (during epoch): {best["train_accuracy"]:.2%}')
    print(f'  Validation accuracy: {best["val_accuracy"]:.2%}')
    print(f'  Validation macro F1: {best_f1:.4f}')
    print(f'  Validation loss: {best_loss:.4f}')
    print('Model saved:', args.model_out)
    print('Training results:', args.out)
    print('Test split not loaded.')


if __name__ == '__main__':
    main()

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

from model_temporal import GuitarCNNTemporal
from data_loader import load_dataset, ROOT, DATA_DIR, CLASSES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA_DIR)
    parser.add_argument('--model', type=Path, default=ROOT / 'Models' / 'temporal.pth')
    parser.add_argument('--out', type=Path, default=ROOT / 'Results' / 'Evaluation_V2')
    args = parser.parse_args()
    torch.set_num_threads(2)
    dataset = load_dataset('val', args.data)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    model = GuitarCNNTemporal()
    model.load_state_dict(torch.load(args.model, map_location='cpu', weights_only=True))
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction='sum')
    cm = torch.zeros((3, 3), dtype=torch.int64)
    total_loss = 0.0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            total_loss += criterion(logits, y).item()
            pred = logits.argmax(dim=1)
            cm += torch.bincount(y * 3 + pred, minlength=9).reshape(3, 3)

    support = cm.sum(dim=1)
    predicted = cm.sum(dim=0)
    tp = cm.diag().double()
    precision = tp / predicted.clamp_min(1)
    recall = tp / support.clamp_min(1)
    f1 = 2 * tp / (support + predicted).clamp_min(1)
    accuracy = cm.trace().item() / len(dataset)
    macro_f1 = f1.mean().item()
    loss = total_loss / len(dataset)
    print('Checkpoint:', args.model)
    print('Validation samples:', len(dataset))
    print(f'Correct predictions: {cm.trace().item()}/{len(dataset)}')
    print(f'Accuracy: {accuracy:.2%}')
    print(f'Loss: {loss:.4f}')
    print(f'Macro F1: {macro_f1:.4f}')
    print('\nConfusion matrix (rows = true, columns = predicted):')
    print('       ' + ''.join(f'{c:>8}' for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f'{c:>7}' + ''.join(f'{v:8d}' for v in cm[i].tolist()))
    print('\nClass | Precision | Recall | F1 | Support')
    rows = []
    for i, c in enumerate(CLASSES):
        row = dict(class_name=c, precision=precision[i].item(), recall=recall[i].item(),
                   f1=f1[i].item(), support=support[i].item())
        rows.append(row)
        print(f'{c:>5} | {row["precision"]:9.2%} | {row["recall"]:6.2%} | {row["f1"]:.4f} | {row["support"]:7d}')

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'class_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(split='val', samples=len(dataset), accuracy=accuracy, loss=loss,
                   macro_f1=macro_f1, labels=list(CLASSES), confusion_matrix=cm.tolist(),
                   class_metrics=rows, test_loaded=False)
    (args.out / 'evaluation_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm.numpy(), cmap='Blues', vmin=0)
    fig.colorbar(image, ax=ax, label='Number of notes')
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel='Predicted class', ylabel='True class', title='Temporal CNN (V2): validation confusion matrix')
    for i in range(3):
        for j in range(3):
            count = cm[i, j].item()
            pct = count / support[i].item() * 100
            ax.text(j, i, f'{count}\n({pct:.1f}%)', ha='center', va='center',
                    color='white' if count > cm.max().item() / 2 else 'black')
    fig.tight_layout()
    fig.savefig(args.out / 'confusion_matrix.png', dpi=150)
    plt.close(fig)
    print('\nResults saved:', args.out)
    print('No training performed. Test split not loaded.')


if __name__ == '__main__':
    main()

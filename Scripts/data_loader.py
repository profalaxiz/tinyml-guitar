from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import GuitarCNN

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'Dataset' / 'Processed'
BATCH_SIZE = 32
CLASSES = ('PK', 'MU', 'FS')


def load_dataset(split, data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    x = np.load(data_dir / f'X_{split}.npy', allow_pickle=False)
    y = np.load(data_dir / f'y_{split}.npy', allow_pickle=False)

    if x.ndim != 2 or x.shape[1] != 512 or y.shape != (len(x),) or len(x) == 0:
        raise ValueError(f'{split}: invalid shapes {x.shape}, {y.shape}')
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 1.00001:
        raise ValueError(f'{split}: invalid or out-of-range normalized waveform')
    if not np.issubdtype(y.dtype, np.integer) or set(y.tolist()) != {0, 1, 2}:
        raise ValueError(f'{split}: expected integer labels 0, 1, 2')

    x = torch.from_numpy(x).float().unsqueeze(1)
    y = torch.from_numpy(y).long()
    return TensorDataset(x, y)


def make_loaders(batch_size=BATCH_SIZE, data_dir=DATA_DIR):
    train = load_dataset('train', data_dir)
    val = load_dataset('val', data_dir)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(42))
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def main():
    torch.manual_seed(42)
    print('Dataset:', DATA_DIR)
    train_loader, val_loader = make_loaders()
    for name, loader in [('Train', train_loader), ('Validation', val_loader)]:
        x, y = loader.dataset.tensors
        counts = torch.bincount(y, minlength=3).tolist()
        print(f'\n{name}:')
        print('  X shape:', tuple(x.shape), '| dtype:', x.dtype)
        print('  y shape:', tuple(y.shape), '| dtype:', y.dtype)
        print('  Class counts:', dict(zip(CLASSES, counts)))
        print(f'  Amplitude range: [{x.min().item():.6f}, {x.max().item():.6f}]')
        print('  Batches:', len(loader))
        print('  Last batch size:', len(y) % BATCH_SIZE or BATCH_SIZE)

    x_batch, y_batch = next(iter(train_loader))
    model = GuitarCNN().eval()
    with torch.no_grad():
        logits = model(x_batch)
    assert logits.shape == (len(y_batch), 3)
    assert torch.isfinite(logits).all()
    print('\nFirst training batch:')
    print('  X:', tuple(x_batch.shape))
    print('  y:', tuple(y_batch.shape))
    print('  First five labels:', y_batch[:5].tolist())
    print('  CNN output:', tuple(logits.shape))
    print('\nDataset and batch checks passed. No training performed.')
    print('Test split not loaded.')


if __name__ == '__main__':
    main()

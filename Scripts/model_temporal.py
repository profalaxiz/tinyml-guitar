import torch
import torch.nn as nn


class GuitarCNNTemporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 8, kernel_size=9, stride=4)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv1d(8, 12, kernel_size=5, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(3)
        self.fc = nn.Linear(36, 3)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.gap(x)
        x = x.flatten(start_dim=1)
        return self.fc(x)


if __name__ == '__main__':
    torch.manual_seed(42)
    model = GuitarCNNTemporal()
    model.eval()
    x = torch.rand(1, 1, 512) * 2 - 1

    print(model)
    print('\nLayer output shapes:')
    with torch.no_grad():
        print('Input:', tuple(x.shape))
        a = model.relu(model.conv1(x))
        print('Conv1 + ReLU:', tuple(a.shape))
        a = model.pool(a)
        print('MaxPool:', tuple(a.shape))
        a = model.relu(model.conv2(a))
        print('Conv2 + ReLU:', tuple(a.shape))
        a = model.gap(a)
        print('Temporal average pooling:', tuple(a.shape))
        print('Flatten:', tuple(a.flatten(start_dim=1).shape))
        logits = model(x)
        print('Output:', tuple(logits.shape))
        print('\nLogits:', logits.tolist())
        print('Probabilities:', torch.softmax(logits, dim=1).tolist())
        print('Predicted class:', logits.argmax(dim=1).item())

    parameters = sum(p.numel() for p in model.parameters())
    print('\nTotal parameters:', parameters)
    print('FP32 parameter storage:', parameters * 4, 'bytes')
    assert tuple(logits.shape) == (1, 3)
    assert parameters == 683
    with torch.no_grad():
        assert model(torch.zeros(32, 1, 512)).shape == (32, 3)
    print('Model shape checks passed.')

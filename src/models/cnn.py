import torch.nn as nn


def _norm(norm, channels):
    if norm == 'none' or norm is None:
        return nn.Identity()
    if norm == 'ln':
        return nn.GroupNorm(1, channels)
    if norm == 'gn':
        return nn.GroupNorm(8, channels)
    raise ValueError(f"unknown norm: {norm}")


class CNN(nn.Module):
    def __init__(self, num_classes=10, norm='none'):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 5)
        self.norm1 = _norm(norm, 16)
        self.conv2 = nn.Conv2d(16, 32, 5)
        self.norm2 = _norm(norm, 32)
        self.pool  = nn.MaxPool2d(2)
        self.relu  = nn.ReLU()
        self.fc    = nn.Linear(32 * 4 * 4, num_classes)  # fc = last layer (Phase 3 grad)

    def forward(self, x):
        x = self.pool(self.relu(self.norm1(self.conv1(x))))  # 28→12
        x = self.pool(self.relu(self.norm2(self.conv2(x))))  # 12→4
        return self.fc(x.flatten(1))


class CifarCNN3(nn.Module):
    # 3-layer CNN, no BatchNorm (bs=1 streaming constraint) — CIFAR-10 fair baseline
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool  = nn.MaxPool2d(2)
        self.relu  = nn.ReLU()
        self.fc    = nn.Linear(128 * 4 * 4, num_classes)  # 2048→10, grad dim=20480

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))  # 32→16
        x = self.pool(self.relu(self.conv2(x)))  # 16→8
        x = self.pool(self.relu(self.conv3(x)))  # 8→4
        return self.fc(x.flatten(1))

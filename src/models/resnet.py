import torch.nn as nn
import torch.nn.functional as F


def _norm(norm, channels):
    if norm == 'gn':
        return nn.GroupNorm(8, channels)
    if norm == 'ln':
        return nn.GroupNorm(1, channels)
    if norm == 'bn':
        return nn.BatchNorm2d(channels)   # breaks at batch size 1 — ablation only
    return nn.Identity()


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride, norm):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1    = _norm(norm, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2    = _norm(norm, cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                       _norm(norm, cout))

    def forward(self, x):
        h = F.relu(self.n1(self.conv1(x)))
        h = self.n2(self.conv2(h))
        return F.relu(h + self.short(x))


class ResNet(nn.Module):
    # CIFAR ResNet: 3x3 stem, no maxpool. GroupNorm default — BatchNorm is invalid at bs=1.
    def __init__(self, blocks=(2, 2, 2, 2), widths=(64, 128, 256, 512),
                 num_classes=10, norm='gn', in_ch=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, widths[0], 3, 1, 1, bias=False)
        self.n1    = _norm(norm, widths[0])
        layers, cin = [], widths[0]
        for i, (n, w) in enumerate(zip(blocks, widths)):
            for j in range(n):
                layers.append(BasicBlock(cin, w, 2 if (j == 0 and i > 0) else 1, norm))
                cin = w
        self.layers = nn.Sequential(*layers)
        self.fc     = nn.Linear(cin, num_classes)   # fc = last layer (Phase 3 grad)

    def forward(self, x):
        h = F.relu(self.n1(self.conv1(x)))
        h = self.layers(h)
        h = F.adaptive_avg_pool2d(h, 1).flatten(1)
        return self.fc(h)


def resnet18(num_classes=10, norm='gn'):
    return ResNet((2, 2, 2, 2), (64, 128, 256, 512), num_classes, norm)


def resnet9(num_classes=10, norm='gn'):
    # 4 blocks, half width — bs=1 streaming is compute-bound, ResNet-18 costs ~4x per sample
    return ResNet((1, 1, 1, 1), (32, 64, 128, 256), num_classes, norm)

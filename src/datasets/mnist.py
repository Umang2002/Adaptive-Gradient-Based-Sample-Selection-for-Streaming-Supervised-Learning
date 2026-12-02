import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_mnist(data_dir='data/', test_batch=256):
    t = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_dataset = datasets.MNIST(data_dir, train=True,  download=True, transform=t)
    test_loader   = DataLoader(
        datasets.MNIST(data_dir, train=False, download=True, transform=t),
        batch_size=test_batch, shuffle=False, num_workers=0,
    )
    return train_dataset, test_loader

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_cifar10(data_dir='data/', test_batch=256):
    t = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    train_dataset = datasets.CIFAR10(data_dir, train=True,  download=True, transform=t)
    test_loader   = DataLoader(
        datasets.CIFAR10(data_dir, train=False, download=True, transform=t),
        batch_size=test_batch, shuffle=False, num_workers=0,
    )
    return train_dataset, test_loader

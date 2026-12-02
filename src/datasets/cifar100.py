from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_cifar100(data_dir='data/', test_batch=256):
    t = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4865, 0.4409),
                             (0.2673, 0.2564, 0.2762)),
    ])
    train_dataset = datasets.CIFAR100(data_dir, train=True,  download=True, transform=t)
    test_loader   = DataLoader(
        datasets.CIFAR100(data_dir, train=False, download=True, transform=t),
        batch_size=test_batch, shuffle=False, num_workers=0,
    )
    return train_dataset, test_loader

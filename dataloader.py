import torch
from torchvision import datasets, transforms
from cutout import Cutout
from subpolicy import SubPolicy
from cifarpolicy import CIFAR10Policy
from torch.utils.data import DataLoader, Subset

# CIFAR-10 channel mean / std used for training (keep identical everywhere)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

train_transform = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                      transforms.RandomHorizontalFlip(),
                                      #CIFAR10Policy(),
                                      transforms.ToTensor(),
                                      transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
                                      Cutout(n_holes=1, length=16)
                                      ])
test_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)])


def GetCifar10(batchsize, download, root='./data', num_workers=2):
    """Augmented training loader + test loader (used for training)."""
    train_data = datasets.CIFAR10(root, train=True, transform=train_transform, download=download)
    test_data = datasets.CIFAR10(root, train=False, transform=test_transform, download=download)
    train_dataloader = DataLoader(train_data, batch_size=batchsize, shuffle=True, num_workers=num_workers)
    test_dataloader = DataLoader(test_data, batch_size=batchsize, shuffle=False, num_workers=num_workers)
    return train_dataloader, test_dataloader


def GetCifar10Test(batchsize=256, download=False, root='./data', num_workers=2):
    """Test set only, no augmentation."""
    test_data = datasets.CIFAR10(root, train=False, transform=test_transform, download=download)
    return DataLoader(test_data, batch_size=batchsize, shuffle=False, num_workers=num_workers)


def GetCifar10Calib(num_images=2560, batchsize=128, download=False, root='./data', seed=0, num_workers=2):
    """
    Calibration loader for quantization: a fixed random subset of the TRAINING set
    (never the test set) with the TEST transform, i.e. no crop/flip/Cutout, so the
    observed activation ranges match what the model sees at inference.
    """
    train_data = datasets.CIFAR10(root, train=True, transform=test_transform, download=download)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(train_data), generator=g)[:num_images].tolist()
    return DataLoader(Subset(train_data, idx), batch_size=batchsize, shuffle=False, num_workers=num_workers)

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch

def get_data_loader(data_dir: str = "./data", batch_size: int = 128, train: bool = True):
    # MNIST normalized to [-1, 1] to match Tanh
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    ds = datasets.MNIST(root=data_dir, train=train, transform=tfm, download=True)
    pin = torch.cuda.is_available()  # only pin if a CUDA device exists
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=2, pin_memory=pin)

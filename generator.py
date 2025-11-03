import os
import torch
from torchvision.utils import save_image, make_grid

@torch.no_grad()
def generate_samples(generator, device="cpu", num_samples: int = 16, z_dim: int = 100, out_path: str = "./outputs/samples.png"):
    generator.eval()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    z = torch.randn(num_samples, z_dim, device=device)
    imgs = generator(z).cpu()
    grid = make_grid(imgs, nrow=int(num_samples**0.5), normalize=True, value_range=(-1,1))
    save_image(grid, out_path)
    return out_path

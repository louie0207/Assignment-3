from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

@torch.no_grad()
def _sample_fixed(G, device, fixed_z):
    G.eval()
    imgs = G(fixed_z.to(device)).cpu()
    G.train()
    return imgs

def train_gan(
    model: Dict[str, torch.nn.Module],
    train_loader,
    device: str = "cpu",
    epochs: int = 5,
    z_dim: int = 100,
    lr: float = 2e-4,
    beta1: float = 0.5,
    beta2: float = 0.999,
    sample_every: int = 1,
    out_dir: str = "./outputs",
    checkpoints_dir: str = "./checkpoints",
    criterion: Optional[nn.Module] = None,
):
    G = model["generator"].to(device)
    D = model["discriminator"].to(device)

    if criterion is None:
        # Use BCE in vanilla GANs (Module 6). We'll use logits for stability.
        criterion = nn.BCEWithLogitsLoss()

    optG = optim.Adam(G.parameters(), lr=lr, betas=(beta1, beta2))
    optD = optim.Adam(D.parameters(), lr=lr, betas=(beta1, beta2))

    real_label = 1.0
    fake_label = 0.0

    fixed_z = torch.randn(64, z_dim, device=device)

    for epoch in range(1, epochs + 1):
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        d_running, g_running = 0.0, 0.0

        for real, _ in loop:
            real = real.to(device)

            # -------------------------
            # 1) Update Discriminator
            # -------------------------
            D.zero_grad(set_to_none=True)
            bsz = real.size(0)
            label_real = torch.full((bsz, 1), real_label, device=device)
            out_real = D(real)
            loss_D_real = criterion(out_real, label_real)

            z = torch.randn(bsz, z_dim, device=device)
            fake = G(z)
            label_fake = torch.full((bsz, 1), fake_label, device=device)
            out_fake = D(fake.detach())
            loss_D_fake = criterion(out_fake, label_fake)

            loss_D = loss_D_real + loss_D_fake
            loss_D.backward()
            optD.step()

            # -------------------------
            # 2) Update Generator
            # -------------------------
            G.zero_grad(set_to_none=True)
            out_fake_forG = D(fake)
            # generator wants D(fake) -> 1
            loss_G = criterion(out_fake_forG, label_real)
            loss_G.backward()
            optG.step()

            d_running += loss_D.item() * bsz
            g_running += loss_G.item() * bsz
            loop.set_postfix(D=f"{loss_D.item():.3f}", G=f"{loss_G.item():.3f}")

        avg_D = d_running / len(train_loader.dataset)
        avg_G = g_running / len(train_loader.dataset)

        # periodic samples
        if epoch % sample_every == 0:
            imgs = _sample_fixed(G, device, fixed_z)
            _save_grid(imgs, f"{out_dir}/samples_epoch_{epoch:03d}.png")

        # save checkpoint
        _save_ckpt({"G": G, "D": D}, f"{checkpoints_dir}/gan_epoch_{epoch:03d}.pt")

    return model

def _save_grid(tensor_bchw, path):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    from torchvision.utils import save_image, make_grid
    grid = make_grid(tensor_bchw, nrow=8, normalize=True, value_range=(-1, 1))
    save_image(grid, path)

def _save_ckpt(model_dict, path):
    import os, torch
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "G": model_dict["G"].state_dict(),
            "D": model_dict["D"].state_dict(),
        },
        path,
    )

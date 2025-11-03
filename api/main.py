# --- make parent (assignment3/) importable ---
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# ------------------------------------------------

import glob
import torch
from fastapi import FastAPI
from pydantic import BaseModel

from helper_lib.data_loader import get_data_loader
from helper_lib.model import get_model
from helper_lib.trainer import train_gan
from helper_lib.utils import set_seed, load_checkpoint, init_weights
from generator import generate_samples

app = FastAPI(title="Assignment 3 GAN API")

class TrainConfig(BaseModel):
    epochs: int = 2
    batch_size: int = 128
    z_dim: int = 100
    lr: float = 1e-4
    beta1: float = 0.5
    beta2: float = 0.999

@app.get("/")
def health():
    return {"status": "ok", "service": "Assignment 3 – MNIST GAN"}

@app.post("/gan/train")
def train(cfg: TrainConfig):
    try:
        set_seed(42)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        loader = get_data_loader("./data", batch_size=cfg.batch_size, train=True)

        models = get_model("GAN", z_dim=cfg.z_dim)
        # optional stability init
        models["generator"].apply(init_weights)
        models["discriminator"].apply(init_weights)

        train_gan(
            models, loader,
            device=device, epochs=cfg.epochs, z_dim=cfg.z_dim,
            lr=cfg.lr, beta1=cfg.beta1, beta2=cfg.beta2,
            out_dir="./outputs", checkpoints_dir="./checkpoints"
        )
        last_ckpt = sorted(glob.glob("./checkpoints/gan_epoch_*.pt"))[-1]
        return {"checkpoint": last_ckpt}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}

@app.get("/gan/sample")
def sample(num: int = 16, z_dim: int = 100, checkpoint: str | None = None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = get_model("GAN", z_dim=z_dim)
    G, D = models["generator"], models["discriminator"]

    used_ckpt = None
    if checkpoint is None:
        ckpts = sorted(glob.glob("./checkpoints/gan_epoch_*.pt"))
        if ckpts:
            used_ckpt = ckpts[-1]
    else:
        used_ckpt = checkpoint

    if used_ckpt:
        # CPU map_location is safest everywhere
        load_checkpoint(G, D, used_ckpt, map_location="cpu")

    out_path = "./outputs/samples_api.png"
    generate_samples(G.to(device), device=device, num_samples=num, z_dim=z_dim, out_path=out_path)
    return {"samples_path": out_path, "used_checkpoint": used_ckpt}

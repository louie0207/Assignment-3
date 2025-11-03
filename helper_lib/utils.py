import os
import torch
import random
import numpy as np
import torch.nn as nn

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def save_checkpoint(G, D, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"G": G.state_dict(), "D": D.state_dict()}, path)

def load_checkpoint(G, D, path: str, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    G.load_state_dict(ckpt["G"])
    D.load_state_dict(ckpt["D"])

def init_weights(m: nn.Module):
    """DCGAN-style initialization for convs / batchnorm."""
    cname = m.__class__.__name__
    if "ConvTranspose" in cname or "Conv2d" in cname:
        if hasattr(m, "weight") and m.weight is not None:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        if hasattr(m, "bias") and m.bias is not None:
            nn.init.zeros_(m.bias.data)
    elif "BatchNorm2d" in cname:
        if hasattr(m, "weight") and m.weight is not None:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
        if hasattr(m, "bias") and m.bias is not None:
            nn.init.zeros_(m.bias.data)

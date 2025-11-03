import torch
import torch.nn as nn

# ---- Generator (Assignment3 spec) ----
class Generator28(nn.Module):
    def __init__(self, z_dim: int = 100):
        super().__init__()
        self.z_dim = z_dim
        self.fc = nn.Linear(z_dim, 7 * 7 * 128)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z)                       # (B, 7*7*128)
        x = x.view(x.size(0), 128, 7, 7)     # (B, 128, 7, 7)
        x = self.net(x)                      # (B, 1, 28, 28)
        # Fail fast if anything goes off-spec
        assert x.shape[1:] == (1, 28, 28), f"Generator produced {tuple(x.shape[1:])}"
        return x

# ---- Discriminator (Assignment3 spec) ----
class Discriminator28(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.classifier = nn.Linear(128 * 7 * 7, 1)  # output a single logit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.feature(x)
        h = h.view(h.size(0), -1)
        out = self.classifier(h)  # logits (use BCEWithLogitsLoss)
        assert out.shape == (x.size(0), 1), f"Discriminator produced {tuple(out.shape)}"
        return out

def get_model(model_name: str, **kwargs):
    if model_name.upper() == "GAN":
        z_dim = kwargs.get("z_dim", 100)
        G = Generator28(z_dim=z_dim)
        D = Discriminator28()
        return {"generator": G, "discriminator": D}
    raise ValueError(f"Unknown model_name: {model_name}")

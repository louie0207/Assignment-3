import torch
from helper_lib import get_data_loader, get_model, train_gan, set_seed, init_weights

def main():
    set_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader = get_data_loader("./data", batch_size=128, train=True)

    models = get_model("GAN", z_dim=100)
    # Optional but recommended for stability
    models["generator"].apply(init_weights)
    models["discriminator"].apply(init_weights)

    train_gan(
        models, train_loader,
        device=device, epochs=10, z_dim=100,
        out_dir="./outputs", checkpoints_dir="./checkpoints"
    )

if __name__ == "__main__":
    main()

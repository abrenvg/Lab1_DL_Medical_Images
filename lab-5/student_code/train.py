import torch
from monai.utils import set_determinism
from cm2003.model import get_unet_model
from cm2003.train import train


def run_experiment(name, loss_fn, train_loader, val_loader, device):
    set_determinism(seed=42)
    model = get_unet_model(in_channels=4, out_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    return train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        epochs=3,
        save_dir=f"checkpoints/{name}",
    )
import matplotlib.pyplot as plt
from monai.transforms import Compose, RandFlipd, RandScaleIntensityd
from monai.data.utils import worker_init_fn
from cm2003.brats_dataset import get_brats_dataloader


def make_augmented_loader(data_dir, batch_size, num_workers):
    augmentation = Compose([
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.5),
    ])

    loader = get_brats_dataloader(
        data_dir, "training", batch_size, num_workers,
        shuffle=True, transform=augmentation,
    )
    loader.worker_init_fn = worker_init_fn
    return loader


def plot_augmented_batch(loader):
    batch = next(iter(loader))
    i = batch["label"].sum(dim=(1, 2, 3)).argmax().item()

    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    axes[0].imshow(batch["image"][i, 0], cmap="gray")
    axes[0].set_title("Augmented FLAIR")
    axes[1].imshow(batch["label"][i, 0], cmap="gray")
    axes[1].set_title("Augmented tumour mask")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()

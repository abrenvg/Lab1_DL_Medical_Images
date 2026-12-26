from pathlib import Path
import numpy as np
import pandas as pd
import torch
from monai.metrics import compute_hausdorff_distance
from tqdm.auto import tqdm


@torch.no_grad()
def evaluate_patients(model, loader, device):
    model.to(device).eval()
    data_dir = Path(loader.dataset.data_dir)
    rows = []

    for volume in tqdm(loader.dataset.volumes, desc="Patients"):
        name = volume["name"]
        images = np.load(data_dir / f"{name}_image.npy", mmap_mode="r")
        target = torch.from_numpy(np.load(data_dir / f"{name}_label.npy") > 0)
        prediction = torch.empty_like(target)

        for start in range(0, len(images), loader.batch_size):
            stop = start + loader.batch_size
            inputs = torch.tensor(
                images[start:stop], dtype=torch.float32, device=device
            )
            prediction[start:stop] = (model(inputs).sigmoid() > 0.5)[:, 0].cpu()

        tp = (prediction & target).sum().item()
        p = prediction.sum().item()
        t = target.sum().item()

        if p and t:
            # Spacing for the supplied volumes: (slice, row, column), in mm.
            hd95 = compute_hausdorff_distance(
                prediction[None, None],
                target[None, None],
                include_background=True,
                percentile=95,
                spacing=(1, 2, 2),
            ).item()
        else:
            hd95 = float("inf") if p or t else 0.0

        rows.append({
            "patient": name,
            "dice": 2 * tp / (p + t) if p + t else 1.0,
            "precision": tp / p if p else 0.0,
            "recall": tp / t if t else 0.0,
            "hd95_mm": hd95,
        })

    return pd.DataFrame(rows)

def save_results(tables):
    out = Path("results")
    out.mkdir(exist_ok=True)

    for name, table in tables.items():
        table.to_csv(out / f"{name}_patients.csv", index=False)
        log = Path("checkpoints") / name / "log.csv"
        (out / f"{name}_training.csv").write_text(log.read_text())

    summary = pd.DataFrame({
        name: table.mean(numeric_only=True)
        for name, table in tables.items()
    }).T
    summary.index.name = "experiment"
    summary.to_csv(out / "summary.csv")
    return summary
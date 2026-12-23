import time
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.data.datasets import PatchDataset, get_default_transform
from src.eval.metrics import compute_patient_metrics, log_benchmark_row


class TinySmokeCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.net(x)


def run_smoke_test():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Fold 0 smoke test on: {device}")

    df = pd.read_csv("data/breakhis_folds.csv")
    train_df = df[df["fold"] != 0]
    val_df = df[df["fold"] == 0]

    train_loader = DataLoader(
        PatchDataset(train_df, img_size=64, transform=get_default_transform(64, is_train=True)),
        batch_size=64,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        PatchDataset(val_df, img_size=64, transform=get_default_transform(64, is_train=False)),
        batch_size=64,
        shuffle=False,
        num_workers=0,
    )

    model = TinySmokeCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    model.train()
    for x, y, _, _ in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()
    train_sec = time.perf_counter() - t0

    model.eval()
    rows = []
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        for x, y, pids, _ in val_loader:
            probs = torch.softmax(model(x.to(device)), dim=1)[:, 1].cpu().numpy()
            for pid, yt, yp in zip(pids, y.numpy(), probs):
                rows.append({"patient_id": pid, "y_true": int(yt), "y_prob": float(yp)})
    infer_ms_per_patient = (
        (time.perf_counter() - t_inf0) * 1000.0 / val_df["patient_id"].nunique()
    )

    metrics = compute_patient_metrics(pd.DataFrame(rows))
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    )

    row = {
        "day": 1,
        "model": "TinySmokeCNN_DryRun",
        "fold": 0,
        **metrics,
        "params_m": round(params_m, 4),
        "train_sec_per_epoch": round(train_sec, 2),
        "infer_ms_per_patient": round(infer_ms_per_patient, 2),
        "peak_vram_gb": round(peak_vram_gb, 4),
    }
    print("Smoke Test Results:", row)
    log_benchmark_row(row)


if __name__ == "__main__":
    run_smoke_test()
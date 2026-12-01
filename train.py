"""Train the CNN (or an ensemble of them) to predict the t2m anomaly 24h ahead.

    python train.py --config configs/small.yaml
    python train.py --config configs/full.yaml --out /content/drive/MyDrive/era5/checkpoints

Re-running the same command resumes from the last saved epoch.
"""
import argparse
import os
import random

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.data import prepare
from src.dataset import ERA5Dataset
from src.model import SimpleCNN


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_datasets(cfg, norm):
    t = cfg["train"]
    return {s: ERA5Dataset(norm.sel(time=slice(*cfg["data"][s])), t["history"], t["lead_steps"])
            for s in ("train", "val", "test")}


def build_model(cfg):
    t = cfg["train"]
    return SimpleCNN(in_ch=3 * t["history"], hidden=t["hidden"], n_layers=t["n_layers"])


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0
    with torch.set_grad_enabled(training):
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            loss = loss_fn(model(X), y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(X)
            n += len(X)
    return total / n


def train_member(cfg, datasets, seed, out_dir, device):
    t = cfg["train"]
    os.makedirs(out_dir, exist_ok=True)
    last_path = os.path.join(out_dir, "last.pt")

    set_seed(seed)
    model = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"])
    loss_fn = nn.MSELoss()
    state = {"epoch": 0, "best_val": float("inf"), "bad_epochs": 0, "log": []}

    if os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        state = ckpt["state"]
        print(f"  resuming seed {seed} after epoch {state['epoch']}")

    train_loader = DataLoader(datasets["train"], batch_size=t["batch_size"], shuffle=True)
    val_loader = DataLoader(datasets["val"], batch_size=t["batch_size"])

    while state["epoch"] < t["epochs"] and state["bad_epochs"] < t["patience"]:
        train_loss = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss = run_epoch(model, val_loader, loss_fn, device)
        state["epoch"] += 1
        state["log"].append((state["epoch"], train_loss, val_loss))

        if val_loss < state["best_val"]:
            state["best_val"], state["bad_epochs"] = val_loss, 0
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
        else:
            state["bad_epochs"] += 1

        # saved every epoch so a Colab disconnect only loses the current epoch
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "state": state}, last_path)
        print(f"  seed {seed} epoch {state['epoch']:3d}  train {train_loss:.4f}  "
              f"val {val_loss:.4f}  best {state['best_val']:.4f}")

    if state["bad_epochs"] >= t["patience"]:
        print(f"  seed {seed}: early stop, best val {state['best_val']:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/small.yaml")
    parser.add_argument("--out", default=None, help="checkpoint folder (default checkpoints/<config>)")
    parser.add_argument("--members", type=int, default=None, help="override ensemble size")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    name = os.path.splitext(os.path.basename(args.config))[0]
    out = args.out or os.path.join("checkpoints", name)
    members = args.members or cfg["train"]["members"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    *_, norm = prepare(cfg)
    datasets = build_datasets(cfg, norm)
    print({s: len(d) for s, d in datasets.items()})

    for m in range(members):
        seed = cfg["train"]["seed"] + m
        print(f"member {m} (seed {seed})")
        train_member(cfg, datasets, seed, os.path.join(out, f"seed{seed}"), device)


if __name__ == "__main__":
    main()

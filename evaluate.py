"""Score the trained ensemble and the baselines on the test set, save tables and plots.

    python evaluate.py --config configs/small.yaml
    python evaluate.py --config configs/full.yaml --ckpt /content/drive/MyDrive/era5/checkpoints
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr
import yaml
from torch.utils.data import DataLoader

from src.baselines import persistence
from src.data import prepare
from src.metrics import acc, crps_ensemble, lat_weights, rank_histogram, rmse, spread_skill
from train import build_datasets, build_model

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT2 = "#666666"


def predict(model, dataset, device):
    model.eval()
    out = []
    with torch.no_grad():
        for X, _ in DataLoader(dataset, batch_size=256):
            out.append(model(X.to(device)).cpu().numpy()[:, 0])
    return np.concatenate(out)


def clim_at(clim, times):
    t = xr.DataArray(times, dims="time", coords={"time": times})
    return clim.sel(month=t.dt.month, hour=t.dt.hour).drop_vars(["month", "hour"])


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    ax.tick_params(colors=TEXT2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/small.yaml")
    parser.add_argument("--ckpt", default=None, help="checkpoint folder (default checkpoints/<config>)")
    parser.add_argument("--results", default=None, help="output folder (default results/<config>)")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    name = os.path.splitext(os.path.basename(args.config))[0]
    ckpt_dir = args.ckpt or os.path.join("checkpoints", name)
    res_dir = args.results or os.path.join("results", name)
    os.makedirs(res_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds, clim, anom, mean, std, norm = prepare(cfg)
    test = build_datasets(cfg, norm)["test"]
    times = test.target_times
    lead = cfg["train"]["lead_steps"]
    hours = 6 * lead

    # ensemble predictions, converted back to kelvin
    paths = sorted(glob.glob(os.path.join(ckpt_dir, "seed*", "best.pt")))
    assert paths, f"no checkpoints found in {ckpt_dir}"
    members = []
    for p in paths:
        model = build_model(cfg).to(device)
        model.load_state_dict(torch.load(p, map_location=device))
        members.append(predict(model, test, device))
    coords = {"time": times, "latitude": ds.latitude, "longitude": ds.longitude}
    ens_anom = xr.DataArray(np.stack(members), dims=["member", "time", "latitude", "longitude"],
                            coords=coords)
    ens_anom = ens_anom * float(std.t2m) + float(mean.t2m)
    c = clim_at(clim.t2m, times)
    ens = ens_anom + c

    truth = ds.t2m.sel(time=times)
    obs_anom = truth - c
    x_test = ds.t2m.sel(time=slice(*cfg["data"]["test"]))
    pers = persistence(x_test, lead).sel(time=times)
    ens_mean = ens.mean("member")

    # deterministic forecasts get a 1-member "ensemble", so their CRPS equals the MAE
    forecasts = {"Persistence": pers, "Climatology": c, "CNN (single model, seed 0)": ens.isel(member=0)}
    rows = []
    for label, f in forecasts.items():
        a = float(acc(f - c, obs_anom)) if label != "Climatology" else float("nan")
        rows.append({"forecast": label, "rmse": float(rmse(f, truth)), "acc": a,
                     "crps": float(crps_ensemble(f.expand_dims(member=1), truth))})
    # RMSE/ACC of the ensemble mean, CRPS of the full ensemble
    rows.append({"forecast": f"CNN ensemble ({len(paths)} members)", "rmse": float(rmse(ens_mean, truth)),
                 "acc": float(acc(ens_mean - c, obs_anom)), "crps": float(crps_ensemble(ens, truth))})
    ssr = float(spread_skill(ens, truth)) if len(paths) > 1 else float("nan")

    # table
    lines = [f"Test period {cfg['data']['test'][0]} to {cfg['data']['test'][1]}, "
             f"t2m at +{hours}h, {len(times)} forecasts, latitude-weighted.", "",
             "| Forecast | RMSE (K) | ACC | CRPS (K) |", "|---|---|---|---|"]
    for r in rows:
        acc_s = "n/a" if np.isnan(r["acc"]) else f"{r['acc']:.3f}"
        lines.append(f"| {r['forecast']} | {r['rmse']:.3f} | {acc_s} | {r['crps']:.3f} |")
    lines += ["", "Ensemble RMSE/ACC use the ensemble mean; CRPS uses all members.",
              f"Spread-skill ratio: {ssr:.3f} (1 = well calibrated, <1 = over-confident)"]
    open(os.path.join(res_dir, "metrics.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump({"rows": rows, "spread_skill": ssr}, open(os.path.join(res_dir, "metrics.json"), "w"),
              indent=2)
    print("\n".join(lines))

    # baselines vs lead time, with the CNN at its one lead
    leads = np.arange(1, 13)
    p_rmse, p_acc, c_rmse = [], [], []
    for L in leads:
        tgt = x_test.time.values[L:]
        cl = clim_at(clim.t2m, tgt)
        p = persistence(x_test, L)
        p_rmse.append(float(rmse(p, x_test.sel(time=tgt))))
        p_acc.append(float(acc(p - cl, x_test.sel(time=tgt) - cl)))
        c_rmse.append(float(rmse(cl, x_test.sel(time=tgt))))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.plot(leads * 6, p_rmse, color=BLUE, lw=2, marker="o", ms=4, label="Persistence")
    ax.plot(leads * 6, c_rmse, color=ORANGE, lw=2, label="Climatology")
    ax.plot([hours], [rows[3]["rmse"]], "D", color=AQUA, ms=9, label="CNN ensemble mean")
    ax.set(xlabel="Lead time (h)", ylabel="RMSE (K)", title="t2m RMSE vs lead time")
    ax = axes[1]
    ax.plot(leads * 6, p_acc, color=BLUE, lw=2, marker="o", ms=4, label="Persistence")
    ax.plot([hours], [rows[3]["acc"]], "D", color=AQUA, ms=9, label="CNN ensemble mean")
    ax.set(xlabel="Lead time (h)", ylabel="Anomaly correlation", title="t2m ACC vs lead time")
    for ax in axes:
        style(ax)
        ax.set_xticks(leads[1::2] * 6)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(res_dir, "lead_time.png"), dpi=150)

    # rank histogram
    if len(paths) > 1:
        counts = rank_histogram(ens, truth)
        freq = counts / counts.sum()
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(np.arange(len(freq)), freq, color=BLUE, width=0.8)
        ax.axhline(1 / len(freq), color=TEXT2, ls="--", lw=1, label="perfectly calibrated")
        ax.set_xticks(np.arange(len(freq)))
        ax.set(xlabel="Rank of observation among members", ylabel="Frequency",
               title="Rank histogram (test)")
        style(ax)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(res_dir, "rank_histogram.png"), dpi=150)

    # where the ensemble mean struggles
    err_map = np.sqrt(((ens_mean - truth) ** 2).mean("time"))
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.pcolormesh(ds.longitude, ds.latitude, err_map, cmap="Blues", shading="nearest")
    fig.colorbar(im, ax=ax, label="RMSE (K)")
    ax.set(xlabel="Longitude (°E)", ylabel="Latitude (°N)",
           title=f"CNN ensemble-mean RMSE per grid cell, +{hours}h")
    ax.set_aspect(1 / np.cos(np.deg2rad(53)))
    fig.tight_layout()
    fig.savefig(os.path.join(res_dir, "rmse_map.png"), dpi=150)
    print(f"saved to {res_dir}/")


if __name__ == "__main__":
    main()

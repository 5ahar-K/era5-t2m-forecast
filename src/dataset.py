
import torch
from torch.utils.data import Dataset

VARS = ["t2m", "z500", "t850"]


class ERA5Dataset(Dataset):
    def __init__(self, norm, history=3, lead_steps=4):
        # norm: normalised anomaly Dataset for ONE split
        # stack variables -> numpy array with shape (time, var, lat, lon)
        self.x = (norm[VARS].to_array()
                  .transpose("time", "variable", "latitude", "longitude")
                  .values)
        self.history = history
        self.lead = lead_steps
        # valid time of each sample's target, used to line up with the baselines
        self.target_times = norm.time.values[history - 1 + lead_steps:]

    def __len__(self):
        # lose (history - 1) steps at the start (no past) and `lead` at the end (no target)
        return len(self.x) - (self.history - 1) - self.lead

    def __getitem__(self, i):
        t = i + self.history - 1                      # sample 0 -> t = 2 (first step with 2 steps before it)
        X = self.x[t - self.history + 1 : t + 1]      # (3 times, 3 vars, lat, lon)
        X = X.reshape(-1, *X.shape[2:])               # -> (9, lat, lon)
        y = self.x[t + self.lead, 0:1]                # t2m (var 0) at t+24h -> (1, lat, lon)
        return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


if __name__ == "__main__":
    import yaml
    import xarray as xr
    from src.data import compute_climatology, compute_anomalies, compute_stats, normalise

    cfg = yaml.safe_load(open("configs/small.yaml"))
    d = cfg["data"]
    ds = xr.open_dataset(d["cache"])
    clim = compute_climatology(ds, d["train"])
    anom = compute_anomalies(ds, clim)
    mean, std = compute_stats(anom, d["train"])
    norm = normalise(anom, mean, std)

    test = ERA5Dataset(norm.sel(time=slice(*d["test"])))
    X, y = test[0]
    print("samples:", len(test))
    print("X:", X.shape, " y:", y.shape)
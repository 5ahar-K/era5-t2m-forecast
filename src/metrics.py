
import numpy as np
import xarray as xr

def lat_weights(lat):
    w= np.cos(np.deg2rad(lat))
    return w/w.mean()

def rmse(pred, target):
    # pred, target: xarray DataArrays with dims (time, latitude, longitude)
    w = lat_weights(target.latitude)
    return np.sqrt(((pred - target)**2 * w).mean())


def _wmean(x, dims):
    w = lat_weights(x.latitude)
    return (x * w).mean(dims)


def acc(pred_anom, obs_anom):
    # anomaly correlation per time step (over the map), then averaged over time
    dims = ["latitude", "longitude"]
    num = _wmean(pred_anom * obs_anom, dims)
    den = np.sqrt(_wmean(pred_anom**2, dims) * _wmean(obs_anom**2, dims))
    return (num / den).mean("time")


def crps_ensemble(ens, obs):
    # CRPS = E|X - y| - 0.5 E|X - X'|, with X, X' ensemble members
    skill = abs(ens - obs).mean("member")
    spread = abs(ens - ens.rename(member="m2")).mean(["member", "m2"])
    return _wmean(skill - 0.5 * spread, ["time", "latitude", "longitude"])


def spread_skill(ens, obs):
    # ~1 for a well-calibrated ensemble, <1 means over-confident
    m = ens.sizes["member"]
    spread = np.sqrt(_wmean(ens.var("member", ddof=1), ["time", "latitude", "longitude"]))
    skill = rmse(ens.mean("member"), obs)
    return np.sqrt((m + 1) / m) * spread / skill


def rank_histogram(ens, obs):
    # where the observation falls among the sorted members (0..M)
    ranks = (ens < obs).sum("member").values.ravel()
    return np.bincount(ranks, minlength=ens.sizes["member"] + 1)

if __name__ == "__main__":
    import yaml
    cfg = yaml.safe_load(open("configs/small.yaml"))
    ds = xr.open_dataset(cfg["data"]["cache"])

    print("weights:", lat_weights(ds.latitude).values.round(2))
    print("rmse same:", rmse(ds.t2m, ds.t2m))          # expect 0
    print("rmse +2K:", rmse(ds.t2m + 2, ds.t2m))       # expect 2
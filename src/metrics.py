
import numpy as np
import xarray as xr

def lat_weights(lat):
    w= np.cos(np.deg2rad(lat))
    return w/w.mean()

def rmse(pred, target):
    # pred, target: xarray DataArrays with dims (time, latitude, longitude)
    w = lat_weights(target.latitude)
    return np.sqrt(((pred - target)**2 * w).mean())

if __name__ == "__main__":
    import yaml
    cfg = yaml.safe_load(open("configs/small.yaml"))
    ds = xr.open_dataset(cfg["data"]["cache"])

    print("weights:", lat_weights(ds.latitude).values.round(2))
    print("rmse same:", rmse(ds.t2m, ds.t2m))          # expect 0
    print("rmse +2K:", rmse(ds.t2m + 2, ds.t2m))       # expect 2
import xarray as xr
from src.data import compute_climatology
from src.metrics import rmse


def persistence(x, lead_steps=4):
    pred = x.shift(time=lead_steps)
    return pred.isel(time=slice(lead_steps, None))   # first 4 have no input (NaN)


def climatology_forecast(x, clim, lead_steps=4):
    # for every time step, look up the normal for its month and hour
    pred = clim.sel(month=x["time.month"], hour=x["time.hour"])
    return pred.isel(time=slice(lead_steps, None)) 


if __name__ == "__main__":
    import yaml
    cfg = yaml.safe_load(open("configs/small.yaml"))
    ds = xr.open_dataset(cfg["data"]["cache"])

    clim = compute_climatology(ds, cfg["data"]["train"])     
    x = ds.t2m.sel(time=slice(*cfg["data"]["test"]))         # select split FIRST
    truth = x.isel(time=slice(4, None))                    # targets T+4

    print("persistence RMSE:", float(rmse(persistence(x), truth)))
    print("climatology RMSE:", float(rmse(climatology_forecast(x, clim.t2m), truth)))

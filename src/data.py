import xarray as xr

def load_subset(cfg):
    d = cfg["data"]
    ds = xr.open_zarr(d["url"], storage_options={"token": "anon"})

    # Longitudes converted from 0,360 to -180,180, sort so Europe is one continuous block
    ds = ds.assign_coords(longitude=((ds.longitude + 180) % 360) - 180).sortby("longitude")

    #  Europe selected lat: [35, 71] lon: [-15, 40]
    ds = ds.sel(
        latitude=slice(d["lat"][0], d["lat"][1]),
        longitude=slice(d["lon"][0], d["lon"][1]),
    )

    
    parts = [ds.sel(time=slice(*d[s])) for s in ("train", "val", "test")]
    ds = xr.concat(parts, dim="time",data_vars="all")
    out = xr.Dataset({
        "t2m": ds["2m_temperature"],
        "z500": ds["geopotential"].sel(level=500, drop=True),
        "t850": ds["temperature"].sel(level=850, drop=True),
    })
    return out.transpose("time", "latitude", "longitude")

def compute_climatology(ds, train_period):
    train= ds.sel(time=slice(*train_period))
    clim= train.groupby(["time.month", "time.hour"]).mean("time")
    return clim

def compute_anomalies(ds, clim):
    clim_per_time= clim.sel(month=ds["time.month"], hour=ds["time.hour"])
    return (ds - clim_per_time).transpose("time", "latitude", "longitude")

def compute_stats(anom, train_period):
    train= anom.sel(time=slice(*train_period))
    mean= train.mean()
    std= train.std()
    return mean,std

def normalise(anom, mean, std):
    return (anom - mean) / std


def prepare(cfg):
    """Full pipeline from the cached file. Every statistic comes from the train period."""
    d = cfg["data"]
    ds = xr.open_dataset(d["cache"]).load()
    clim = compute_climatology(ds, d["train"])
    anom = compute_anomalies(ds, clim)
    mean, std = compute_stats(anom, d["train"])
    return ds, clim, anom, mean, std, normalise(anom, mean, std)

if __name__ == "__main__":
    import yaml

    cfg = yaml.safe_load(open("configs/small.yaml"))
    #print(load_subset(cfg))
    ds = xr.open_dataset(cfg["data"]["cache"])
    clim= compute_climatology(ds, cfg["data"]["train"])
    anom = compute_anomalies(ds, clim)
    mean, std = compute_stats(anom, cfg["data"]["train"])
    normalised = normalise(anom, mean, std)
    #print (anom)
    print(float(normalised.t2m.sel(time=slice(*cfg["data"]["train"])).std()))
    print(float(normalised.t2m.sel(time=slice(*cfg["data"]["train"])).mean()))


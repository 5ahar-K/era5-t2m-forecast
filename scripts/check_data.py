import xarray as xr
URL="gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
ds = xr.open_zarr(URL, storage_options={"token": "anon"})

#print("geopotential" in ds.data_vars, "temperature" in ds.data_vars)
print(ds.time[0].values, ds.time[-1].values)
print(ds.level.values)
print(ds.latitude[0].values, ds.latitude[-1].values)
print(ds.longitude[0].values, ds.longitude[-1].values)
t2m = ds["2m_temperature"].isel(time=0).load()
print(float(t2m.min()), float(t2m.max()), float(t2m.mean()))
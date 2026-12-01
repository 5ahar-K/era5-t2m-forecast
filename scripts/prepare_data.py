"""Download the European subset once and cache it as NetCDF.

    python -m scripts.prepare_data configs/small.yaml
"""
import os
import sys

import dask
import yaml
from dask.diagnostics import ProgressBar

from src.data import load_subset

cfg = yaml.safe_load(open(sys.argv[1]))
path = cfg["data"]["cache"]
if os.path.exists(path):
    sys.exit(f"{path} already exists, nothing to do")

ds = load_subset(cfg)
print(ds)
# the remote chunks are global and include all levels, so this is network-bound:
# many threads help a lot
with dask.config.set(scheduler="threads", num_workers=32), ProgressBar():
    ds = ds.load()
os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
ds.to_netcdf(path)
print(f"saved {path}")

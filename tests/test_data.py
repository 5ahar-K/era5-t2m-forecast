import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from src.data import compute_anomalies, compute_climatology, compute_stats, normalise
from src.dataset import ERA5Dataset

SPLITS = {"train": ["2001-01-01", "2001-01-10"],
          "val": ["2001-01-11", "2001-01-15"],
          "test": ["2001-01-16", "2001-01-20"]}


def toy_ds(seed=0):
    rng = np.random.default_rng(seed)
    time = pd.date_range("2001-01-01", "2001-01-20T18:00", freq="6h")
    shape = (len(time), 4, 5)
    coords = {"time": time, "latitude": np.linspace(40, 60, 4), "longitude": np.linspace(0, 20, 5)}
    return xr.Dataset({v: (("time", "latitude", "longitude"), rng.normal(size=shape))
                       for v in ["t2m", "z500", "t850"]}, coords=coords)


@pytest.mark.parametrize("path", ["configs/small.yaml", "configs/full.yaml"])
def test_splits_do_not_overlap(path):
    d = yaml.safe_load(open(path))["data"]
    (tr0, tr1), (va0, va1), (te0, te1) = (pd.to_datetime(d[s]) for s in ("train", "val", "test"))
    assert tr0 < tr1 < va0 < va1 < te0 < te1


def test_stats_use_training_data_only():
    ds = toy_ds()
    clim = compute_climatology(ds, SPLITS["train"])
    mean, std = compute_stats(compute_anomalies(ds, clim), SPLITS["train"])

    # wreck val/test; nothing computed from train may change
    future = ds.time > np.datetime64(SPLITS["train"][1] + "T23:59")
    ds2 = ds.where(~future, 1e6)
    clim2 = compute_climatology(ds2, SPLITS["train"])
    mean2, std2 = compute_stats(compute_anomalies(ds2, clim2), SPLITS["train"])

    xr.testing.assert_equal(clim, clim2)
    xr.testing.assert_allclose(mean, mean2)
    xr.testing.assert_allclose(std, std2)


def test_normalised_train_is_standardised():
    ds = toy_ds()
    anom = compute_anomalies(ds, compute_climatology(ds, SPLITS["train"]))
    mean, std = compute_stats(anom, SPLITS["train"])
    train = normalise(anom, mean, std).sel(time=slice(*SPLITS["train"]))
    for v in train.data_vars:
        assert abs(float(train[v].mean())) < 1e-6
        assert abs(float(train[v].std()) - 1) < 1e-6


def test_dataset_target_is_lead_steps_after_input():
    ds = toy_ds()
    data = ERA5Dataset(ds, history=3, lead_steps=4)
    assert len(data) == ds.sizes["time"] - 2 - 4
    X, y = data[0]
    assert X.shape == (9, 4, 5) and y.shape == (1, 4, 5)
    # last input step is t=2, target is t=6
    np.testing.assert_allclose(X[6].numpy(), ds.t2m[2].values, rtol=1e-6)
    np.testing.assert_allclose(y[0].numpy(), ds.t2m[6].values, rtol=1e-6)
    assert data.target_times[0] == ds.time.values[6]

import numpy as np
import xarray as xr

from src.metrics import acc, crps_ensemble, lat_weights, rank_histogram, rmse, spread_skill


def field(seed=0, members=None):
    rng = np.random.default_rng(seed)
    dims = ["time", "latitude", "longitude"]
    shape = [10, 6, 7]
    if members:
        dims, shape = ["member"] + dims, [members] + shape
    coords = {"latitude": np.linspace(35, 70, 6), "longitude": np.linspace(-15, 40, 7)}
    return xr.DataArray(rng.normal(size=shape), dims=dims, coords=coords)


def test_lat_weights_mean_one_and_decrease_northward():
    w = lat_weights(np.linspace(35, 70, 6))
    assert np.isclose(w.mean(), 1)
    assert np.all(np.diff(w) < 0)


def test_rmse_zero_and_constant_offset():
    x = field()
    assert float(rmse(x, x)) == 0
    assert np.isclose(float(rmse(x + 2, x)), 2)


def test_acc_perfect_and_opposite():
    x = field()
    assert np.isclose(float(acc(x, x)), 1)
    assert np.isclose(float(acc(-x, x)), -1)


def test_crps_single_member_equals_mae():
    x, y = field(0), field(1)
    w = xr.DataArray(lat_weights(x.latitude), dims="latitude")
    mae = float((abs(x - y) * w).mean())
    assert np.isclose(float(crps_ensemble(x.expand_dims(member=1), y)), mae)


def test_crps_perfect_ensemble_is_zero():
    y = field()
    ens = xr.concat([y] * 3, dim="member")
    assert np.isclose(float(crps_ensemble(ens, y)), 0)


def test_calibrated_ensemble_scores():
    # obs drawn from the same distribution as the members -> calibrated
    ens = field(0, members=10)
    obs = field(1)
    assert 0.85 < float(spread_skill(ens, obs)) < 1.15
    counts = rank_histogram(ens, obs)
    assert counts.sum() == obs.size and len(counts) == 11

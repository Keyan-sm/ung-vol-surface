"""Offline smoke test: the SVI pipeline fits a slice to finite, arbitrage-free params.

Runs entirely on the built-in deterministic sample data (no network). Place this file at
the repo root as ``tests/test_svi_smoke.py``; it adds ``src/`` to the path so it works
from a clean checkout with ``pip install -r requirements.txt && pytest``.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import ung_vol_surface as u  # noqa: E402


def _one_slice():
    df, spot, expirations = u.generate_sample_option_data(spot=14.50, num_expiries=4)
    group = df[df["expiration"] == expirations[1]]
    k = group["log_moneyness"].values
    iv = group["IV"].values
    T = group["T"].iloc[0]
    return k, iv, T


def test_calibrate_slice_is_finite_and_arbitrage_free():
    k, iv, T = _one_slice()
    params, quality = u.calibrate_svi_slice(k, iv, T)
    assert len(params) == 5
    assert np.all(np.isfinite(params))
    assert quality["arbitrage_free"] is True
    assert quality["rmse"] < 0.05            # fits the smooth sample smile tightly
    assert u.check_svi_arbitrage(*params) is True


def test_svi_implied_vol_is_positive_across_strikes():
    k, iv, T = _one_slice()
    params, _ = u.calibrate_svi_slice(k, iv, T)
    grid = np.linspace(-0.5, 0.5, 41)
    model_iv = u.svi_implied_vol(grid, T, *params)
    assert np.all(np.isfinite(model_iv))
    assert np.all(model_iv > 0)


def test_sample_chain_has_expected_shape():
    df, spot, expirations = u.generate_sample_option_data(spot=14.50, num_expiries=4)
    assert spot == 14.50
    assert len(expirations) == 4
    assert {"strike", "optionType", "log_moneyness", "IV", "T"}.issubset(df.columns)

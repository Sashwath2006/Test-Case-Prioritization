"""Unit tests for E7 fail-fast cost, energy, CO2 conversions, and overhead accounting."""

from __future__ import annotations

import pytest

from tcp.core.eval.budget import (
    CostRate,
    compute_fail_fast_savings,
    compute_overhead,
    convert_seconds,
    seconds_to_kg_co2,
    seconds_to_kwh,
    seconds_to_minutes,
    seconds_to_usd,
    summarize_net_savings,
)


def test_unit_conversions_seconds_to_usd_and_co2():
    rate = CostRate(usd_per_min=0.02, watts=60.0, gco2_per_kwh=500.0)
    # 3600 s = 60 min -> $1.20; 60 W for 1 hour = 0.06 kWh -> 0.06 * 0.5 kg = 0.03 kg CO2e
    assert seconds_to_minutes(3600.0) == pytest.approx(60.0)
    assert seconds_to_usd(3600.0, rate) == pytest.approx(1.20)
    assert seconds_to_kwh(3600.0, rate) == pytest.approx(0.06)
    assert seconds_to_kg_co2(3600.0, rate) == pytest.approx(0.03)


def test_net_savings_subtracts_inference_and_retrain_overhead():
    scenarios = {"mid": CostRate(usd_per_min=0.016, watts=45.0, gco2_per_kwh=380.0)}
    # 2 failing jobs out of 100 total jobs:
    # orig TTFFs [50, 70], ranker TTFFs [20, 40] -> gross saved = 60 s
    # RF TTFFs [30, 50] -> saved vs RF = 20 s
    # suites [100, 100] -> headroom = 140 s
    # overhead across 100 jobs: 10 ms/job (= 1.0 s) + 0.5 s/fit / 50 * 100 (= 1.0 s) = 2.0 s
    res = summarize_net_savings(
        [20.0, 40.0],
        [50.0, 70.0],
        [30.0, 50.0],
        [100.0, 100.0],
        n_all_jobs=100,
        mean_inference_ms=10.0,
        retrain_s_per_fit=0.5,
        retrain_every=50,
        scenarios=scenarios,
    )
    assert res["saved_vs_original_s"] == pytest.approx(60.0)
    assert res["saved_vs_rf_s"] == pytest.approx(20.0)
    assert res["headroom_saved_s"] == pytest.approx(140.0)
    assert res["overhead_s_total"] == pytest.approx(2.0)
    assert res["net_vs_original_s"] == pytest.approx(58.0)
    assert res["net_orig_minutes"] == pytest.approx(58.0 / 60.0)
    assert res["net_orig_usd_mid"] == pytest.approx((58.0 / 60.0) * 0.016)
    # overhead per job = 0.02 s, mean saved per failing job = 30 s -> breakeven = 0.02 / 30
    assert res["breakeven_fail_rate"] == pytest.approx(0.02 / 30.0)


def test_negative_net_savings_when_overhead_exceeds_fail_fast_gain():
    scenarios = {"mid": CostRate(usd_per_min=0.016, watts=45.0, gco2_per_kwh=380.0)}
    # 1 failing job out of 1000 total jobs saving only 5 s, while overhead is 100 s total
    res = summarize_net_savings(
        [25.0],
        [30.0],
        [25.0],
        [100.0],
        n_all_jobs=1000,
        mean_inference_ms=50.0,
        retrain_s_per_fit=2.5,
        retrain_every=50,
        scenarios=scenarios,
    )
    assert res["overhead_s_total"] == pytest.approx(100.0)
    assert res["net_vs_original_s"] == pytest.approx(-95.0)
    assert res["net_orig_minutes"] < 0.0
    assert res["net_orig_usd_mid"] < 0.0
    assert res["net_orig_kg_co2_mid"] < 0.0


def test_validation_guards():
    with pytest.raises(ValueError):
        CostRate(-0.01, 45.0, 380.0)
    with pytest.raises(ValueError):
        compute_overhead(0, 1.0)
    with pytest.raises(ValueError):
        compute_fail_fast_savings([], [], [], [])
    conv = convert_seconds(-60.0, {"low": CostRate(0.01, 30.0, 200.0)})
    assert conv["minutes"] == pytest.approx(-1.0)
    assert conv["usd_low"] == pytest.approx(-0.01)

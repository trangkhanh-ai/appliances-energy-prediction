"""Kiểm tra nhãn, thời điểm có dữ liệu, số liệu đã lưu và giao diện mới."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from hourly.forecast import (
    GROUPS, HOUR, OUTPUT, aggregate, make_features, make_samples, model_predict, partition, read_data,
)
from hourly.run import BASELINES, daily_bootstrap, errors, evaluation_breakdown, span


def check_clock():
    raw = read_data()
    hourly = aggregate(raw)
    samples = make_samples(hourly)
    folds, train, test = partition(samples)
    t = pd.Timestamp("2016-01-11 18:00:00")
    assert hourly.at[t, "energy_wh"] == 330
    assert hourly.at[t + HOUR, "energy_wh"] == 1430
    assert (len(raw), len(raw.columns) + 1) == (19735, 29)
    assert not raw.isna().any().any()
    assert (raw.index[0], raw.index[-1]) == (
        pd.Timestamp("2016-01-11 17:00"), pd.Timestamp("2016-05-27 18:00")
    )
    assert raw["Appliances"].median() == 60
    assert raw["RH_6"].eq(1).sum() == 1452
    assert hourly["energy_wh"].notna().sum() == 3289
    assert (hourly["energy_wh"].median(), hourly["energy_wh"].max()) == (380, 4000)
    assert (len(samples), len(train), len(test)) == (3265, 2612, 653)
    assert [(len(a), len(b)) for a, b in folds] == [(1632, 490), (2122, 490)]
    assert pd.isna(aggregate(raw.drop(t)).at[t, "energy_wh"])
    assert all(a["target_ends_at"].max() <= b.index.min() for a, b in [*folds, (train, test)])
    t = test.index[0]
    assert make_samples(hourly).at[t, "actual_wh"] == hourly.at[t + HOUR, "energy_wh"]
    changed = raw.copy()
    changed.loc[changed.index > t, :] += 100000
    pd.testing.assert_series_equal(
        make_features(aggregate(changed.loc[:t])).loc[t], make_features(hourly).loc[t]
    )
    pd.testing.assert_series_equal(make_features(aggregate(changed)).loc[t], make_features(hourly).loc[t])
    return test


def check_saved(test):
    bundle = joblib.load(OUTPUT / "model.joblib")
    report = json.loads((OUTPUT / "results.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(OUTPUT / "test_predictions.csv", parse_dates=["issued_at", "target_ends_at"]).set_index("issued_at")
    np.testing.assert_array_equal(test.index, predictions.index)
    np.testing.assert_array_equal(test["target_ends_at"], predictions["target_ends_at"])
    np.testing.assert_allclose(test["actual_wh"], predictions["actual_wh"])
    np.testing.assert_allclose(
        model_predict(bundle["model"], test[bundle["features"]]), predictions["pred_wh"], rtol=0, atol=1e-7
    )
    assert span(predictions) == report["test"]
    assert bundle["features"] == report["features"] == GROUPS[report["winner"]["group"]]
    for name, feature in BASELINES.items():
        np.testing.assert_allclose(test[feature], predictions[name])

    actual = predictions["actual_wh"]
    for name in ("pred_wh", *BASELINES):
        for metric, value in errors(actual, predictions[name]).items():
            np.testing.assert_allclose(value, report["metrics"][name][metric], atol=1e-7, rtol=0)
    np.testing.assert_allclose(
        daily_bootstrap(predictions, report["best_baseline"]), report["mae_delta_ci95"], atol=1e-7, rtol=0
    )

    threshold = bundle["threshold"]
    _, train, _ = partition(make_samples(aggregate(read_data())))
    assert threshold == report["threshold"] == train["actual_wh"].quantile(0.95, interpolation="higher")
    flagged = predictions["pred_wh"].ge(threshold)
    high = actual.ge(threshold)
    pd.testing.assert_series_equal(flagged, predictions["flag"], check_names=False)
    pd.testing.assert_series_equal(high, predictions["actual_high"], check_names=False)
    counts = {
        "tp": (flagged & high).sum(),
        "fp": (flagged & ~high).sum(),
        "fn": (~flagged & high).sum(),
        "tn": (~flagged & ~high).sum(),
    }
    assert all(report["review"][key] == count for key, count in counts.items())
    assert report["high_hours"] == high.sum()
    check_report_numbers(predictions, report)
    return bundle, report


def check_report_numbers(predictions, report):
    """Đối chiếu số đã công bố trong báo cáo ngày 30/11/2026."""
    actual = predictions["actual_wh"]
    expected_metrics = {
        "pred_wh": (156.35, 307.62, -47.50),
        "last_hour": (197.37, 371.46, 1.23),
        "yesterday": (260.29, 475.11, 0.51),
    }
    for name, expected in expected_metrics.items():
        values = errors(actual, predictions[name])
        assert tuple(round(values[key], 2) for key in ("mae", "rmse", "bias")) == expected, name
    assert report["best_baseline"] == "last_hour"
    mae_ratio = report["metrics"]["pred_wh"]["mae"] / report["metrics"]["last_hour"]["mae"]
    assert round((1 - mae_ratio) * 100, 2) == 20.78
    assert [round(v, 2) for v in report["mae_delta_ci95"]] == [-52.68, -29.83]
    assert report["threshold"] == 1740
    assert tuple(report["review"][name] for name in ("tp", "fp", "fn", "tn")) == (0, 2, 21, 630)

    winner = report["winner"]
    assert (winner["group"], winner["features"], winner["leaves"]) == ("outdoor", 12, 7)
    assert len(report["development"]) == 15
    assert [round(n, 2) for n in winner["fold_mae"]] == [179.27, 186.58]
    assert round(winner["mean_mae"], 2) == 182.93

    tables = evaluation_breakdown(predictions)
    for key, table in tables.items():
        pd.testing.assert_frame_equal(pd.json_normalize(table), pd.json_normalize(report[key]),
                                      check_exact=False, rtol=0, atol=1e-7)
    assert [round(v, 2) for v in tables["absolute_error_quantiles"].values()] == [48.36, 455.98]
    for name, n, mae, baseline_mae, bias in (
        ("below_threshold", 632, 127.80, 176.46, -15.33),
        ("at_or_above_threshold", 21, 1015.56, 826.67, -1015.56),
    ):
        row = tables["by_load"][name]
        assert (row["n"], round(row["model_mae"], 2), round(row["last_hour_mae"], 2),
                round(row["model_bias"], 2)) == (n, mae, baseline_mae, bias), name
    assert [(row["n"], round(row["mae"], 2), round(row["bias"], 2)) for row in tables["weekly"]] == [
        (35, 216.21, -50.86), (168, 133.46, -24.64), (168, 146.51, -50.32),
        (168, 151.16, -41.62), (114, 193.83, -84.67),
    ]
    for issued_at, expected in {
        "2016-04-30 16:00": (798.05, 2190, False, True),
        "2016-05-13 13:00": (1813.89, 1470, True, False),
        "2016-05-26 18:00": (1903.97, 1370, True, False),
    }.items():
        row = predictions.loc[pd.Timestamp(issued_at)]
        assert (round(row["pred_wh"], 2), row["actual_wh"], row["flag"], row["actual_high"]) == expected
    worst = predictions["absolute_error_wh"].idxmax()
    assert worst == pd.Timestamp("2016-05-26 16:00")
    assert round(predictions.at[worst, "absolute_error_wh"], 2) == 2637.91


def check_demo(bundle, report):
    def measured(metric):
        return float(metric.value.removesuffix(" Wh").replace(" ", "").replace(",", "."))

    at = AppTest.from_file(str(Path(__file__).with_name("dashboard.py"))).run(timeout=20)
    assert not at.exception and len(at.metric) == 5
    assert measured(at.metric[0]) == round(report["example"]["pred_wh"], 1)
    assert measured(at.metric[2]) != round(report["example"]["pred_wh"], 1)
    at.button[1].click().run(timeout=20)
    assert not at.exception
    assert measured(at.metric[2]) == round(report["example"]["pred_wh"], 1)
    assert at.metric[3].label == "Tổng số đo thực tế"
    assert measured(at.metric[3]) == report["example"]["actual_wh"]
    assert measured(at.metric[4]) == round(abs(report["example"]["pred_wh"] - report["example"]["actual_wh"]), 1)
    if not report["example"]["flag"]:
        assert any("Số đo thực tế đạt ngưỡng" in msg.value for msg in at.warning)
    at.selectbox[0].set_value(bundle["test_start"].date()).run(timeout=20)
    at.selectbox[1].set_value(int(bundle["test_start"].hour)).run(timeout=20)
    assert not at.exception and len(at.metric) == 2


if __name__ == "__main__":
    saved = check_saved(check_clock())
    check_demo(*saved)
    print("OK: hourly data, saved forecasts, report metrics, threshold counts and Streamlit replay.")

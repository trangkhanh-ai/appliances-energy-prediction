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
from hourly.run import errors


def check_clock():
    raw = read_data()
    hourly = aggregate(raw)
    samples = make_samples(hourly)
    folds, train, test = partition(samples)
    t = pd.Timestamp("2016-01-11 18:00:00")
    assert hourly.at[t, "energy_wh"] == 330
    assert hourly.at[t + HOUR, "energy_wh"] == 1430
    assert hourly["energy_wh"].notna().sum() == 3289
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
    predictions = pd.read_csv(OUTPUT / "test_predictions.csv", parse_dates=["issued_at"]).set_index("issued_at")
    np.testing.assert_array_equal(test.index, predictions.index)
    np.testing.assert_allclose(test["actual_wh"], predictions["actual_wh"])
    np.testing.assert_allclose(model_predict(bundle["model"], test[bundle["features"]]), predictions["pred_wh"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(errors(predictions["actual_wh"], predictions["pred_wh"])["mae"], report["metrics"]["pred_wh"]["mae"])
    assert bundle["features"] == GROUPS[report["winner"]["group"]]
    return bundle, report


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
    if not report["example"]["flag"]:
        assert any("Số đo thực tế đạt ngưỡng" in msg.value for msg in at.warning)
    at.selectbox[0].set_value(bundle["test_start"].date()).run(timeout=20)
    at.selectbox[1].set_value(int(bundle["test_start"].hour)).run(timeout=20)
    assert not at.exception and len(at.metric) == 2


if __name__ == "__main__":
    saved = check_saved(check_clock())
    check_demo(*saved)
    print("OK: đúng lưới giờ, không dùng dữ liệu tương lai, khớp dự báo đã lưu và demo đối chiếu đúng thời điểm.")

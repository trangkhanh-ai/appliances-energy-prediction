"""Dự báo trực tiếp tổng điện năng thiết bị trong giờ kế tiếp."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "energydata_complete.csv"
OUTPUT = ROOT / "out_hourly"
INDOOR = [col for i in (1, 2, 3, 4, 5, 7, 8, 9) for col in (f"T{i}", f"RH_{i}")]
OUTSIDE = ["T6", "RH_6"]
WEATHER = ["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint"]
RANDOM = ["rv1", "rv2"]
LOAD_FEATURES = ["last_1h", "lag_2h", "lag_3h", "lag_24h", "mean_3h", "delta_1h"]
TIME_FEATURES = ["hour_sin", "hour_cos", "day_sin", "day_cos"]
GROUPS = {
    "load": LOAD_FEATURES,
    "load_time": LOAD_FEATURES + TIME_FEATURES,
    "indoor": LOAD_FEATURES + TIME_FEATURES + INDOOR,
    "outdoor": LOAD_FEATURES + TIME_FEATURES + OUTSIDE,
    "both": LOAD_FEATURES + TIME_FEATURES + INDOOR + OUTSIDE,
}
HOUR = pd.Timedelta(hours=1)


def read_data(path=DATA):
    raw = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    if not raw.index.is_monotonic_increasing or raw.index.has_duplicates:
        raise ValueError("Mốc đo phải tăng dần và không trùng.")
    if not (raw.index == raw.index.floor("10min")).all():
        raise ValueError("Có mốc đo lệch lưới 10 phút.")
    return raw


def aggregate(raw):
    # Dấu thời gian được dùng làm cuối khoảng đo: (t − 1 giờ, t].
    values = raw[["Appliances", *INDOOR, *OUTSIDE]]
    bins = values.resample("1h", closed="right", label="right")
    totals = bins["Appliances"].sum(min_count=6).rename("energy_wh")
    sensor_means = bins[INDOOR + OUTSIDE].mean().where(bins[INDOOR + OUTSIDE].count().eq(6))
    hourly = pd.concat([totals, sensor_means], axis=1)
    hourly.index.name = "issued_at"
    return hourly


def make_features(hourly):
    total = hourly["energy_wh"]
    x = pd.DataFrame(index=hourly.index)
    x["last_1h"] = total
    x["lag_2h"] = total.shift(1)
    x["lag_3h"] = total.shift(2)
    # Ở t, giờ cần dự báo kết thúc tại t+1. Cùng giờ hôm qua kết thúc t−23h.
    x["lag_24h"] = total.shift(23)
    x["mean_3h"] = total.rolling(3).mean()
    x["delta_1h"] = total - x["lag_2h"]
    x["hour_sin"] = np.sin(2 * np.pi * x.index.hour / 24)
    x["hour_cos"] = np.cos(2 * np.pi * x.index.hour / 24)
    x["day_sin"] = np.sin(2 * np.pi * x.index.dayofweek / 7)
    x["day_cos"] = np.cos(2 * np.pi * x.index.dayofweek / 7)
    return x.join(hourly[INDOOR + OUTSIDE])


def make_samples(hourly):
    x = make_features(hourly)
    x["actual_wh"] = hourly["energy_wh"].shift(-1)
    # Mọi phương án so sánh trên cùng các dòng đủ lịch sử và nhãn.
    samples = x.dropna(subset=[*GROUPS["both"], "actual_wh"]).copy()
    samples["target_ends_at"] = samples.index + HOUR
    return samples


def partition(samples):
    # Chốt mốc theo tỷ lệ 80/20 và hai lượt phát triển mở rộng 50/65/80.
    bounds = [samples.index[int(len(samples) * ratio)] for ratio in (0.50, 0.65, 0.80)]
    folds = [
        (samples[samples["target_ends_at"] <= start], samples.loc[(samples.index >= start) & (samples.index < stop) & (samples["target_ends_at"] <= stop)])
        for start, stop in zip(bounds, bounds[1:])
    ]
    test_start = bounds[-1]
    train = samples[samples["target_ends_at"] <= test_start]
    test = samples.loc[test_start:]
    return folds, train, test


def model_fit(train, cols, leaves):
    model = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.05, max_iter=200,
        max_leaf_nodes=leaves, min_samples_leaf=30, l2_regularization=1.0,
        random_state=4, early_stopping=False,
    )
    with threadpool_limits(limits=2):
        model.fit(train[cols], train["actual_wh"])
    return model


def model_predict(model, features):
    with threadpool_limits(limits=2):
        return model.predict(features)

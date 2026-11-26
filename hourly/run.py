"""Chọn cấu hình từ dữ liệu phát triển rồi chấm giờ kế tiếp trên TEST."""
import json

import joblib
import numpy as np
import pandas as pd
import sklearn

from hourly.forecast import (
    GROUPS, OUTPUT, aggregate, make_samples, model_fit, model_predict, partition, read_data,
)

BASELINES = {"last_hour": "last_1h", "yesterday": "lag_24h"}


def errors(actual, prediction):
    residual = np.asarray(prediction) - np.asarray(actual)
    return {
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.square(residual).mean())),
        "bias": float(residual.mean()),
    }


def daily_bootstrap(predictions, baseline):
    # Lấy mẫu theo ngày liền kề bên trong từng cụm, giữ các giờ trong ngày đi cùng nhau.
    delta = (predictions["pred_wh"] - predictions["actual_wh"]).abs()
    delta -= (predictions[baseline] - predictions["actual_wh"]).abs()
    days = delta.groupby(predictions.index.normalize()).agg(["sum", "size"])
    rng = np.random.default_rng(4)
    draws = rng.integers(len(days), size=(4000, len(days)))
    distribution = days["sum"].to_numpy()[draws].sum(axis=1) / days["size"].to_numpy()[draws].sum(axis=1)
    return [float(v) for v in np.quantile(distribution, [0.025, 0.975])]


def span(data):
    return {"n": len(data), "first": str(data.index.min()), "last": str(data.index.max())}


def select_model(folds):
    records = []
    for group, cols in GROUPS.items():
        for leaves in (7, 15, 31):
            fold_errors = []
            for train, val in folds:
                model = model_fit(train, cols, leaves)
                fold_errors.append(errors(val["actual_wh"], model_predict(model, val[cols]))["mae"])
            records.append({
                "group": group, "features": len(cols), "leaves": leaves,
                "fold_mae": fold_errors, "mean_mae": float(np.mean(fold_errors)),
            })
    return sorted(records, key=lambda row: (row["mean_mae"], row["features"], row["leaves"]))


def run():
    raw = read_data()
    hourly = aggregate(raw)
    samples = make_samples(hourly)
    folds, train, test = partition(samples)
    development = select_model(folds)
    winner = development[0]
    cols = GROUPS[winner["group"]]
    model = model_fit(train, cols, winner["leaves"])
    threshold = float(train["actual_wh"].quantile(0.95, interpolation="higher"))
    best_baseline = min(BASELINES, key=lambda name: np.mean([
        errors(val["actual_wh"], val[BASELINES[name]])["mae"] for _, val in folds
    ]))

    p = test[["target_ends_at", "actual_wh"]].copy()
    p["pred_wh"] = model_predict(model, test[cols])
    for name, col in BASELINES.items():
        p[name] = test[col]
    p["flag"] = p["pred_wh"] >= threshold
    p["actual_high"] = p["actual_wh"] >= threshold
    tp = int((p["flag"] & p["actual_high"]).sum())
    fp = int((p["flag"] & ~p["actual_high"]).sum())
    fn = int((~p["flag"] & p["actual_high"]).sum())
    tn = len(p) - tp - fp - fn
    p["absolute_error_wh"] = (p["actual_wh"] - p["pred_wh"]).abs()
    high = p.loc[p["actual_high"]]
    example = high.loc[high["flag"]].sort_values("absolute_error_wh").iloc[0] if tp else high.iloc[0]
    largest = p["absolute_error_wh"].idxmax()
    result = {
        "rows": len(raw), "columns": len(raw.columns) + 1,
        "missing_cells": int(raw.isna().sum().sum()), "duplicates": int(raw.index.duplicated().sum()),
        "complete_hours": int(hourly["energy_wh"].notna().sum()), "samples": len(samples),
        "raw_first": str(raw.index[0]), "raw_last": str(raw.index[-1]),
        "train": span(train), "test": span(test), "features": cols, "winner": winner,
        "folds": [{"train": span(a), "validation": span(b)} for a, b in folds],
        "development": development, "sklearn": sklearn.__version__, "pandas": pd.__version__,
        "metrics": {name: errors(p["actual_wh"], p[name]) for name in ("pred_wh", *BASELINES)},
        "best_baseline": best_baseline, "mae_delta_ci95": daily_bootstrap(p, best_baseline),
        "threshold": threshold, "high_hours": len(high),
        "high_mae": errors(high["actual_wh"], high["pred_wh"])["mae"],
        "review": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                   "precision": tp / (tp + fp) if tp + fp else None,
                   "recall": tp / (tp + fn) if tp + fn else None},
        "example": {"issued_at": str(example.name), "pred_wh": float(example["pred_wh"]),
                    "actual_wh": float(example["actual_wh"]), "flag": bool(example["flag"])},
        "worst": {"issued_at": str(largest), "pred_wh": float(p.at[largest, "pred_wh"]),
                  "actual_wh": float(p.at[largest, "actual_wh"])},
        "weekly": [
            {"week_end": str(k.date()), "n": len(g), **errors(g["actual_wh"], g["pred_wh"])}
            for k, g in p.groupby(pd.Grouper(freq="W-SUN")) if len(g)
        ],
    }
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    p.to_csv(OUTPUT / "test_predictions.csv", float_format="%.8f", lineterminator="\n")
    joblib.dump({"model": model, "features": cols, "threshold": threshold,
                 "test_start": test.index[0], "test_end": test.index[-1],
                 "example": example.name}, OUTPUT / "model.joblib", compress=3)
    print(json.dumps({k: result[k] for k in ("winner", "test", "metrics", "threshold", "review", "example", "mae_delta_ci95")}, indent=2))


if __name__ == "__main__":
    run()

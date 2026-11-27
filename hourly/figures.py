"""Vẽ các hình theo giờ từ cùng dữ liệu với notebook và báo cáo."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from hourly.forecast import OUTPUT, aggregate, read_data

BLUE = "#20547b"
INK = "#172f42"
TEAL = "#1e7467"
MUTED = "#476073"
GRID = "#dce5ec"


def vi_int(value, _position=None):
    return f"{value:,.0f}".replace(",", ".")


def operating_workflow():
    fig, ax = plt.subplots(figsize=(10, 3.05))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    steps = [
        (.028, BLUE, "#eef5fa", "16:00 · Dữ liệu", "Lấy số đo có sẵn\nđến thời điểm dự báo"),
        (.273, BLUE, "#eef5fa", "16:00 · Dự báo", "Ước lượng điện năng\ncho 16:00–17:00"),
        (.518, BLUE, "#eef5fa", "Sau khi xem dự báo", "Kiểm tra công tơ\nvà lịch chạy thiết bị"),
        (.763, TEAL, "#eaf5f1", "17:00 · Đối chiếu", "So dự báo với tổng\nsố đo thực tế của giờ đó"),
    ]
    left, width, bottom, height = .028, .207, .31, .37
    for x, color, fill, heading, detail in steps:
        ax.add_patch(FancyBboxPatch((x, bottom), width, height, boxstyle="round,pad=0.005,rounding_size=0.02",
                                    facecolor=fill, edgecolor=color, linewidth=1.0))
        ax.text(x + width / 2, .557, heading, ha="center", color=color, fontsize=12, weight="bold")
        ax.text(x + width / 2, .422, detail, ha="center", va="center", color=INK, fontsize=11.5, linespacing=1.3)
    for x, *_ in steps[:-1]:
        ax.annotate("", (x + .236, .495), (x + .216, .495),
                    arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.25, "shrinkA": 0, "shrinkB": 0})
    ax.text(left, .82, "Dự báo điện năng trong quy trình quản lý tòa nhà",
            color=INK, fontsize=17, weight="bold")
    ax.text(left, .15,
            "Nếu dự báo cao, người quản lý xem việc dời giờ chạy thiết bị có ảnh hưởng vận hành hay không.",
            color=MUTED, fontsize=11)
    return fig


def energy_distribution(raw, hourly):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.65))
    fig.subplots_adjust(left=.103, right=.978, bottom=.26, top=.80, wspace=.34)
    panels = [
        (raw["Appliances"], 50, "Dữ liệu gốc · 19.735 khoảng", "Hình 3.1.1. Điện năng theo khoảng 10 phút"),
        (hourly["energy_wh"].dropna(), 150, "Dữ liệu đã gộp · 3.289 giờ", "Hình 3.1.2. Tổng điện năng theo giờ"),
    ]
    for ax, (values, size, title, caption) in zip(axes, panels, strict=True):
        ax.hist(values, bins=np.arange(0, values.max() + 2 * size, size), color=BLUE, zorder=3)
        ax.set(title=title, xlabel="Điện năng (Wh)", ylabel="Số khoảng")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK)
        ax.yaxis.grid(color=GRID)
        ax.xaxis.set_major_formatter(FuncFormatter(vi_int))
        ax.yaxis.set_major_formatter(FuncFormatter(vi_int))
        ax.text(.5, -.37, caption, transform=ax.transAxes, ha="center", color=INK, weight="bold", fontsize=10.7)
    return fig


def prediction_preview(predictions, threshold):
    fig, ax = plt.subplots(figsize=(9, 6.2), layout="constrained")
    actual, predicted = predictions["actual_wh"], predictions["pred_wh"]
    high = actual.ge(threshold)
    flagged = predicted.ge(threshold)
    hit, missed, false_alarm = high & flagged, high & ~flagged, ~high & flagged
    ordinary = ~high & ~flagged
    ax.scatter(actual[ordinary], predicted[ordinary], s=17, color=BLUE, alpha=.3,
               label=f"{ordinary.sum()} giờ có cả dự báo và số đo dưới ngưỡng", linewidths=0)
    ax.scatter(actual[missed], predicted[missed], s=44, color="#ad4729", edgecolors="white", linewidths=.45, zorder=4,
               label=f"{missed.sum()} giờ cao bị bỏ sót")
    ax.scatter(actual[false_alarm], predicted[false_alarm], s=57, marker="D", color="#6946a0",
               edgecolors="white", linewidths=.5, zorder=4, label=f"{false_alarm.sum()} lần báo nhầm")
    if hit.any():
        ax.scatter(actual[hit], predicted[hit], s=44, color=TEAL, label=f"{hit.sum()} giờ cao được báo đúng")
    limit = 250 * np.ceil(max(actual.max(), predicted.max(), threshold) / 250)
    ax.plot([0, limit], [0, limit], "-", color="#718492", lw=1, label="Dự báo bằng số đo thực tế", zorder=1)
    ax.axvline(threshold, color=MUTED, linestyle="--", linewidth=1.2)
    ax.axhline(threshold, color=MUTED, linestyle="--", linewidth=1.2)
    ax.text(limit * .96, limit * .94, f"{hit.sum()} giờ cao được báo đúng",
            va="top", ha="right", color=MUTED, bbox={"facecolor": "white", "edgecolor": GRID, "pad": 4})
    ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="Tổng số đo thực tế trong giờ (Wh)",
           ylabel="Điện năng dự báo cho cùng giờ (Wh)")
    ax.set_title(f"Dự báo và số đo thực tế trên {len(predictions)} giờ kiểm thử", loc="left", color=INK,
                 fontsize=15, weight="bold", pad=20)
    ax.text(.0, 1.01, f"Đường đứt nét đánh dấu ngưỡng {vi_int(threshold)} Wh trên mỗi trục",
            transform=ax.transAxes, color=MUTED, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.set_major_formatter(FuncFormatter(vi_int))
    ax.yaxis.set_major_formatter(FuncFormatter(vi_int))
    ax.grid(color=GRID, alpha=.7, zorder=0)
    ax.legend(loc="upper left", fontsize=9, frameon=True)
    return fig


def save_figure(fig, path):
    fig.savefig(path, dpi=230, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", action="store_true", help="Vẽ thêm biểu đồ đề xuất từ kết quả TEST.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw = read_data()
    save_figure(operating_workflow(), args.output / "hinh-1-1-quy-trinh.png")
    save_figure(energy_distribution(raw, aggregate(raw)), args.output / "hinh-3-1-phan-bo.png")
    if args.preview:
        report = json.loads((OUTPUT / "results.json").read_text(encoding="utf-8"))
        predictions = pd.read_csv(OUTPUT / "test_predictions.csv")
        save_figure(prediction_preview(predictions, report["threshold"]), args.output / "xem-truoc-du-bao-va-so-do.png")


if __name__ == "__main__":
    main()

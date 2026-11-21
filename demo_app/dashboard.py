"""Streamlit: phát lại UCI Appliances bằng gói mô hình v2 đã khóa."""

import os
import sys
from datetime import datetime, time
from pathlib import Path
from time import monotonic
from uuid import uuid4

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from appliances_core import HORIZON, SPLITS, STEP, load_raw
from demo_app.replay_charts import hour_chart, step_chart
from demo_app.replay_log import mark_seen, record_forecast, visible_forecasts
from v2.serve import forecast_one

START = pd.Timestamp("2016-05-26 15:30")
REPORT_CASE = pd.Timestamp("2016-05-26 17:40")
SPEEDS = {"1 bước / 2 giây": 2, "1 bước / 4 giây": 4, "1 bước / 8 giây": 8}
CHART_CONFIG = {"displaylogo": False, "displayModeBar": False}

STYLE = """
<style>
.stApp { background: #f3f7fc; color: #17293e; }
[data-testid="stHeader"] {background: rgba(243,247,252,.94);}
.block-container {padding-top: 2.8rem; padding-bottom: 2rem; max-width: 1420px;}
[data-testid="stHeading"] h1 {letter-spacing: -.05rem; padding-bottom: .2rem;}
[data-testid="stMetric"] {
    background: #fff; border: 1px solid #dce6f0; border-radius: 14px; padding: 12px 16px;
}
[data-testid="stMetricValue"] {font-size: clamp(1.05rem, 2.4vw, 1.65rem);}
[data-testid="stVerticalBlockBorderWrapper"] {background: #fff; border-radius: 16px;}
[data-testid="stPlotlyChart"] {border-radius: 10px; overflow: hidden;}
h3 {font-size: 1.1rem !important;}
</style>
"""


@st.cache_resource
def load_assets():
    data, _ = load_raw(ROOT / "data/energydata_complete.csv")
    model = joblib.load(ROOT / "out_v2/bundle.joblib")
    return data, model


@st.cache_data(max_entries=512, show_spinner=False)
def predict_at(index):
    data, model = load_assets()
    return forecast_one(model, data.iloc[:index + 1])


def wh(value, decimals=2):
    return f"{value:,.{decimals}f}".translate(str.maketrans(",.", ".,")) + " Wh"


def clock_text(stamp):
    return stamp.strftime("%H:%M · %d/%m/%Y")


st.set_page_config(page_title="Dự báo điện năng tòa nhà", page_icon="⚡", layout="wide")
st.html(STYLE)

try:
    data, _ = load_assets()
except (FileNotFoundError, ValueError) as error:
    st.error(f"Không thể nạp dữ liệu hoặc mô hình của demo. {error}")
    st.stop()

state = st.session_state
first = int(data.t.searchsorted(pd.Timestamp(SPLITS["test"][0])))
last = len(data) - 1


def set_cursor(index, *, keep_playing=False):
    state.cursor = min(last, max(first, index))
    stamp = data.t.iloc[state.cursor]
    state.replay_day = stamp.date()
    state.replay_minute = stamp.hour * 60 + stamp.minute
    state.playing = keep_playing and state.cursor < last
    state.next_tick = monotonic() + SPEEDS[state.speed]


if "cursor" not in state:
    state.speed = next(iter(SPEEDS))
    set_cursor(int(data.t.searchsorted(START)))
    log_root = Path(os.environ.get("APPLIANCES_DEMO_LOG_DIR", ROOT / "runs" / "interactive_demo"))
    run_dir = log_root / uuid4().hex
    run_dir.mkdir(parents=True)
    state.journal = run_dir / "monitor.sqlite3"


def day_changed():
    start = pd.Timestamp(datetime.combine(state.replay_day, time()))
    stamp = start + pd.Timedelta(minutes=state.replay_minute)
    stop = min(start + pd.Timedelta(days=1) - STEP, data.t.iloc[last])
    set_cursor(int(data.t.searchsorted(min(stamp, stop))))


def time_changed():
    stamp = pd.Timestamp(state.replay_day) + pd.Timedelta(minutes=state.replay_minute)
    set_cursor(int(data.t.searchsorted(stamp)))


def toggle_play():
    state.playing = not state.playing
    state.next_tick = monotonic() + SPEEDS[state.speed]


def reset_tick():
    state.next_tick = monotonic() + SPEEDS[state.speed]


st.title("Dự báo điện năng tòa nhà")
st.caption("Phát lại số đo UCI Appliances trong tháng 5/2016 · mô hình HGB-L1 · mỗi bước 10 phút")


@st.fragment(run_every=SPEEDS[state.speed] if state.playing else None)
def tick():
    if state.playing and monotonic() >= state.next_tick:
        set_cursor(state.cursor + 1, keep_playing=True)
        st.rerun()


# Chạy đồng hồ trước khi tạo widget để ngày và giờ luôn đồng bộ khi tự phát.
tick()

with st.container(border=True):
    day_col, time_col, speed_col = st.columns([1.1, 2.7, 1.15])
    day_col.date_input("Ngày phát lại", min_value=data.t.iloc[first].date(),
                       max_value=data.t.iloc[last].date(), format="DD/MM/YYYY",
                       key="replay_day", on_change=day_changed)
    day_end = data.t.iloc[last]
    end_minute = day_end.hour * 60 + day_end.minute if state.replay_day == day_end.date() else 1430
    time_col.select_slider("Giờ trên đồng hồ mô phỏng", options=range(0, end_minute + 1, 10),
                           format_func=lambda m: f"{m // 60:02d}:{m % 60:02d}",
                           key="replay_minute", on_change=time_changed)
    speed_col.selectbox("Tốc độ phát", SPEEDS.keys(), key="speed", on_change=reset_tick)
    previous, play, following, example = st.columns([1, 1, 1, 1.6])
    previous.button("← Lùi 10 phút", disabled=state.cursor <= first,
                    on_click=set_cursor, args=(state.cursor - 1,), width="stretch")
    play.button("Tạm dừng" if state.playing else "▶ Tự phát", type="primary", key="play",
                disabled=state.cursor >= last, on_click=toggle_play, width="stretch")
    following.button("Tiến 10 phút →", disabled=state.cursor >= last,
                     on_click=set_cursor, args=(state.cursor + 1,), width="stretch")
    example.button("Đến ví dụ trong báo cáo", on_click=set_cursor,
                   args=(int(data.t.searchsorted(REPORT_CASE)),), width="stretch")

index = state.cursor
stamp = data.t.iloc[index]
forecast = predict_at(index)
journal = state.journal
record_forecast(journal, data, index, forecast)
rows = visible_forecasts(journal, index)
alert = forecast["alert"]
st.subheader(clock_text(stamp))
reading, estimate, band, status = st.columns(4)
reading.metric("Số đo mới nhất · 10 phút", wh(data.Appliances.iloc[index], 0))
estimate.metric("Dự báo tổng 60 phút", wh(forecast["hour_prediction_Wh"]))
band.metric("Cận trên tổng 60 phút", wh(forecast["upper_cal"]))
status.metric("Trạng thái", "Tiêu thụ cao" if alert else "Bình thường")

profile, decision = st.columns([2.1, 1], gap="medium")
with profile.container(border=True):
    st.markdown("### Số đo gần đây và dự báo 60 phút")
    st.plotly_chart(step_chart(data, index, forecast), width="stretch", config=CHART_CONFIG)
with decision.container(border=True):
    st.markdown("### Cơ sở phát cảnh báo")
    st.plotly_chart(hour_chart(forecast), width="stretch", config=CHART_CONFIG)
    low, high, limit = forecast["lower_cal"], forecast["upper_cal"], forecast["threshold"]
    st.caption(f"Dải dự báo đã hiệu chỉnh: {wh(low)} – {wh(high)} · ngưỡng nghiên cứu: {wh(limit, 0)}")
    if alert:
        st.warning("Cận trên vượt ngưỡng. Kiểm tra số đo và tải đang chạy trước khi quyết định xử lý.")
        if rows[0]["seen"]:
            st.caption("Đã ghi nhận thao tác xem cảnh báo trong phiên mô phỏng.")
        elif st.button("Đánh dấu đã xem", key="mark_seen"):
            mark_seen(journal, index)
            st.rerun()
    else:
        st.info("Cận trên chưa vượt ngưỡng. Tiếp tục theo dõi điện năng.")

with st.container(border=True):
    st.markdown("### Đối chiếu sau dự báo")
    st.caption("Tổng thực đo xuất hiện khi đồng hồ phát lại đã đi đủ 60 phút kể từ lúc phát dự báo.")
    origins = {row["origin"]: row for row in rows}
    ready = [row["origin"] for row in rows if row["actual"] is not None]
    if ready:
        if state.get("review_origin") not in ready:
            state.review_origin = ready[0]
        selected = st.selectbox("Dự báo đã đủ số đo", ready, key="review_origin",
                                format_func=lambda n: clock_text(data.t.iloc[n]))
        row = origins[selected]
        obs, pred, err = st.columns(3)
        obs.metric("Tổng thực đo", wh(row["actual"]))
        pred.metric("Dự báo tại mốc đã chọn", wh(row["prediction"]))
        err.metric("Sai số tuyệt đối", wh(abs(row["actual"] - row["prediction"])))
        if row["alert"] and row["actual"] <= row["threshold"]:
            st.info("Báo nhầm. Hệ thống đã phát cảnh báo, nhưng tổng thực đo nằm dưới hoặc bằng ngưỡng.")
        elif not row["alert"] and row["actual"] > row["threshold"]:
            st.warning("Bỏ sót. Tổng thực đo vượt ngưỡng, trong khi hệ thống chưa phát cảnh báo.")
        with st.expander("Xem số đo và dự báo từng bước"):
            st.plotly_chart(step_chart(data, selected, predict_at(selected), index),
                            width="stretch", config=CHART_CONFIG)
    else:
        mature = stamp + HORIZON * STEP
        st.info(f"Chưa có dự báo đủ số đo để đối chiếu. Mốc đang xem cần dữ liệu tới {clock_text(mature)}.")

with st.expander(f"Nhật ký phiên · {len(rows)} mốc đã phát dự báo"):
    log = pd.DataFrame([
        {"Phát lúc": clock_text(pd.Timestamp(row["issue_time"])),
         "Dự báo": wh(row["prediction"]), "Cận trên": wh(row["upper_bound"]),
         "Tổng thực đo": wh(row["actual"]) if row["actual"] is not None else "Đang chờ",
         "Cảnh báo": "Có" if row["alert"] else "Không",
         "Đã xem cảnh báo": "Có" if row["seen"] else "—"}
        for row in rows
    ])
    st.dataframe(log, hide_index=True, width="stretch")
    st.caption("Nhật ký SQLite được lưu riêng theo phiên.")

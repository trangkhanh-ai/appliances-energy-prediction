"""Streamlit phát lại dự báo một giờ từ mô hình đã huấn luyện."""
import joblib
import pandas as pd
import streamlit as st

from hourly.forecast import HOUR, OUTPUT, aggregate, make_features, model_predict, read_data

st.set_page_config(page_title="Dự báo điện năng thiết bị", layout="wide")


@st.cache_resource
def load_demo():
    bundle = joblib.load(OUTPUT / "model.joblib")
    hourly = aggregate(read_data())
    features = make_features(hourly)
    hours = features.loc[bundle["test_start"]:bundle["test_end"]].index
    return bundle, hourly, features, hours


def number(value):
    return f"{value:,.1f}".replace(",", " ").replace(".", ",")


def timestamp(value):
    return value.strftime("%H:%M · %d/%m/%Y")


st.title("Dự báo điện năng thiết bị trong giờ tới")
st.caption("Nhóm 04 · Phát lại số đo UCI theo từng giờ · Phạm vi cột Appliances")
if not (OUTPUT / "model.joblib").exists():
    st.error("Cần chạy python -m hourly.run để tạo mô hình.")
    st.stop()

bundle, hourly, features, hours = load_demo()
max_clock = hours[-1] + HOUR
clock_hours = pd.date_range(hours[0], max_clock, freq="1h")
dates = sorted(set(clock_hours.date))
example = bundle["example"]

if "day" not in st.session_state:
    st.session_state.day = example.date()
    st.session_state.hour = int(example.hour)


def jump():
    st.session_state.day = example.date()
    st.session_state.hour = int(example.hour)


def change_day():
    date = st.session_state.day
    st.session_state.hour = int(next(ts.hour for ts in clock_hours if ts.date() == date))


def advance():
    now = pd.Timestamp(st.session_state.day) + pd.Timedelta(hours=st.session_state.hour)
    later = now + HOUR
    if later <= hours[-1] + HOUR:
        st.session_state.day = later.date()
        st.session_state.hour = int(later.hour)


left, right, buttons = st.columns([1, 1, 1.5])
left.selectbox("Ngày phát lại", dates, key="day", format_func=lambda d: d.strftime("%d/%m/%Y"), on_change=change_day)
date = st.session_state.day
day_hours = [int(ts.hour) for ts in clock_hours if ts.date() == date]
right.selectbox("Mốc giờ hiện tại", day_hours, key="hour", format_func=lambda h: f"{h:02}:00")
now = pd.Timestamp(date) + pd.Timedelta(hours=st.session_state.hour)
example_button, advance_button = buttons.columns(2)
example_button.button("Ca trong báo cáo", on_click=jump, use_container_width=True)
advance_button.button("Tiến một giờ", on_click=advance, disabled=now >= max_clock, use_container_width=True)
st.caption(f"Đồng hồ mô phỏng {timestamp(now)}")

st.header("Dự báo tại mốc hiện tại")
if now > hours[-1]:
    st.info("Đã đến mốc cuối có số đo. Có thể đối chiếu dự báo của giờ vừa kết thúc.")
else:
    origin = features.loc[[now], bundle["features"]]
    if origin.isna().any(axis=None):
        st.warning("Thiếu dữ liệu lịch sử cần thiết. Bỏ qua dự báo tại mốc này.")
    else:
        forecast = float(model_predict(bundle["model"], origin)[0])
        a, b = st.columns(2)
        a.metric(f"Điện năng dự báo {now:%H:%M}–{now + HOUR:%H:%M}", number(forecast) + " Wh")
        b.metric("Ngưỡng tham khảo từ tập huấn luyện", number(bundle["threshold"]) + " Wh")
        if forecast >= bundle["threshold"]:
            st.warning("Dự báo cao. Hãy kiểm tra công tơ và lịch chạy thiết bị. Chỉ cân nhắc dời giờ chạy nếu việc đó không ảnh hưởng đến hoạt động của tòa nhà.")
        else:
            st.info("Dự báo dưới ngưỡng tham khảo. Tiếp tục theo dõi số đo và lịch thiết bị.")

st.header("Đối chiếu một giờ đã kết thúc")
if now == hours[0]:
    st.info("Chưa có giờ TEST nào kết thúc tại mốc này.")
else:
    prev = now - HOUR
    ended = features.loc[[prev], bundle["features"]]
    actual = hourly.loc[now, "energy_wh"]
    st.caption(f"Dự báo phát lúc {timestamp(prev)} cho giờ kết thúc lúc {now:%H:%M}")
    if pd.isna(actual) or ended.isna().any(axis=None):
        st.warning("Thiếu dữ liệu để đối chiếu giờ vừa kết thúc.")
    else:
        pred = float(model_predict(bundle["model"], ended)[0])
        a, b, c = st.columns(3)
        a.metric("Dự báo đã phát", number(pred) + " Wh")
        b.metric("Tổng số đo thực tế", number(actual) + " Wh")
        c.metric("Sai số tuyệt đối", number(abs(pred - actual)) + " Wh")
        if actual >= bundle["threshold"] and pred < bundle["threshold"]:
            st.warning("Số đo thực tế đạt ngưỡng nhưng dự báo dưới ngưỡng. Hãy đối chiếu công tơ và lịch chạy thiết bị.")
        else:
            st.caption("Sai số cho biết dự báo lệch bao nhiêu so với số đo thực tế.")

with st.expander("Xem điện năng đã đo đến mốc hiện tại"):
    st.line_chart(hourly.loc[:now, "energy_wh"].tail(24), y_label="Điện năng mỗi giờ (Wh)")

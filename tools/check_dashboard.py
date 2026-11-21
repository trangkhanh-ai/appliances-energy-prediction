"""Kiểm thử mốc dự báo, cảnh báo và đối chiếu trong chính ứng dụng Streamlit."""

import csv
import os
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def check_dashboard():
    with TemporaryDirectory(prefix="appliances-replay-") as temporary, patch.dict(
        os.environ, {"APPLIANCES_DEMO_LOG_DIR": temporary}
    ):
        app = AppTest.from_file(str(ROOT / "demo_app/dashboard.py"), default_timeout=30)

        def run():
            app.run()
            assert not app.exception, list(app.exception)

        def click(label):
            next(button for button in app.button if button.label == label).click()
            run()

        run()
        assert "15:30" in app.subheader[0].value and len(app.get("plotly_chart")) >= 2
        click("Đến ví dụ trong báo cáo")
        origin = app.session_state["cursor"]
        journal = app.session_state["journal"]
        assert [metric.value for metric in app.metric[:4]] == [
            "290 Wh", "1.715,25 Wh", "2.296,08 Wh", "Tiêu thụ cao"
        ]
        app.button(key="mark_seen").click()
        run()
        for _ in range(5):
            click("Tiến 10 phút →")
        with closing(sqlite3.connect(journal)) as db:
            before = db.execute("SELECT actual, seen_at FROM forecasts WHERE origin = ?", (origin,))
            assert before.fetchone() == (None, origin)
        click("Tiến 10 phút →")
        app.selectbox(key="review_origin").select(origin)
        run()
        assert any(metric.value == "1.250,00 Wh" for metric in app.metric)
        assert any("Báo nhầm" in info.value for info in app.info)
        with (ROOT / "out_v2/test_predictions.csv").open(encoding="utf8", newline="") as stream:
            saved = {row["issue_time"]: row for row in csv.DictReader(stream)}
        with closing(sqlite3.connect(journal)) as db:
            rows = db.execute("SELECT issue_time, prediction, upper_bound, alert FROM forecasts").fetchall()
        for stamp, point, upper, alert in rows:
            reference = saved[stamp]
            assert abs(float(reference["selected_hour_prediction"]) - point) < 1e-9
            assert abs(float(reference["upper_cal"]) - upper) < 1e-9
            assert (reference["alert"] == "True") == bool(alert)
        click("Đến ví dụ trong báo cáo")
        assert not any(metric.value == "1.250,00 Wh" for metric in app.metric)
        app.select_slider(key="replay_minute").set_value(1430)
        run()
        click("Tiến 10 phút →")
        assert app.date_input(key="replay_day").value == date(2016, 5, 27)
        assert app.select_slider(key="replay_minute").value == 0
        app.select_slider(key="replay_minute").set_value(1080)
        run()
        assert "18:00" in app.subheader[0].value and app.button(key="play").disabled
    return len(rows)


if __name__ == "__main__":
    print(f"PASS: {check_dashboard()} dự báo khớp CSV. Đã kiểm chờ số đo, tua lại, qua ngày và cuối chuỗi.")

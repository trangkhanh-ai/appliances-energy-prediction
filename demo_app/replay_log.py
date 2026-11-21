"""Nhật ký phiên phát lại. Chỉ hiển thị số đo đã đến tại mốc đang xem."""

import sqlite3
from contextlib import closing

from appliances_core import HORIZON


def record_forecast(path, data, cursor, forecast):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS forecasts (
                origin INTEGER PRIMARY KEY, issue_time TEXT, prediction REAL,
                upper_bound REAL, threshold REAL, alert INTEGER, actual REAL,
                seen_at INTEGER
            )
        """)
        db.execute("""
            INSERT OR IGNORE INTO forecasts
                (origin, issue_time, prediction, upper_bound, threshold, alert)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (cursor, forecast["issue_time"], forecast["hour_prediction_Wh"],
              forecast["upper_cal"], forecast["threshold"], forecast["alert"]))
        ready = db.execute(
            "SELECT origin FROM forecasts WHERE actual IS NULL AND origin + ? <= ?",
            (HORIZON, cursor),
        ).fetchall()
        for (origin,) in ready:
            actual = data.Appliances.iloc[origin + 1:origin + HORIZON + 1].sum()
            db.execute("UPDATE forecasts SET actual = ? WHERE origin = ?", (float(actual), origin))


def mark_seen(path, cursor):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE forecasts SET seen_at = ? WHERE origin = ? AND alert = 1",
                   (cursor, cursor))


def visible_forecasts(path, cursor):
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""
            SELECT origin, issue_time, prediction, upper_bound, threshold, alert,
                CASE WHEN origin + ? <= ? THEN actual END AS actual,
                CASE WHEN seen_at <= ? THEN 1 ELSE 0 END AS seen
            FROM forecasts WHERE origin <= ? ORDER BY origin DESC
        """, (HORIZON, cursor, cursor, cursor)).fetchall()
        return [dict(row) for row in rows]

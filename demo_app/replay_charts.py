"""Biểu đồ phát lại. Mỗi 10 phút và tổng giờ có đơn vị riêng."""

import plotly.graph_objects as go

from appliances_core import HORIZON, STEP

ACTUAL = "#157e78"
FORECAST = "#335cca"
LIMIT = "#b45309"


def step_chart(data, origin, forecast, clock=None):
    """Hiển thị số đo tương lai của dự báo cũ khi đồng hồ phát lại đã đến."""
    clock = origin if clock is None else clock
    history = data.iloc[max(0, origin - 18):origin + 1]
    arrived = data.iloc[origin + 1:min(clock, origin + HORIZON) + 1]
    issued = data.t.iloc[origin]
    ahead = [issued + STEP * n for n in range(1, HORIZON + 1)]
    fig = go.Figure()
    fig.add_scatter(x=history.t.tolist() + arrived.t.tolist(),
                    y=history.Appliances.tolist() + arrived.Appliances.tolist(),
                    name="Số đo đã đến", mode="lines+markers",
                    line=dict(color=ACTUAL, width=3), marker=dict(size=5),
                    hovertemplate="%{x|%H:%M} · %{y:,.0f} Wh<extra>Số đo đã đến</extra>")
    fig.add_scatter(x=ahead, y=forecast["point_steps_Wh"], name="Dự báo từng bước",
                    mode="lines+markers", line=dict(color=FORECAST, width=3, dash="dash"),
                    marker=dict(size=8),
                    hovertemplate="%{x|%H:%M} · %{y:,.1f} Wh<extra>Dự báo</extra>")
    fig.add_vrect(x0=issued, x1=ahead[-1] + STEP / 3, fillcolor="#edf2ff",
                  opacity=.75, line_width=0, layer="below")
    fig.add_vline(x=issued, line_width=1, line_dash="dot", line_color="#627487")
    fig.update_layout(
        height=330, margin=dict(l=8, r=14, t=6, b=0),
        legend=dict(orientation="h", x=0, y=-.22),
        hovermode="x unified", separators=",.")
    fig.update_xaxes(tickformat="%H:%M", gridcolor="#edf2f6", showspikes=True)
    fig.update_yaxes(title="Wh mỗi 10 phút", rangemode="tozero", gridcolor="#edf2f6")
    return fig


def hour_chart(forecast):
    low, high = forecast["lower_cal"], forecast["upper_cal"]
    point, limit = forecast["hour_prediction_Wh"], forecast["threshold"]
    fig = go.Figure()
    fig.add_scatter(x=[low, high], y=[0, 0], mode="lines+markers", name="Dải hiệu chỉnh",
                    line=dict(color="#9eb4ec", width=14), marker=dict(size=10),
                    hovertemplate="%{x:,.1f} Wh<extra>Dải hiệu chỉnh</extra>")
    fig.add_scatter(x=[point], y=[0], mode="markers", name="Dự báo điểm",
                    marker=dict(symbol="diamond", size=12, color=FORECAST,
                                line=dict(color="white", width=1)),
                    hovertemplate="%{x:,.1f} Wh<extra>Dự báo điểm</extra>")
    fig.add_vline(x=limit, line_dash="dash", line_width=2, line_color=LIMIT)
    fig.add_annotation(x=limit, y=.23, text="Ngưỡng", showarrow=False, font=dict(color=LIMIT))
    fig.update_xaxes(title="Wh trong 60 phút", range=[0, 1.15 * max(high, point, limit)],
                     nticks=5, gridcolor="#edf2f6")
    fig.update_yaxes(range=[-.25, .4], visible=False)
    fig.update_layout(height=135, margin=dict(l=9, r=12, t=4, b=0),
                      showlegend=False, separators=",.")
    return fig

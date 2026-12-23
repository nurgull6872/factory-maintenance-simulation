"""Plotly figure builders for the dashboard (light theme, one axis per chart)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

# ---- palette (validated reference palette, light mode) ----------------------
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
SURFACE = "#ffffff"
NEUTRAL = "#9c9c9c"
NEUTRAL_LIGHT = "#d4d4d4"

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

POLICY_COLORS = {"Kritiklik": SERIES[0], "FIFO": NEUTRAL}

STATE_LABELS = {
    "working": "Çalışıyor",
    "starved": "Aç (girdi yok)",
    "blocked": "Bloke (çıktı dolu)",
    "waiting_repair": "Teknisyen bekliyor",
    "in_repair": "Tamirde",
}
STATE_COLORS = {
    "working": "#0aac23",       # status: good
    "starved": NEUTRAL_LIGHT,
    "blocked": NEUTRAL,
    "waiting_repair": "#dc3c3d",  # status: critical
    "in_repair": "#fbb315",       # status: warning
}


def _base(fig: go.Figure, title: str | None = None, height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left") if title else None,
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(color=INK_2, size=12),
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
        hoverlabel=dict(bgcolor=SURFACE, font_color=INK),
        barcornerradius=4,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, ticks="", zeroline=False)
    fig.update_yaxes(gridcolor=GRID, gridwidth=1, linecolor=GRID, zeroline=False)
    return fig


def station_colors(station_names: list[str]) -> dict[str, str]:
    """Fixed-order categorical colors by station position (max 8)."""
    return {name: SERIES[i % len(SERIES)] for i, name in enumerate(station_names)}


# ---- comparison ---------------------------------------------------------------
def policy_distribution(df: pd.DataFrame, metric: str, label: str, order: list[str]) -> go.Figure:
    fig = go.Figure()
    for p in order:
        vals = df.loc[df["policy"] == p, metric]
        fig.add_trace(go.Box(
            y=vals, name=p, marker_color=POLICY_COLORS[p], line=dict(width=2),
            boxpoints="all", jitter=0.4, pointpos=0, marker=dict(size=8, line=dict(width=2, color=SURFACE)),
            fillcolor="rgba(0,0,0,0)",
            hovertemplate=f"{p}<br>{label}: %{{y:,.1f}}<extra></extra>",
        ))
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title=label)
    return _base(fig, f"{label}: tekrarlar arası dağılım")


def paired_gain(df: pd.DataFrame, metric: str, label: str, treatment: str, baseline: str) -> go.Figure:
    """Per-replication difference treatment - baseline (same random seed)."""
    wide = df.pivot_table(index="replication", columns="policy", values=metric)
    diff = (wide[treatment] - wide[baseline]).sort_values()
    colors = [SERIES[0] if v > 0 else NEUTRAL for v in diff]
    fig = go.Figure(go.Bar(
        x=[str(i) for i in range(1, len(diff) + 1)], y=diff.values, marker_color=colors,
        customdata=diff.index, hovertemplate="Tekrar (seed %{customdata})<br>Fark: %{y:+,.1f}<extra></extra>",
    ))
    fig.add_hline(y=0, line=dict(color=INK_2, width=1))
    fig.update_xaxes(title="Tekrarlar (farka göre sıralı)", showticklabels=False)
    fig.update_yaxes(title=f"{label} farkı")
    fig.update_layout(bargap=0.15)
    return _base(fig, f"Her tekrarda {treatment} − {baseline}: {label}")


def wait_by_station(df: pd.DataFrame, stations: list[tuple[str, str]], order: list[str]) -> go.Figure:
    fig = go.Figure()
    names = [name for _, name in stations]
    for p in order:
        sub = df[df["policy"] == p]
        means = [sub[f"wait_h__{sid}"].mean() * 60 for sid, _ in stations]
        fig.add_trace(go.Bar(
            x=names, y=means, name=p, marker_color=POLICY_COLORS[p],
            hovertemplate=f"{p}<br>%{{x}}: %{{y:.0f}} dk<extra></extra>",
        ))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_yaxes(title="Ortalama teknisyen bekleme (dk)")
    return _base(fig, "İstasyon bazında teknisyen bekleme süresi")


# ---- line structure -----------------------------------------------------------
def station_capacity(stations, bottleneck_id: str) -> go.Figure:
    names = [s.name for s in stations]
    caps = [s.capacity_per_min * 60 for s in stations]
    colors = [SERIES[0] if s.id == bottleneck_id else NEUTRAL_LIGHT for s in stations]
    fig = go.Figure(go.Bar(
        x=names, y=caps, marker_color=colors,
        customdata=[[s.machines, s.process_time_min] for s in stations],
        hovertemplate="%{x}<br>%{y:.2f} parti/saat<br>%{customdata[0]} makine × %{customdata[1]} dk<extra></extra>",
    ))
    i = next(k for k, s in enumerate(stations) if s.id == bottleneck_id)
    fig.add_annotation(x=names[i], y=caps[i], text="Darboğaz", showarrow=False, yshift=14,
                       font=dict(color=INK, size=12))
    fig.update_yaxes(title="Tasarım kapasitesi (parti/saat)")
    fig.update_layout(bargap=0.35)
    return _base(fig, "İstasyon kapasiteleri (arıza yokken)")


def machine_states(machines: pd.DataFrame, station_order: list[str]) -> go.Figure:
    agg = machines.groupby("station", sort=False)[[f"{s}_h" for s in STATE_LABELS]].mean()
    agg = agg.reindex(station_order)
    share = agg.div(agg.sum(axis=1), axis=0) * 100
    fig = go.Figure()
    for s, label in STATE_LABELS.items():
        fig.add_trace(go.Bar(
            y=share.index, x=share[f"{s}_h"], name=label, orientation="h",
            marker=dict(color=STATE_COLORS[s], line=dict(color=SURFACE, width=2)),
            hovertemplate=f"%{{y}}<br>{label}: %{{x:.1f}}%<extra></extra>",
        ))
    fig.update_layout(barmode="stack", bargap=0.35, barcornerradius=0, legend_traceorder="normal")
    fig.update_xaxes(title="Zaman payı (%)", range=[0, 100], showgrid=True, gridcolor=GRID)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _base(fig, "Makine durumlarının zaman dağılımı (istasyon ortalaması)", height=380)


# ---- single run -------------------------------------------------------------------
def repair_gantt(repairs: pd.DataFrame, station_order: list[str], technicians: int) -> go.Figure:
    colors = station_colors(station_order)
    fig = go.Figure()
    for st_name in station_order:
        sub = repairs[repairs["station"] == st_name]
        if sub.empty:
            continue
        fig.add_trace(go.Bar(
            y=[f"Teknisyen {t + 1}" for t in sub["technician"]],
            x=sub["repair_h"], base=sub["start_h"], orientation="h", name=st_name,
            marker=dict(color=colors[st_name], line=dict(color=SURFACE, width=1)),
            customdata=sub[["machine", "wait_h", "repair_h"]].to_numpy(),
            hovertemplate=(
                "%{customdata[0]}<br>Başlangıç: %{base:.1f}. saat"
                "<br>Tamir: %{customdata[2]:.1f} sa<br>Bekleme: %{customdata[1]:.1f} sa<extra></extra>"
            ),
        ))
    fig.update_layout(barmode="overlay", bargap=0.4, barcornerradius=2)
    fig.update_xaxes(title="Simülasyon saati", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(categoryorder="array",
                     categoryarray=[f"Teknisyen {t + 1}" for t in reversed(range(technicians))], showgrid=False)
    return _base(fig, "Bakım ekibinin iş planı (Gantt)", height=140 + 50 * technicians)


def cumulative_gap(outputs: dict[str, pd.DataFrame], treatment: str, baseline: str, unit: str) -> go.Figure:
    """Running output difference treatment - baseline on the same failure scenario."""
    t = outputs[treatment].set_index("hour")["finished"]
    b = outputs[baseline].set_index("hour")["finished"]
    gap = (t - b).dropna()
    fig = go.Figure(go.Scatter(
        x=gap.index, y=gap.values, mode="lines", line=dict(color=POLICY_COLORS[treatment], width=2),
        hovertemplate=f"%{{x:.0f}}. saat<br>Fark: %{{y:+,}} {unit}<extra></extra>",
    ))
    fig.add_hline(y=0, line=dict(color=INK_2, width=1))
    fig.add_annotation(x=gap.index[-1], y=gap.iloc[-1], text=f"{gap.iloc[-1]:+,} {unit}", showarrow=False,
                       xanchor="right", xshift=-6, yshift=14, font=dict(color=INK, size=12))
    fig.update_layout(hovermode="x")
    fig.update_xaxes(title="Simülasyon saati", showspikes=True, spikecolor=INK_2, spikethickness=1)
    fig.update_yaxes(title=f"Kümülatif fark ({unit})")
    return _base(fig, f"Biriken üretim farkı: {treatment} − {baseline} (aynı arıza senaryosu)")


# ---- what-if ------------------------------------------------------------------------
def sweep_line(summary: pd.DataFrame, metric: str, label: str, order: list[str]) -> go.Figure:
    fig = go.Figure()
    for p in order:
        sub = summary[summary["policy"] == p].sort_values("technicians")
        fig.add_trace(go.Scatter(
            x=sub["technicians"], y=sub[f"{metric}_mean"], name=p, mode="lines+markers",
            line=dict(color=POLICY_COLORS[p], width=2),
            marker=dict(size=9, line=dict(color=SURFACE, width=2)),
            error_y=dict(type="data", array=sub[f"{metric}_ci95"], color=POLICY_COLORS[p], thickness=1.5, width=4),
            hovertemplate=f"{p}<br>%{{x}} teknisyen<br>{label}: %{{y:,.1f}}<extra></extra>",
        ))
    fig.update_xaxes(title="Teknisyen sayısı", dtick=1)
    fig.update_yaxes(title=label)
    return _base(fig, label)

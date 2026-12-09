"""Plotly figure builders with one shared visual style.

Rules applied everywhere (see README "Chart rules"):
- one template: white background, light grey grid, system sans font, hover on all marks
- fixed categorical palette; clusters always map to the same colour
- single-series bars use PRIMARY; sequential heatmaps use one blue hue;
  correlation/loadings heatmaps are diverging red <-> grey <-> blue fixed to [-1, 1]
- no dual axes, no pies, legends whenever there are 2+ series
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from src import config as C

FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
GRID = "#e8ebef"
AXIS = "#9aa3ad"
TEXT = "#1f2933"

# ---------------------------------------------------------------- template
pio.templates["spotify_dv"] = go.layout.Template(
    layout=dict(
        font=dict(family=FONT, size=13, color=TEXT),
        paper_bgcolor="white",
        plot_bgcolor="white",
        colorway=C.PALETTE,
        # Title anchored above the plot area with padding, so the horizontal
        # legend (which sits just above the plot) never collides with it.
        title=dict(font=dict(size=16), x=0, xanchor="left", xref="paper",
                   y=1, yref="paper", yanchor="bottom", pad=dict(b=34)),
        margin=dict(l=10, r=10, t=90, b=10),
        hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(family=FONT, size=12, color=TEXT)),
        hovermode="closest",
        xaxis=dict(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=AXIS, ticks="outside",
                   tickcolor=AXIS, automargin=True, title=dict(standoff=8)),
        yaxis=dict(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=AXIS, ticks="outside",
                   tickcolor=AXIS, automargin=True, title=dict(standoff=8)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)"),
        bargap=0.15,
    )
)
pio.templates.default = "spotify_dv"


def label(f: str) -> str:
    """Axis label with units, e.g. 'Tempo (BPM)'."""
    return C.FEATURE_LABELS.get(f, f)


def short(f: str) -> str:
    return C.FEATURE_SHORT.get(f, f)


def _base(fig: go.Figure, title: str | None, height: int = 420) -> go.Figure:
    fig.update_layout(title=title, height=height)
    return fig


def cluster_name(cid: int, names: dict) -> str:
    """'C1 · High valence · High danceability'."""
    return f"C{cid} · {names.get(str(cid), '')}"


# ====================================================================== simple bars / histograms
def histogram(values: pd.Series, x_title: str, title: str | None = None, nbins: int = 50,
              xbins: dict | None = None) -> go.Figure:
    """Single-series histogram (one colour)."""
    fig = go.Figure(go.Histogram(
        x=values, nbinsx=nbins, xbins=xbins, marker_color=C.PRIMARY,
        marker_line=dict(color="white", width=1),
        hovertemplate=f"{x_title}: %{{x}}<br>Songs: %{{y:,}}<extra></extra>"))
    fig.update_layout(xaxis_title=x_title, yaxis_title="Songs (count)", bargap=0.02)
    return _base(fig, title)


def hbar(df: pd.DataFrame, cat: str, val: str, x_title: str, title: str | None = None,
         fmt: str = ",.0f", colors: list[str] | None = None, hover_extra: str | None = None,
         height: int | None = None) -> go.Figure:
    """Horizontal single-series bar, largest at top. colors optional (entity colours)."""
    d = df.sort_values(val)
    custom = d[hover_extra] if hover_extra else None
    extra = f"<br>{hover_extra.replace('_', ' ').capitalize()}: %{{customdata:,}}" if hover_extra else ""
    fig = go.Figure(go.Bar(
        x=d[val], y=d[cat].astype(str), orientation="h",
        marker=dict(color=colors if colors is not None else C.PRIMARY, cornerradius=4),
        customdata=custom, texttemplate=f"%{{x:{fmt}}}", textposition="outside",
        cliponaxis=False,
        hovertemplate=f"%{{y}}<br>{x_title}: %{{x:{fmt}}}{extra}<extra></extra>"))
    fig.update_layout(xaxis_title=x_title, yaxis_title=None)
    fig.update_yaxes(showgrid=False)
    return _base(fig, title, height or max(300, 28 * len(d) + 90))


# ====================================================================== distributions
def box_from_stats(stats: pd.DataFrame, feature: str, title: str | None = None) -> go.Figure:
    """Horizontal box plot from precomputed quartiles (one series, one colour)."""
    s = stats.iloc[::-1]  # highest median at the top
    fig = go.Figure(go.Box(
        y=s["group"], q1=s["q1"], median=s["median"], q3=s["q3"], mean=s["mean"],
        lowerfence=s["lowerfence"], upperfence=s["upperfence"], orientation="h",
        marker_color=C.PRIMARY, fillcolor="rgba(37,125,224,0.25)", line_width=1.5,
        boxpoints=False, name=short(feature), hoverinfo="y+x"))
    fig.update_layout(xaxis_title=label(feature), yaxis_title=None, showlegend=False)
    fig.update_yaxes(showgrid=False)
    return _base(fig, title, max(320, 30 * len(s) + 90))


def density_heatmap(df: pd.DataFrame, x: str, y: str, title: str | None = None,
                    nbins: int = 40) -> go.Figure:
    """2D histogram (counts per cell) instead of a 80k-point scatter that would overplot."""
    fig = go.Figure(go.Histogram2d(
        x=df[x], y=df[y], nbinsx=nbins, nbinsy=nbins, colorscale=C.SEQUENTIAL_SCALE,
        colorbar=dict(title="Songs"),
        hovertemplate=f"{short(x)}: %{{x}}<br>{short(y)}: %{{y}}<br>Songs: %{{z:,}}<extra></extra>"))
    fig.update_layout(xaxis_title=label(x), yaxis_title=label(y))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return _base(fig, title, 480)


# ====================================================================== heatmaps
def diverging_heatmap(mat: pd.DataFrame, title: str | None = None, value_name: str = "r",
                      zrange: float = 1.0, x_labels=None, y_labels=None, fmt: str = ".2f",
                      height: int | None = None) -> go.Figure:
    """Diverging red <-> grey <-> blue heatmap with a fixed symmetric range.

    Correlations and loadings use zrange=1 (the full [-1, 1] range) so colours
    mean the same thing on every chart and every filter.
    """
    x = x_labels if x_labels is not None else [short(c) for c in mat.columns]
    y = y_labels if y_labels is not None else [short(i) for i in mat.index]
    z = mat.to_numpy(dtype=float)
    text = np.where(np.isnan(z), "", np.vectorize(lambda v: f"{v:{fmt}}")(np.nan_to_num(z)))
    fig = go.Figure(go.Heatmap(
        z=z, x=x, y=y, zmin=-zrange, zmax=zrange, zmid=0, colorscale=C.DIVERGING_SCALE,
        text=text, texttemplate="%{text}", textfont=dict(size=11),
        colorbar=dict(title=value_name), xgap=2, ygap=2,
        hovertemplate=f"%{{y}} × %{{x}}<br>{value_name} = %{{z:{fmt}}}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="bottom")
    return _base(fig, title, height or max(380, 34 * len(y) + 120))


def sequential_heatmap(mat: pd.DataFrame, title: str | None = None, value_name: str = "%",
                       fmt: str = ".0f", x_title: str | None = None, y_title: str | None = None,
                       height: int | None = None) -> go.Figure:
    """Single-hue blue heatmap for shares/counts."""
    z = mat.to_numpy(dtype=float)
    text = np.vectorize(lambda v: f"{v:{fmt}}")(z)
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(c) for c in mat.columns], y=[str(i) for i in mat.index],
        colorscale=C.SEQUENTIAL_SCALE, zmin=0, text=text, texttemplate="%{text}",
        textfont=dict(size=11), colorbar=dict(title=value_name), xgap=2, ygap=2,
        hovertemplate=f"%{{y}} × %{{x}}<br>{value_name}: %{{z:{fmt}}}<extra></extra>"))
    fig.update_layout(xaxis_title=x_title, yaxis_title=y_title)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, tickangle=-35)
    return _base(fig, title, height or max(360, 40 * len(mat) + 160))


# ====================================================================== popularity
def signed_bar(rho: pd.Series, x_title: str, title: str | None = None) -> go.Figure:
    """Horizontal bars of correlations, blue = positive, red = negative (two legend entries)."""
    fig = go.Figure()
    for name, sel, color in [("Positive", rho >= 0, C.POS_COLOR), ("Negative", rho < 0, C.NEG_COLOR)]:
        s = rho[sel]
        fig.add_bar(x=s.values, y=[short(i) for i in s.index], orientation="h", name=name,
                    marker=dict(color=color, cornerradius=4),
                    texttemplate="%{x:+.3f}", textposition="outside", cliponaxis=False,
                    hovertemplate="%{y}<br>ρ = %{x:+.3f}<extra></extra>")
    order = [short(i) for i in rho.sort_values().index]
    fig.update_yaxes(categoryorder="array", categoryarray=order, showgrid=False)
    lim = max(0.05, float(np.nanmax(np.abs(rho.values))) * 1.35) if rho.notna().any() else 1
    fig.update_xaxes(range=[-lim, lim], zeroline=True, zerolinecolor=AXIS)
    fig.update_layout(xaxis_title=x_title, yaxis_title=None, barmode="overlay")
    return _base(fig, title, max(320, 34 * len(rho) + 100))


def grouped_bar(df: pd.DataFrame, cat: str, series: str, val: str, y_title: str,
                title: str | None = None, order: list | None = None, colors: dict | None = None,
                raw_col: str | None = None) -> go.Figure:
    """Vertical grouped bars, one trace per series value, fixed colours per series."""
    fig = go.Figure()
    names = order or list(df[series].unique())
    for i, s in enumerate(names):
        d = df[df[series] == s]
        color = (colors or {}).get(s, C.PALETTE[i])
        extra = "<br>Raw mean: %{customdata:.3f}" if raw_col else ""
        fig.add_bar(x=[short(c) for c in d[cat]], y=d[val], name=s,
                    marker=dict(color=color, cornerradius=4),
                    customdata=d[raw_col] if raw_col else None,
                    hovertemplate=f"{s}<br>%{{x}}: %{{y:.3f}}{extra}<extra></extra>")
    fig.update_layout(barmode="group", yaxis_title=y_title, xaxis_title=None,
                      bargroupgap=0.08)
    fig.update_xaxes(showgrid=False)
    return _base(fig, title)


def decile_line(dec: pd.DataFrame, feature: str, title: str | None = None) -> go.Figure:
    """Mean popularity per feature decile with 95% CI whiskers."""
    hover = (f"Decile %{{x}}<br>{short(feature)}: %{{customdata[0]:.3g}} – %{{customdata[1]:.3g}}"
             "<br>Mean popularity: %{y:.1f} ± %{customdata[2]:.1f}<br>Songs: %{customdata[3]:,} "
             "(%{customdata[4]:.0%})<extra></extra>")
    fig = go.Figure(go.Scatter(
        x=dec["decile"].astype(int), y=dec["mean_pop"], mode="lines+markers",
        line=dict(color=C.PRIMARY, width=2), marker=dict(size=8, color=C.PRIMARY),
        error_y=dict(type="data", array=dec["ci"], color=C.PRIMARY, thickness=1.5, width=4),
        customdata=np.c_[dec["lo"], dec["hi"], dec["ci"], dec["n"], dec["share"]], hovertemplate=hover,
        name="Mean popularity"))
    n_bins = len(dec)
    x_title = (f"{short(feature)} decile (1 = lowest 10%, 10 = highest 10%)" if n_bins == 10 else
               f"{short(feature)} bin (1 = lowest; {n_bins} bins because many songs share the same value)")
    fig.update_layout(xaxis_title=x_title,
                      yaxis_title="Mean popularity (0–100)", showlegend=False)
    fig.update_xaxes(dtick=1)
    return _base(fig, title, 400)


# ====================================================================== PCA / clusters
def pca_scatter(df: pd.DataFrame, names: dict, focus: int | None = None,
                explained: list | None = None, title: str | None = None) -> go.Figure:
    """PC1 vs PC2 coloured by cluster (WebGL). Focus mode greys out other clusters."""
    fig = go.Figure()
    ev = explained or [np.nan, np.nan]
    clusters = sorted(df["cluster"].unique())
    # Draw greyed clusters first so the focused one sits on top.
    for cid in sorted(clusters, key=lambda c: c == focus):
        d = df[df["cluster"] == cid]
        dim = focus is not None and cid != focus
        fig.add_trace(go.Scattergl(
            x=d["PC1"], y=d["PC2"], mode="markers", name=cluster_name(cid, names),
            marker=dict(size=4, color=C.MUTED if dim else C.cluster_color(cid),
                        opacity=0.25 if dim else 0.55),
            customdata=np.c_[d["track_name"], d["artists"], d["popularity"]],
            hovertemplate=("<b>%{customdata[0]}</b><br>%{customdata[1]}<br>"
                           "Popularity: %{customdata[2]}<br>PC1: %{x:.2f}, PC2: %{y:.2f}"
                           f"<extra>C{cid}</extra>")))
    fig.update_layout(
        xaxis_title=f"PC1 ({ev[0]:.0%} of variance) – loud/energetic →",
        yaxis_title=f"PC2 ({ev[1]:.0%} of variance) – danceable/happy →",
        legend=dict(itemsizing="constant", orientation="v", y=1, yanchor="top", x=1.02, xanchor="left"))
    return _base(fig, title, 560)


def scree(explained: list, title: str | None = None) -> go.Figure:
    """Explained variance per component (bars) and cumulative (line), both in % on one axis."""
    pcs = [f"PC{i + 1}" for i in range(len(explained))]
    ev = np.array(explained) * 100
    fig = go.Figure()
    fig.add_bar(x=pcs, y=ev, name="Per component", marker=dict(color=C.PRIMARY, cornerradius=4),
                hovertemplate="%{x}: %{y:.1f}% of variance<extra></extra>")
    fig.add_scatter(x=pcs, y=ev.cumsum(), name="Cumulative", mode="lines+markers",
                    line=dict(color=C.PALETTE[1], width=2), marker=dict(size=8),
                    hovertemplate="Up to %{x}: %{y:.1f}%<extra></extra>")
    fig.update_layout(yaxis_title="Explained variance (%)", xaxis_title="Principal component",
                      yaxis_range=[0, 105])
    fig.update_xaxes(showgrid=False)
    return _base(fig, title, 380)


def cluster_bar(summary: pd.DataFrame, val: str, x_title: str, names: dict, fmt: str,
                title: str | None = None) -> go.Figure:
    """Bar per cluster in that cluster's fixed colour (cluster order, not value order)."""
    s = summary.sort_values("cluster", ascending=False)  # C1 on top
    fig = go.Figure(go.Bar(
        x=s[val], y=[f"C{c}" for c in s["cluster"]], orientation="h",
        marker=dict(color=[C.cluster_color(c) for c in s["cluster"]], cornerradius=4),
        customdata=[cluster_name(c, names) for c in s["cluster"]],
        texttemplate=f"%{{x:{fmt}}}", textposition="outside", cliponaxis=False,
        hovertemplate=f"%{{customdata}}<br>{x_title}: %{{x:{fmt}}}<extra></extra>"))
    fig.update_layout(xaxis_title=x_title, yaxis_title=None, showlegend=False)
    fig.update_yaxes(showgrid=False)
    return _base(fig, title, max(280, 40 * len(s) + 100))


def k_selection(k_table: pd.DataFrame, metric: str, chosen_k: int, y_title: str,
                title: str | None = None) -> go.Figure:
    """Elbow (inertia) or silhouette curve with the chosen k highlighted."""
    fig = go.Figure()
    fig.add_scatter(x=k_table["k"], y=k_table[metric], mode="lines+markers", name=y_title,
                    line=dict(color=C.PRIMARY, width=2), marker=dict(size=8),
                    hovertemplate=f"k = %{{x}}<br>{y_title}: %{{y:,.4g}}<extra></extra>")
    row = k_table[k_table["k"] == chosen_k]
    fig.add_scatter(x=row["k"], y=row[metric], mode="markers", name=f"Chosen k = {chosen_k}",
                    marker=dict(size=14, color=C.PALETTE[1], line=dict(color="white", width=2)),
                    hovertemplate=f"Chosen k = %{{x}}<br>{y_title}: %{{y:,.4g}}<extra></extra>")
    fig.add_vline(x=chosen_k, line=dict(color=C.PALETTE[1], dash="dot", width=1))
    fig.update_layout(xaxis_title="Number of clusters (k)", yaxis_title=y_title)
    fig.update_xaxes(dtick=1)
    return _base(fig, title, 360)


# ====================================================================== genres / songs
def radar(profiles: pd.DataFrame, features: list[str], title: str | None = None) -> go.Figure:
    """Radar of 0-1 scaled mean features, one trace per selected genre.

    Colour follows the pick slot (1st pick = palette[0], ...), so removing a
    genre does not repaint the others already chosen.
    """
    theta = [short(f) for f in features] + [short(features[0])]
    fig = go.Figure()
    for i, (name, row) in enumerate(profiles.iterrows()):
        r = list(row[features].values) + [row[features[0]]]
        fig.add_trace(go.Scatterpolar(
            r=r, theta=theta, name=str(name), mode="lines+markers",
            line=dict(color=C.PALETTE[i], width=2), marker=dict(size=6),
            fill="toself", fillcolor=_rgba(C.PALETTE[i], 0.08),
            hovertemplate=f"{name}<br>%{{theta}}: %{{r:.2f}}<extra></extra>"))
    fig.update_layout(polar=dict(
        bgcolor="white",
        radialaxis=dict(range=[0, 1], gridcolor=GRID, linecolor=GRID, tickfont=dict(size=10)),
        angularaxis=dict(gridcolor=GRID, linecolor=AXIS)),
        # Legend below the polar area so it never covers the top axis label.
        legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5))
    return _base(fig, title, 540)


def song_vs_average(song: pd.Series, avg: pd.Series, features: list[str], song_label: str,
                    title: str | None = None, raw_song=None, raw_avg=None) -> go.Figure:
    """Grouped bars: the selected song vs the dataset mean, on the 0-1 scale."""
    df = pd.DataFrame({
        "feature": features * 2,
        "series": [song_label] * len(features) + ["Dataset average"] * len(features),
        "value": list(song[features].values) + list(avg[features].values),
        "raw": list(raw_song[features].values) + list(raw_avg[features].values),
    })
    return grouped_bar(df, "feature", "series", "value",
                       "Value (min–max scaled, 0–1)", title,
                       order=[song_label, "Dataset average"],
                       colors={song_label: C.PALETTE[0], "Dataset average": C.MUTED},
                       raw_col="raw")


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"

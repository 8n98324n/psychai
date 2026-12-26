# Copyright (c) 2026 Ivan Liu.
# Licensed under GNU AGPL-3.0.
"""Unified Strict-OOP Figure Engine for psychai & PsychAI Research Assistant.

Single Source of Truth for saving ALL static publication-ready figures:
  1. Consistent 240-300 DPI white-background PNG export with active-language localization.
  2. Native Python Plotly (`plotly.graph_objects`) interactive figure export
     (`<stem>.plotly.json`) for real zoom, pan, hover tooltips, and legend filtering
     rendered offline via the bundled local `plotly.min.js` (zero external CDN).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.patches import Rectangle
import numpy as np


def _to_plotly_html(text: str) -> str:
    """Convert Matplotlib math/superscripts ($R^2$, ^2, ²) into clean Plotly HTML."""
    import re as _re
    if not text:
        return ""
    s = str(text)
    # Strip surrounding $...$ math delimiters used by Matplotlib mathtext
    s = _re.sub(r"\$([^$]+)\$", r"\1", s)
    s = s.replace("\\Delta", "Δ").replace("\\eta", "η").replace("\\beta", "β").replace("\\alpha", "α").replace("\\theta", "θ").replace("\\sigma", "σ").replace("\\rho", "ρ")
    s = _re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", s)
    s = _re.sub(r"\^([0-9A-Za-z+\-]+)", r"<sup>\1</sup>", s)
    s = _re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", s)
    s = s.replace("²", "<sup>2</sup>").replace("³", "<sup>3</sup>")
    return s


def _rgba_to_css(color: Any, default: str = "#2563eb") -> str:
    try:
        r, g, b, a = mcolors.to_rgba(color)
        if a >= 0.99:
            return f"rgb({int(r*255)},{int(g*255)},{int(b*255)})"
        return f"rgba({int(r*255)},{int(g*255)},{int(b*255)},{a:.2f})"
    except Exception:
        return default


def _nearest_tick_label(val: float, ticks: List[Tuple[float, str]]) -> str:
    if not ticks:
        return f"{val:.3g}"
    best_lbl, best_d = "", float("inf")
    for pos, lbl in ticks:
        d = abs(pos - val)
        if d < best_d:
            best_d, best_lbl = d, lbl
    return best_lbl if (best_lbl and best_d <= 0.65) else f"{val:.3g}"


class PsychAIFigureEngine:
    """Unified publication-grade figure exporter with native Plotly interactive companion."""

    DEFAULT_DPI = 240
    PAD_INCHES = 0.1

    @classmethod
    def plotly_sidecar_path(cls, png_path: Path) -> Path:
        return Path(png_path).with_suffix(".plotly.json")

    @classmethod
    def _localize_figure_texts(cls, fig: plt.Figure, lang: str) -> None:
        """Localize all Matplotlib figure titles, axis labels, ticks, legends & annotations,
        and enforce the active CJK-capable sans-serif font on all existing text artists.
        """
        from psychai.i18n import configure_matplotlib_for_lang, localize_output_text, normalize_lang
        code = normalize_lang(lang)
        configure_matplotlib_for_lang(code)
        cjk_fam = plt.rcParams.get("font.sans-serif", ["Noto Sans CJK JP", "SimHei", "DejaVu Sans"])

        def _fix_text_obj(t_obj: Any) -> None:
            if t_obj is None:
                return
            try:
                t_obj.set_fontfamily(cjk_fam)
                if code != "zh-TW":
                    s = t_obj.get_text()
                    if s:
                        t_obj.set_text(localize_output_text(s, code))
            except Exception:
                pass

        _fix_text_obj(getattr(fig, "_suptitle", None))
        for ax in fig.get_axes():
            for loc in ("center", "left", "right"):
                t = ax.get_title(loc=loc)
                if t:
                    ax.set_title(localize_output_text(t, code) if code != "zh-TW" else t, loc=loc, fontfamily=cjk_fam)
            if ax.get_xlabel():
                ax.set_xlabel(localize_output_text(ax.get_xlabel(), code) if code != "zh-TW" else ax.get_xlabel(), fontfamily=cjk_fam)
            if ax.get_ylabel():
                ax.set_ylabel(localize_output_text(ax.get_ylabel(), code) if code != "zh-TW" else ax.get_ylabel(), fontfamily=cjk_fam)
            for txt in ax.texts:
                _fix_text_obj(txt)
            leg = ax.get_legend()
            if leg is not None:
                for lt in leg.get_texts():
                    _fix_text_obj(lt)
                _fix_text_obj(leg.get_title())
            for lbl in ax.get_xticklabels():
                _fix_text_obj(lbl)
            for lbl in ax.get_yticklabels():
                _fix_text_obj(lbl)

    @classmethod
    def to_plotly_json(cls, fig: plt.Figure) -> Optional[Dict[str, Any]]:
        """Convert a Matplotlib Figure into a genuine Plotly JSON spec ({data, layout}).

        Returns None for raster-photo/RGB-image figures or unsupported custom drawings so
        they render cleanly as standard high-DPI PNGs.
        """
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig.canvas.draw()
        # Collect real data axes (skip tiny colorbar axes)
        data_axes = []
        for ax in fig.get_axes():
            pos = ax.get_position()
            if pos.width < 0.08 or pos.height < 0.08:
                continue
            # Skip RGB photo/video frame axes (ndim == 3)
            has_rgb_img = False
            for im in ax.images:
                arr = im.get_array()
                if arr is not None and np.asarray(arr).ndim == 3:
                    has_rgb_img = True
                    break
            if has_rgb_img:
                return None
            data_axes.append(ax)

        if not data_axes or len(data_axes) > 6:
            return None

        # Sort axes top-to-bottom, left-to-right to determine subplot grid
        data_axes.sort(key=lambda a: (-round(a.get_position().y0, 2), round(a.get_position().x0, 2)))
        y_rows = sorted({round(a.get_position().y0, 1) for a in data_axes}, reverse=True)
        nrows = max(1, len(y_rows))
        ncols = max(1, math.ceil(len(data_axes) / nrows))

        subplot_titles = []
        for ax in data_axes:
            raw_t = (ax.get_title() or ax.get_title(loc="left") or "").strip()
            if ncols > 1 and len(raw_t) > 36:
                raw_t = raw_t[:34].rstrip() + "…"
            subplot_titles.append(_to_plotly_html(raw_t))
        specs = []
        has_any_3d = False
        for ri in range(nrows):
            row_specs = []
            for ci in range(ncols):
                pos_idx = ri * ncols + ci
                if pos_idx < len(data_axes) and getattr(data_axes[pos_idx], "name", "") == "3d":
                    row_specs.append({"type": "scene"})
                    has_any_3d = True
                else:
                    row_specs.append({"type": "xy"})
            specs.append(row_specs)

        pfig = make_subplots(
            rows=nrows,
            cols=ncols,
            specs=specs,
            subplot_titles=subplot_titles if any(subplot_titles) else None,
            horizontal_spacing=0.14 if (ncols > 1 and has_any_3d) else (0.26 if ncols > 1 else 0.05),
            vertical_spacing=0.20 if nrows > 1 else 0.08,
        )

        total_traces = 0
        prev_yticks: List[Tuple[float, str]] = []
        scene_counter = 0
        for idx, ax in enumerate(data_axes):
            r = (idx // ncols) + 1
            c = (idx % ncols) + 1
            is_3d_ax = getattr(ax, "name", "") == "3d"
            xlabel = (ax.get_xlabel() or "").strip()
            ylabel = (ax.get_ylabel() or "").strip()
            zlabel = (ax.get_zlabel() or "").strip() if is_3d_ax and hasattr(ax, "get_zlabel") else ""

            if is_3d_ax:
                scene_counter += 1
                ax_traces_3d = 0
                total_3d_pts = sum(
                    len(getattr(c_obj, "_offsets3d", ([], [], []))[0])
                    for c_obj in ax.collections
                    if getattr(c_obj, "_offsets3d", None) is not None
                )
                marker_sz_3d = 3.2 if total_3d_pts > 600 else (4.0 if total_3d_pts > 200 else 5.2)
                marker_op_3d = 0.82 if total_3d_pts > 600 else (0.86 if total_3d_pts > 200 else 0.90)
                for col in ax.collections:
                    off3 = getattr(col, "_offsets3d", None)
                    if off3 is None or len(off3) != 3:
                        continue
                    x3, y3, z3 = off3
                    xs, ys, zs = [], [], []
                    for xv, yv, zv in zip(x3, y3, z3):
                        xf, yf, zf = float(xv), float(yv), float(zv)
                        if math.isfinite(xf) and math.isfinite(yf) and math.isfinite(zf):
                            xs.append(round(xf, 4))
                            ys.append(round(yf, 4))
                            zs.append(round(zf, 4))
                    if not xs:
                        continue
                    lbl = str(col.get_label() or "")
                    ser = "" if lbl.startswith("_") else lbl
                    fc = col.get_facecolor()
                    if fc is not None and len(fc) > 0:
                        mcol = _rgba_to_css(fc[0])
                    else:
                        mcol = "#2563eb"
                    ser_html = _to_plotly_html(ser)
                    pfig.add_trace(
                        go.Scatter3d(
                            x=xs, y=ys, z=zs,
                            mode="markers",
                            name=ser_html or "Points",
                            legendgroup=ser_html or None,
                            marker=dict(size=marker_sz_3d, color=mcol, opacity=marker_op_3d, line=dict(width=0)),
                            showlegend=bool(ser) and not (ncols > 1 and total_traces > 0),
                            hovertemplate=(
                                f"<b>{ser_html or 'Point'}</b><br>"
                                f"{_to_plotly_html(xlabel or 'X')}: %{{x}}<br>"
                                f"{_to_plotly_html(ylabel or 'Y')}: %{{y}}<br>"
                                f"{_to_plotly_html(zlabel or 'Z')}: %{{z}}<extra></extra>"
                            ),
                        ),
                        row=r, col=c,
                    )
                    ax_traces_3d += 1
                scene_key = "scene" if scene_counter == 1 else f"scene{scene_counter}"
                axis_style_3d = dict(
                    showbackground=True,
                    backgroundcolor="rgba(241,245,249,0.55)",
                    gridcolor="#cbd5e1",
                    zerolinecolor="#94a3b8",
                )
                pfig.update_layout(**{
                    scene_key: dict(
                        xaxis=dict(title=_to_plotly_html(xlabel or "Dim 1"), **axis_style_3d),
                        yaxis=dict(title=_to_plotly_html(ylabel or "Dim 2"), **axis_style_3d),
                        zaxis=dict(title=_to_plotly_html(zlabel or "Dim 3"), **axis_style_3d),
                        aspectmode="cube",
                        camera=dict(eye=dict(x=1.65, y=1.65, z=1.25)),
                    )
                })
                total_traces += ax_traces_3d
                continue

            xticks: List[Tuple[float, str]] = []
            try:
                for pos_v, lbl_obj in zip(ax.get_xticks(), ax.get_xticklabels()):
                    lbl = lbl_obj.get_text().strip()
                    if lbl:
                        xticks.append((float(pos_v), lbl))
            except Exception:
                pass
            yticks: List[Tuple[float, str]] = []
            try:
                for pos_v, lbl_obj in zip(ax.get_yticks(), ax.get_yticklabels()):
                    lbl = lbl_obj.get_text().strip()
                    if lbl:
                        yticks.append((float(pos_v), lbl))
            except Exception:
                pass

            ax_traces = 0

            # 1. 2D Heatmaps / Correlation / Confusion Matrices (AxesImage)
            for im in ax.images:
                arr = im.get_array()
                if arr is None:
                    continue
                z = np.asarray(arr, dtype=float)
                if z.ndim != 2 or z.shape[0] < 2 or z.shape[1] < 2 or z.size > 1600:
                    continue
                x_labels = [_nearest_tick_label(float(j), xticks) for j in range(z.shape[1])]
                y_labels = [_nearest_tick_label(float(i), yticks) for i in range(z.shape[0])]
                z_clean = [[round(float(v), 3) if np.isfinite(v) else None for v in row] for row in z]
                text_vals = [[f"{v:.2f}" if v is not None else "" for v in row] for row in z_clean]
                pfig.add_trace(
                    go.Heatmap(
                        z=z_clean,
                        x=x_labels,
                        y=y_labels,
                        text=text_vals if z.size <= 144 else None,
                        texttemplate="%{text}" if z.size <= 144 else None,
                        colorscale="RdBu_r" if (np.nanmin(z) < 0) else "Blues",
                        colorbar=dict(thickness=14, len=0.88, xpad=8),
                        hovertemplate="Row: %{y}<br>Col: %{x}<br>Value: %{z}<extra></extra>",
                    ),
                    row=r, col=c,
                )
                if z.shape[0] == z.shape[1]:
                    x_anchor = "x" if idx == 0 else f"x{idx + 1}"
                    pfig.update_yaxes(autorange="reversed", scaleanchor=x_anchor, scaleratio=1, constrain="domain", row=r, col=c)
                    pfig.update_xaxes(constrain="domain", row=r, col=c)
                else:
                    pfig.update_yaxes(autorange="reversed", row=r, col=c)
                ax_traces += 1

            # 2. Bar Charts & Continuous Histograms (Rectangle patches)
            # Keep zero-value bars (e.g. barh with width=0, height=0.8) so zero categories are never dropped
            rects = [
                p for p in ax.patches
                if isinstance(p, Rectangle) and p is not ax.patch
                and (abs(float(p.get_width())) > 1e-9 or abs(float(p.get_height())) > 1e-9)
            ]
            if rects and ax_traces == 0:
                horiz_votes = sum(
                    1 for p in rects
                    if (abs(float(p.get_x())) < 1e-6 or abs(float(p.get_x()) + float(p.get_width())) < 1e-6)
                    and abs(float(p.get_y())) > 1e-6
                )
                vert_votes = sum(
                    1 for p in rects
                    if (abs(float(p.get_y())) < 1e-6 or abs(float(p.get_y()) + float(p.get_height())) < 1e-6)
                    and abs(float(p.get_x())) > 1e-6
                )
                if horiz_votes == vert_votes:
                    horiz_votes = sum(
                        1 for p in rects
                        if abs(float(p.get_x())) < 1e-6 and len(yticks) >= 2 and abs(float(p.get_height())) <= 0.95
                    )
                    is_horiz = horiz_votes >= max(1, len(rects) // 2)
                else:
                    is_horiz = horiz_votes > vert_votes
                effective_yticks = yticks if yticks else (prev_yticks if (is_horiz and c > 1) else [])
                hide_shared_y_ticks = bool(is_horiz and (not yticks) and effective_yticks and c > 1)

                # Detect continuous numeric histogram (numeric xticks + multiple bars)
                def _is_numeric_ticks(tks: List[Tuple[float, str]]) -> bool:
                    if not tks:
                        return True
                    ok_n = 0
                    for _, l in tks:
                        try:
                            float(l.replace("−", "-"))
                            ok_n += 1
                        except Exception:
                            pass
                    return ok_n >= max(1, int(len(tks) * 0.8))

                is_numeric_x_hist = (not is_horiz) and len(rects) >= 6 and _is_numeric_ticks(xticks)

                grouped: Dict[str, List[Rectangle]] = {}
                for p in rects:
                    lbl = str(p.get_label() or "")
                    ser = "" if lbl.startswith("_") else lbl
                    grouped.setdefault(ser, []).append(p)
                for ser, plist in grouped.items():
                    cats, vals, widths, cols = [], [], [], []
                    for p in plist:
                        bx, by = float(p.get_x()), float(p.get_y())
                        w, h = float(p.get_width()), float(p.get_height())
                        if is_horiz:
                            cats.append(_to_plotly_html(_nearest_tick_label(by + h / 2.0, effective_yticks)))
                            vals.append(round(bx + w, 4))
                            widths.append(None)
                        elif is_numeric_x_hist:
                            cats.append(round(bx + w / 2.0, 4))
                            vals.append(round(by + h, 4))
                            widths.append(round(abs(w) * 0.94, 5))
                        else:
                            cats.append(_to_plotly_html(_nearest_tick_label(bx + w / 2.0, xticks)))
                            vals.append(round(by + h, 4))
                            widths.append(None)
                        cols.append(_rgba_to_css(p.get_facecolor()))
                    # Apply clean multi-color palette for uniform single-series bars,
                    # or vivid density gradient for continuous histograms
                    if len(grouped) == 1 and len(set(cols)) == 1 and len(cols) >= 2:
                        if is_numeric_x_hist:
                            vmax = max(vals) if vals else 1.0
                            cols = [
                                f"rgba({int(14 + 95*(v/max(vmax,1e-9)))},{int(165 - 115*(v/max(vmax,1e-9)))},{int(233 - 45*(v/max(vmax,1e-9)))},0.88)"
                                for v in vals
                            ]
                        elif len(cols) <= 24:
                            pal = ["#2563eb", "#0891b2", "#059669", "#7c3aed", "#d97706", "#dc2626", "#4f46e5", "#0d9488", "#db2777", "#65a30d", "#ea580c", "#6366f1"]
                            cols = [pal[i % len(pal)] for i in range(len(cols))]
                    if is_horiz:
                        max_lbl = 24 if ncols > 1 else 36
                        short_cats: List[str] = []
                        seen_cats: Dict[str, int] = {}
                        for c_str in cats:
                            if len(c_str) > max_lbl:
                                # Middle-ellipsis keeps both prefix and distinguishing suffix (e.g. percentile50 vs percentile80)
                                head_n = max(8, (max_lbl - 1) // 2 - 2)
                                tail_n = max(8, max_lbl - 1 - head_n)
                                disp = f"{c_str[:head_n]}…{c_str[-tail_n:]}"
                            else:
                                disp = c_str
                            if disp in seen_cats:
                                seen_cats[disp] += 1
                                disp = f"{disp} ({seen_cats[disp]})"
                            else:
                                seen_cats[disp] = 1
                            short_cats.append(disp)
                        pfig.add_trace(
                            go.Bar(
                                y=short_cats, x=vals, orientation="h",
                                customdata=cats,
                                name=_to_plotly_html(ser or (xlabel or "Value")),
                                marker_color=cols,
                                showlegend=bool(ser),
                                hovertemplate="%{customdata}<br>" + _to_plotly_html(xlabel or "Value") + ": %{x}<extra></extra>",
                            ),
                            row=r, col=c,
                        )
                        if hide_shared_y_ticks:
                            pfig.update_yaxes(showticklabels=False, row=r, col=c)
                    elif is_numeric_x_hist:
                        pfig.add_trace(
                            go.Bar(
                                x=cats, y=vals, width=widths,
                                name=_to_plotly_html(ser or (ylabel or "Count")),
                                marker=dict(color=cols, line=dict(color="#ffffff", width=0.8)),
                                showlegend=bool(ser),
                                hovertemplate=(_to_plotly_html(xlabel or "X") + ": %{x}<br>" + _to_plotly_html(ylabel or "Count") + ": %{y}<extra></extra>"),
                            ),
                            row=r, col=c,
                        )
                        if hide_shared_y_ticks:
                            pfig.update_yaxes(showticklabels=False, row=r, col=c)
                    else:
                        pfig.add_trace(
                            go.Bar(
                                x=cats, y=vals,
                                name=_to_plotly_html(ser or (ylabel or "Value")),
                                marker_color=cols,
                                showlegend=bool(ser),
                                hovertemplate="%{x}<br>" + _to_plotly_html(ylabel or "Value") + ": %{y}<extra></extra>",
                            ),
                            row=r, col=c,
                        )
                        if hide_shared_y_ticks:
                            pfig.update_yaxes(showticklabels=False, row=r, col=c)
                    ax_traces += 1

            # 3. Scatter Plots (PathCollection)
            for col in ax.collections:
                if not isinstance(col, PathCollection):
                    continue
                offsets = col.get_offsets()
                if offsets is None or len(offsets) == 0:
                    continue
                lbl = str(col.get_label() or "")
                ser = "" if lbl.startswith("_") else lbl
                xs = [round(float(pt[0]), 4) for pt in offsets if math.isfinite(float(pt[0])) and math.isfinite(float(pt[1]))]
                ys = [round(float(pt[1]), 4) for pt in offsets if math.isfinite(float(pt[0])) and math.isfinite(float(pt[1]))]
                if not xs:
                    continue
                fc = col.get_facecolor()
                if fc is not None and len(fc) == len(offsets):
                    marker_colors = [_rgba_to_css(fc[i]) for i in range(len(offsets)) if math.isfinite(float(offsets[i][0])) and math.isfinite(float(offsets[i][1]))]
                elif fc is not None and len(fc) > 0:
                    marker_colors = _rgba_to_css(fc[0])
                else:
                    marker_colors = "#2563eb"
                ser_html = _to_plotly_html(ser)
                n_pts_2d = len(xs)
                m_sz_2d = 5.5 if n_pts_2d > 250 else 7.5
                m_line_2d = dict(width=0.25, color="rgba(255,255,255,0.6)") if n_pts_2d > 250 else dict(width=0.5, color="#ffffff")
                pfig.add_trace(
                    go.Scatter(
                        x=xs, y=ys, mode="markers",
                        name=ser_html or "Points",
                        legendgroup=ser_html or None,
                        marker=dict(size=m_sz_2d, color=marker_colors, opacity=0.86, line=m_line_2d),
                        showlegend=bool(ser),
                    ),
                    row=r, col=c,
                )
                ax_traces += 1

            # 4. Line Plots (Line2D)
            for line in ax.lines:
                xdata = line.get_xdata(orig=False)
                ydata = line.get_ydata(orig=False)
                if xdata is None or ydata is None or len(xdata) < 2:
                    continue
                lbl = str(line.get_label() or "")
                ser = "" if lbl.startswith("_") else lbl
                if len(xdata) == 2 and not ser:
                    continue
                try:
                    xs_num = [float(v) for v in xdata]
                    ys_num = [float(v) for v in ydata]
                except Exception:
                    continue
                # Handle axvline (vertical reference lines where ydata is [0, 1] in blended axes coords)
                if len(xs_num) == 2 and abs(xs_num[0] - xs_num[1]) < 1e-9 and ys_num == [0.0, 1.0]:
                    ylo, yhi = ax.get_ylim()
                    xs_use = [round(xs_num[0], 4), round(xs_num[0], 4)]
                    ys_use = [round(float(ylo), 4), round(float(yhi), 4)]
                else:
                    step = max(1, len(xs_num) // 300)
                    raw_xs = [xs_num[i] for i in range(0, len(xs_num), step) if math.isfinite(xs_num[i]) and math.isfinite(ys_num[i])]
                    ys_use = [round(ys_num[i], 4) for i in range(0, len(xs_num), step) if math.isfinite(xs_num[i]) and math.isfinite(ys_num[i])]
                    # If this axis uses categorical string xticks (e.g., PC1, PC2, PC3), align line x to same category labels
                    has_cat_xticks = bool(xticks) and not all(
                        (lambda s: s.replace(".", "", 1).replace("-", "", 1).replace("−", "", 1).isdigit())(l)
                        for _, l in xticks
                    )
                    if has_cat_xticks and len(raw_xs) <= 25:
                        xs_use = [_to_plotly_html(_nearest_tick_label(xv, xticks)) for xv in raw_xs]
                    else:
                        xs_use = [round(xv, 4) for xv in raw_xs]
                if len(xs_use) < 2:
                    continue
                ls = line.get_linestyle()
                dash = "dash" if ls in ("--", "-.") else ("dot" if ls == ":" else "solid")
                has_marker = line.get_marker() not in (None, "", "None", " ")
                pfig.add_trace(
                    go.Scatter(
                        x=xs_use, y=ys_use,
                        mode="lines+markers" if has_marker else "lines",
                        name=ser or "Series",
                        line=dict(color=_rgba_to_css(line.get_color()), width=max(1.5, float(line.get_linewidth() or 2.0)), dash=dash),
                        showlegend=bool(ser),
                    ),
                    row=r, col=c,
                )
                ax_traces += 1

            # If an axis is a custom vector diagram (e.g., mediation path diagram with boxes/arrows/text
            # and ax.axis("off")) that produced zero Plotly traces, fall back to crisp high-DPI PNG
            # rather than rendering an empty subplot.
            if ax_traces == 0:
                has_custom_diagram = (
                    (not getattr(ax, "axison", True))
                    or len(ax.texts) >= 2
                    or any(not isinstance(p, Rectangle) for p in ax.patches)
                )
                if has_custom_diagram:
                    return None

            if xlabel:
                pfig.update_xaxes(title_text=_to_plotly_html(xlabel), title_standoff=8, automargin=True, row=r, col=c)
            else:
                pfig.update_xaxes(automargin=True, row=r, col=c)
            if ylabel:
                pfig.update_yaxes(title_text=_to_plotly_html(ylabel), title_standoff=8, automargin=True, row=r, col=c)
            else:
                pfig.update_yaxes(automargin=True, row=r, col=c)
            total_traces += ax_traces
            if yticks:
                prev_yticks = yticks

        if total_traces == 0:
            return None

        if ncols > 1 and any(subplot_titles):
            pfig.update_annotations(font_size=12)

        w_in, h_in = fig.get_size_inches()
        height_px = max(300, min(520, int(h_in * 82)))
        if has_any_3d:
            height_px = max(410, height_px)
        width_px: Optional[int] = None
        margin_dict = dict(l=55, r=24, t=54 if (any(subplot_titles) or getattr(fig, "_suptitle", None) is not None) else 32, b=78)
        # Keep square heatmaps / confusion / correlation matrices compact & strictly 1:1 square
        is_single_matrix = (
            len(data_axes) == 1
            and len(pfig.data) == 1
            and getattr(pfig.data[0], "type", "") == "heatmap"
        )
        if is_single_matrix:
            z_mat = pfig.data[0].z
            n_rows = len(z_mat) if z_mat is not None else 4
            n_cols = len(z_mat[0]) if (z_mat is not None and n_rows > 0 and z_mat[0] is not None) else n_rows
            if n_rows == n_cols:
                cell_px = max(34, min(56, int(260 / max(n_rows, 2))))
                plot_side = max(190, min(320, n_rows * cell_px))
                x_lbls = list(pfig.data[0].x or [])
                y_lbls = list(pfig.data[0].y or [])
                max_y_len = max((len(str(v)) for v in y_lbls), default=6)
                max_x_len = max((len(str(v)) for v in x_lbls), default=6)
                m_left = max(62, min(145, max_y_len * 7 + 18))
                m_bottom = max(58, min(115, max_x_len * 5 + 24))
                m_top = 56
                m_right = 76
                height_px = plot_side + m_top + m_bottom
                width_px = plot_side + m_left + m_right
                margin_dict = dict(l=m_left, r=m_right, t=m_top, b=m_bottom)
                pfig.update_xaxes(constrain="domain", row=1, col=1)
                pfig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, constrain="domain", row=1, col=1)

        suptitle = _to_plotly_html(fig._suptitle.get_text().strip()) if getattr(fig, "_suptitle", None) is not None else ""
        layout_kwargs: Dict[str, Any] = dict(
            template="plotly_white",
            height=height_px,
            title=dict(text=suptitle, x=0.02, font=dict(size=14)) if suptitle else None,
            margin=margin_dict,
            hovermode="closest",
            font=dict(family="Noto Sans CJK SC, Noto Sans CJK TC, Microsoft YaHei, DejaVu Sans, sans-serif", size=12),
            legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5),
        )
        if width_px is not None:
            layout_kwargs["width"] = width_px
        pfig.update_layout(**layout_kwargs)
        return json.loads(pfig.to_json())

    @classmethod
    def save_figure(
        cls,
        fig: plt.Figure,
        path: Path,
        *,
        dpi: int = DEFAULT_DPI,
        pad_inches: float = PAD_INCHES,
        interactive: bool = True,
        close: bool = True,
        lang: Optional[str] = None,
    ) -> Path:
        """Save a Matplotlib figure as a high-DPI PNG + native Plotly JSON companion."""
        from psychai.i18n import get_active_lang
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        is_static_png = out_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")

        active_lang = lang or get_active_lang()
        try:
            cls._localize_figure_texts(fig, active_lang)
        except Exception:
            pass

        plotly_spec: Optional[Dict[str, Any]] = None
        if interactive and is_static_png:
            try:
                plotly_spec = cls.to_plotly_json(fig)
            except Exception:
                plotly_spec = None

        fig.savefig(
            str(out_path),
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=pad_inches,
            facecolor="white",
        )
        sidecar = cls.plotly_sidecar_path(out_path)
        if plotly_spec is not None:
            try:
                sidecar.write_text(
                    json.dumps(plotly_spec, ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8",
                )
            except Exception:
                pass
        else:
            try:
                if sidecar.exists():
                    sidecar.unlink()
            except Exception:
                pass
        if close:
            plt.close(fig)
        return out_path

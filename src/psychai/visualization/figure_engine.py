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

        subplot_titles = [
            (ax.get_title() or ax.get_title(loc="left") or "").strip()
            for ax in data_axes
        ]
        pfig = make_subplots(
            rows=nrows,
            cols=ncols,
            subplot_titles=subplot_titles if any(subplot_titles) else None,
            horizontal_spacing=0.12 if ncols > 1 else 0.05,
            vertical_spacing=0.18 if nrows > 1 else 0.08,
        )

        total_traces = 0
        for idx, ax in enumerate(data_axes):
            r = (idx // ncols) + 1
            c = (idx % ncols) + 1
            xlabel = (ax.get_xlabel() or "").strip()
            ylabel = (ax.get_ylabel() or "").strip()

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
                        hovertemplate="Row: %{y}<br>Col: %{x}<br>Value: %{z}<extra></extra>",
                    ),
                    row=r, col=c,
                )
                pfig.update_yaxes(autorange="reversed", row=r, col=c)
                ax_traces += 1

            # 2. Bar Charts (Rectangle patches)
            rects = [
                p for p in ax.patches
                if isinstance(p, Rectangle) and p is not ax.patch
                and abs(float(p.get_width())) > 1e-9 and abs(float(p.get_height())) > 1e-9
            ]
            if rects and ax_traces == 0:
                # Detect horizontal vs vertical bars
                horiz_votes = sum(
                    1 for p in rects
                    if abs(float(p.get_x())) < 1e-6 and len(yticks) >= 2 and abs(float(p.get_height())) <= 0.95
                )
                is_horiz = horiz_votes >= max(1, len(rects) // 2)
                # Group bars by legend series label (or single series)
                grouped: Dict[str, List[Rectangle]] = {}
                for p in rects:
                    lbl = str(p.get_label() or "")
                    ser = "" if lbl.startswith("_") else lbl
                    grouped.setdefault(ser, []).append(p)
                for ser, plist in grouped.items():
                    cats, vals, cols = [], [], []
                    for p in plist:
                        bx, by = float(p.get_x()), float(p.get_y())
                        w, h = float(p.get_width()), float(p.get_height())
                        if is_horiz:
                            cats.append(_nearest_tick_label(by + h / 2.0, yticks))
                            vals.append(round(bx + w, 4))
                        else:
                            cats.append(_nearest_tick_label(bx + w / 2.0, xticks))
                            vals.append(round(by + h, 4))
                        cols.append(_rgba_to_css(p.get_facecolor()))
                    if is_horiz:
                        pfig.add_trace(
                            go.Bar(
                                y=cats, x=vals, orientation="h",
                                name=ser or (xlabel or "Value"),
                                marker_color=cols,
                                showlegend=bool(ser),
                                hovertemplate="%{y}<br>" + (xlabel or "Value") + ": %{x}<extra></extra>",
                            ),
                            row=r, col=c,
                        )
                    else:
                        pfig.add_trace(
                            go.Bar(
                                x=cats, y=vals,
                                name=ser or (ylabel or "Value"),
                                marker_color=cols,
                                showlegend=bool(ser),
                                hovertemplate="%{x}<br>" + (ylabel or "Value") + ": %{y}<extra></extra>",
                            ),
                            row=r, col=c,
                        )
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
                css_c = _rgba_to_css(fc[0]) if (fc is not None and len(fc) > 0) else "#2563eb"
                pfig.add_trace(
                    go.Scatter(
                        x=xs, y=ys, mode="markers",
                        name=ser or "Points",
                        marker=dict(size=8, color=css_c, line=dict(width=0.6, color="#ffffff")),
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
                step = max(1, len(xs_num) // 300)
                xs_use = [round(xs_num[i], 4) for i in range(0, len(xs_num), step) if math.isfinite(xs_num[i]) and math.isfinite(ys_num[i])]
                ys_use = [round(ys_num[i], 4) for i in range(0, len(xs_num), step) if math.isfinite(xs_num[i]) and math.isfinite(ys_num[i])]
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

            if xlabel:
                pfig.update_xaxes(title_text=xlabel, row=r, col=c)
            if ylabel:
                pfig.update_yaxes(title_text=ylabel, row=r, col=c)
            total_traces += ax_traces

        if total_traces == 0:
            return None

        w_in, h_in = fig.get_size_inches()
        height_px = max(320, min(580, int(h_in * 88)))
        suptitle = fig._suptitle.get_text().strip() if getattr(fig, "_suptitle", None) is not None else ""
        pfig.update_layout(
            template="plotly_white",
            height=height_px,
            title=dict(text=suptitle, x=0.02, font=dict(size=14)) if suptitle else None,
            margin=dict(l=55, r=24, t=48 if (suptitle or any(subplot_titles)) else 24, b=52),
            hovermode="closest",
            font=dict(family="Noto Sans CJK SC, Noto Sans CJK TC, Microsoft YaHei, DejaVu Sans, sans-serif", size=12),
            legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="left", x=0),
        )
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
        if plotly_spec is not None:
            try:
                cls.plotly_sidecar_path(out_path).write_text(
                    json.dumps(plotly_spec, ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8",
                )
            except Exception:
                pass
        if close:
            plt.close(fig)
        return out_path

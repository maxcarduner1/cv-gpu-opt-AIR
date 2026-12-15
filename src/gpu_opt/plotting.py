"""Matplotlib figures used by the notebooks, plus a layout self-check.

Conventions (applied everywhere so each chart renders exactly once and stays readable):

* Figures use ``layout="constrained"`` and put legends *outside* the plotting area with
  ``fig.legend(loc="outside ...")``, which reserves space so a legend can never cover data,
  tick labels or axis labels.
* Notebooks call :func:`show`, which displays the figure once and then closes it. Without the
  close, the notebook's inline backend renders the still-open figure a second time at the end
  of the cell.
* :func:`layout_problems` renders the figure off-screen and reports any legend that intersects
  an axes area or a text label (axis labels, tick labels, titles). Notebooks print the result
  and the unit tests assert it is empty.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

STEP_PHASES = ("gap", "h2d", "forward", "backward", "optimizer")


def _plt():
    import matplotlib.pyplot as plt

    return plt


def show(fig, display_fn: Callable[[Any], Any] | None = None) -> None:
    """Display ``fig`` exactly once, then close it so the inline backend doesn't re-render it."""
    plt = _plt()
    if display_fn is not None:
        display_fn(fig)
    plt.close(fig)


def step_breakdown_figure(phase_ms: Mapping[str, float], title: str, phases: Sequence[str] = STEP_PHASES):
    """Single stacked horizontal bar: GPU-side ms per step for each phase, legend below the axis label."""
    plt = _plt()
    vals = [float(phase_ms.get(p) or 0.0) for p in phases]
    fig, ax = plt.subplots(figsize=(9, 2.6), layout="constrained")
    left = 0.0
    for p, v in zip(phases, vals, strict=True):
        ax.barh([0], [v], left=left, label=f"{p} {v:.1f} ms")
        left += v
    ax.set_yticks([])
    ax.set_xlim(0, max(left, 1e-9) * 1.02)
    ax.set_xlabel("ms per step (GPU timeline)")
    ax.set_title(title)
    fig.legend(loc="outside lower center", ncol=3, frameon=False)
    return fig


def ladder_figure(names: Sequence[str], throughput: Sequence[float], mfu: Sequence[float],
                  phase_fracs: Mapping[str, Sequence[float]]):
    """Three panels: throughput, MFU (%), and stacked GPU step-time share (%) per ladder rung."""
    plt = _plt()
    names = list(names)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    axes[0].bar(names, list(throughput), color="#1b3139")
    axes[0].set_title("Throughput (img/s)")
    axes[1].bar(names, [100.0 * float(m or 0.0) for m in mfu], color="#ff3621")
    axes[1].set_title("MFU (% of dense peak for precision)")
    bottom = [0.0] * len(names)
    for phase, fracs in phase_fracs.items():
        v = [100.0 * float(f or 0.0) for f in fracs]
        axes[2].bar(names, v, bottom=bottom, label=phase)
        bottom = [b + x for b, x in zip(bottom, v, strict=True)]
    axes[2].set_title("GPU step-time share (%)")
    axes[2].set_ylim(0, 105)
    for ax in axes:
        ax.tick_params(axis="x", rotation=45)
        for lbl in ax.get_xticklabels():
            lbl.set_horizontalalignment("right")
            lbl.set_rotation_mode("anchor")
    fig.legend(*axes[2].get_legend_handles_labels(), loc="outside right upper", title="phase", frameon=False)
    return fig


def inference_figure(series: Iterable[tuple[str, Sequence[float], Sequence[float], Sequence[float]]]):
    """Throughput vs batch and p99 latency vs batch; ``series`` = (label, batch, img_s, p99_ms)."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), layout="constrained")
    for label, batch, tp, p99 in series:
        axes[0].plot(list(batch), list(tp), marker="o", label=label)
        axes[1].plot(list(batch), list(p99), marker="o", label=label)
    axes[0].set(xscale="log", title="Throughput vs batch", xlabel="batch", ylabel="img/s")
    axes[1].set(xscale="log", yscale="log", title="p99 latency vs batch", xlabel="batch", ylabel="ms")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right upper", frameon=False, fontsize=9)
    return fig


def layout_problems(fig) -> list[str]:
    """Render ``fig`` off-screen; return descriptions of legends overlapping axes or text labels."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    if not isinstance(fig.canvas, FigureCanvasAgg):
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    texts: list[tuple[str, Any]] = []
    for i, ax in enumerate(fig.axes):
        texts.append((f"axes[{i}] plot area", ax.get_window_extent(renderer)))
        for kind, artist in (("xlabel", ax.xaxis.label), ("ylabel", ax.yaxis.label), ("title", ax.title)):
            if artist.get_text():
                texts.append((f"axes[{i}] {kind} {artist.get_text()!r}", artist.get_window_extent(renderer)))
        for axis_i, ticks in ((0, ax.get_xticklabels()), (1, ax.get_yticklabels())):
            lo, hi = sorted(ax.get_xlim() if axis_i == 0 else ax.get_ylim())
            for t in ticks:
                pos = t.get_position()[axis_i]
                # tick locators (e.g. log scales) return labels outside the view limits that are never drawn
                in_view = lo - 1e-9 * max(abs(lo), abs(hi), 1.0) <= pos <= hi + 1e-9 * max(abs(lo), abs(hi), 1.0)
                if t.get_text() and t.get_visible() and in_view:
                    texts.append((f"axes[{i}] tick {t.get_text()!r}", t.get_window_extent(renderer)))
    problems = []
    for li, leg in enumerate(legends):
        lb = leg.get_window_extent(renderer)
        for name, bb in texts:
            if lb.overlaps(bb):
                problems.append(f"legend[{li}] overlaps {name}")
        for t in leg.get_texts():
            if t.get_window_extent(renderer).x1 > fig.bbox.x1 + 1 or t.get_window_extent(renderer).y0 < fig.bbox.y0 - 1:
                problems.append(f"legend[{li}] text {t.get_text()!r} is clipped by the figure edge")
    return problems


def data_loading_figure(names: Sequence[str], staging_s: Sequence[float], cold_img_s: Sequence[float],
                        steady_img_s: Sequence[float], gpu_util: Sequence[float], gap_frac: Sequence[float]):
    """Notebook 06: per input-pipeline variant -- throughput (cold epoch 1 vs steady 2..N), staging seconds,
    steady GPU utilization and GPU idle gap share. Missing values (skipped variants) plot as empty bars."""
    import math

    plt = _plt()

    def z(v):
        return [0.0 if v_ is None or (isinstance(v_, float) and math.isnan(v_)) else float(v_) for v_ in v]

    names = list(names)
    x = list(range(len(names)))
    w = 0.38
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), layout="constrained")
    ax = axes[0]
    ax.bar([i - w / 2 for i in x], z(cold_img_s), w, label="epoch 1 (cold) img/s", color="#9fb3bb")
    ax.bar([i + w / 2 for i in x], z(steady_img_s), w, label="epochs 2..N (steady) img/s", color="#1b3139")
    ax.set_title("Training throughput (img/s)")
    axes[1].bar(x, z(staging_s), 0.6, color="#ff3621", label="staging before epoch 1 (s)")
    axes[1].set_title("Staging time before training (s)")
    ax = axes[2]
    ax.bar([i - w / 2 for i in x], z(gpu_util), w, label="steady GPU util (%)", color="#00a972")
    ax.bar([i + w / 2 for i in x], [100.0 * v for v in z(gap_frac)], w, label="GPU idle gap (% of step)", color="#ffab00")
    ax.set_ylim(0, 105)
    ax.set_title("Steady state: GPU busy vs idle (%)")
    for a in axes:
        a.set_xticks(x, names)
        a.tick_params(axis="x", rotation=40)
        for lbl in a.get_xticklabels():
            lbl.set_horizontalalignment("right")
            lbl.set_rotation_mode("anchor")
    handles, labels = [], []
    for a in axes:
        h, lab = a.get_legend_handles_labels()
        handles += h
        labels += lab
    fig.legend(handles, labels, loc="outside right upper", frameon=False, fontsize=9)
    return fig


LITDATA_COLORS = {"C2_local_copy": "#1b3139", "B_ucvolumedataset": "#9fb3bb", "L1_litdata_volume": "#ff3621",
                  "L2_litdata_local": "#00a972", "L3_litdata_cache": "#ffab00"}


def litdata_figure(io_cold_img_s: Mapping[str, Mapping[float, float]], prep_s: Mapping[str, Mapping[float, float]],
                   train_names: Sequence[str], train_steady_img_s: Sequence[float], train_gpu_util: Sequence[float],
                   labels: Mapping[str, str] | None = None, gpu_img_s: float | None = None):
    """Notebook 07: (1) cold read throughput vs dataset size per input path (bytes only, log-log), (2) seconds before
    the first epoch can start (staging / optimize+upload) vs size, (3) ResNet-50 steady img/s and GPU util per path.
    ``io_cold_img_s`` / ``prep_s`` map variant -> {n_images: value}."""
    import math

    plt = _plt()
    labels = dict(labels or {})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), layout="constrained")

    def lines(ax, series, ylabel, title):
        for v, pts in series.items():
            xs = sorted(x for x in pts if pts[x] > 0)
            if xs:
                ax.plot(xs, [pts[x] for x in xs], marker="o", color=LITDATA_COLORS.get(v), label=labels.get(v, v))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("images per pass (log)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="major", alpha=0.3)

    lines(axes[0], io_cold_img_s, "img/s (log)", "Cold read throughput, bytes only")
    if gpu_img_s and math.isfinite(gpu_img_s):
        axes[0].axhline(gpu_img_s, color="#555555", ls="--", lw=1, label=f"ResNet-50 training rate ({gpu_img_s:,.0f} img/s)")
    lines(axes[1], {v: p for v, p in prep_s.items() if any(x > 0 for x in p.values())}, "seconds (log)",
          "Work before epoch 1 (stage / optimize+upload)")
    ax = axes[2]
    x = list(range(len(train_names)))
    w = 0.38

    def z(vals):
        return [0.0 if v is None or (isinstance(v, float) and math.isnan(v)) else float(v) for v in vals]

    ax.bar([i - w / 2 for i in x], z(train_steady_img_s), w, color="#1b3139", label="steady img/s (epochs 2..N)")
    ax2 = ax.twinx()
    ax2.bar([i + w / 2 for i in x], z(train_gpu_util), w, color="#00a972", label="steady GPU util (%)")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("GPU util (%)")
    ax.set_ylabel("img/s")
    ax.set_title("ResNet-50 training per input path")
    ax.set_xticks(x, list(train_names))
    ax.tick_params(axis="x", rotation=35)
    for lbl in ax.get_xticklabels():
        lbl.set_horizontalalignment("right")
        lbl.set_rotation_mode("anchor")
    handles, names = [], []
    for a in (axes[0], axes[1], ax, ax2):
        h, lab = a.get_legend_handles_labels()
        for hh, ll in zip(h, lab, strict=False):
            if ll not in names:
                handles.append(hh)
                names.append(ll)
    fig.legend(handles, names, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    return fig

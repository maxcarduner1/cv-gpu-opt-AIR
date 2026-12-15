"""Chart layout + single-render checks (headless Agg; no GPU)."""

import pathlib
import re

import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from gpu_opt import plotting  # noqa: E402

NOTEBOOKS = sorted((pathlib.Path(__file__).resolve().parents[1] / "src" / "notebooks").glob("*.py"))

# Values from a real baseline run (largest label: "gap 238.1 ms").
BASELINE_MS = {"gap": 238.1, "h2d": 7.8, "forward": 66.3, "backward": 118.0, "optimizer": 5.9}
RUNGS = ["r0_baseline", "r1_dataloader", "r2_amp_bf16", "r3_channels_last", "r4_big_batch", "r5_compile",
         "r6_fused_cudagraphs"]


@pytest.fixture(autouse=True)
def _close_all():
    yield
    plt.close("all")


def test_step_breakdown_no_overlap_and_labels_readable():
    fig = plotting.step_breakdown_figure(BASELINE_MS, "Baseline step breakdown — 147 img/s, MFU 10.2%")
    assert plotting.layout_problems(fig) == []
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert labels[0] == "gap 238.1 ms" and len(labels) == 5


def test_layout_check_detects_old_overlapping_layout():
    """The pre-fix layout (9x1.8, legend at bbox_to_anchor=(0.5, -0.45)) must be flagged."""
    fig, ax = plt.subplots(figsize=(9, 1.8))
    left = 0
    for p, v in BASELINE_MS.items():
        ax.barh([0], [v], left=left, label=f"{p} {v:.1f} ms")
        left += v
    ax.set_yticks([])
    ax.set_xlabel("ms per step (GPU timeline)")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.45), frameon=False)
    fig.tight_layout()
    problems = plotting.layout_problems(fig)
    assert any("xlabel" in p for p in problems), problems


def test_ladder_figure_no_overlap():
    fracs = {p: [0.2] * len(RUNGS) for p in plotting.STEP_PHASES}
    fig = plotting.ladder_figure(RUNGS, [146, 334, 557, 672, 719, 916, 922], [0.1, 0.23, 0.19, 0.23, 0.25, 0.32, 0.32], fracs)
    assert plotting.layout_problems(fig) == []


def test_inference_figure_no_overlap():
    series = [
        (name, [1, 4, 8, 16, 32, 128, 256], [100, 400, 800, 1600, 2000, 3000, 3600], [5, 6, 8, 12, 20, 40, 70])
        for name in ["backbone_bf16_cl", "backbone_bf16_cl_compile", "backbone_fp32", "tv_det_bf16", "tv_det_fp32",
                     "yolo_yolo26n.pt_fp16"]
    ]
    fig = plotting.inference_figure(series)
    assert plotting.layout_problems(fig) == []


def test_show_displays_once_and_closes():
    fig = plotting.step_breakdown_figure(BASELINE_MS, "t")
    calls = []
    plotting.show(fig, calls.append)
    assert calls == [fig]
    assert fig.number not in plt.get_fignums()


@pytest.mark.parametrize("nb", NOTEBOOKS, ids=lambda p: p.name)
def test_notebooks_render_each_figure_once(nb):
    """Every cell that builds a figure must hand it to plotting.show(); a bare display(fig) without
    closing the figure renders it twice (once by display, once by the inline backend)."""
    for i, cell in enumerate(nb.read_text().split("# COMMAND ----------")):
        if re.search(r"plt\.subplots|plt\.figure|plotting\.\w+_figure\(", cell):
            assert "plotting.show(" in cell, f"{nb.name} cell {i}: figure is not shown via plotting.show()"
        assert not re.search(r"^\s*display\(fig\)", cell, re.M), f"{nb.name} cell {i}: bare display(fig)"


def test_data_loading_figure_no_overlap_with_skipped_variant():
    names = ["A  FUSE direct (naive)", "A' FUSE + tuned knobs", "B  UCVolumeDataset (skipped)", "C1 tar -> local disk",
             "C2 parallel copy -> local"]
    nan = float("nan")
    fig = plotting.data_loading_figure(names, [0, 0, nan, 4.2, 9.8], [90, 300, nan, 640, 650], [110, 520, nan, 660, 655],
                                       [35, 88, nan, 99, 99], [0.6, 0.1, nan, 0.01, 0.01])
    assert plotting.layout_problems(fig) == []
    assert len(fig.legends) == 1 and len(fig.legends[0].get_texts()) == 5


def test_litdata_figure_no_overlap_with_skipped_and_missing():
    from gpu_opt import streaming as st

    io = {"C2_local_copy": {1800: 4000, 18000: 3800, 90000: 3500}, "B_ucvolumedataset": {1800: 2500, 18000: 9000},
          "L1_litdata_volume": {1800: 9000, 18000: 15000, 90000: 16000}, "L2_litdata_local": {1800: 20000},
          "L3_litdata_cache": {1800: 12000, 18000: 14000, 90000: 15000}}
    prep = {"C2_local_copy": {1800: 1.8, 18000: 18, 90000: 90}, "B_ucvolumedataset": {1800: 0.05, 18000: 0.05},
            "L1_litdata_volume": {1800: 6, 18000: 40, 90000: 190}}
    names = [st.VARIANT_LABELS[v] for v in st.VARIANTS]
    names[2] += " (skipped)"
    nan = float("nan")
    fig = plotting.litdata_figure(io, prep, names, [610, 590, nan, 605, 600], [88, 80, nan, 87, 86],
                                  labels=st.VARIANT_LABELS, gpu_img_s=610)
    assert plotting.layout_problems(fig) == []
    assert len(fig.legends) == 1
    texts = [t.get_text() for t in fig.legends[0].get_texts()]
    assert len(texts) == len(set(texts)) == 5 + 1 + 2  # variants + GPU line + two bar series


def test_layout_check_ignores_tick_labels_outside_view():
    fig, ax = plt.subplots(figsize=(4, 3), layout="constrained")
    ax.plot([1, 10], [0.8, 30])
    ax.set_yscale("log")
    ax.set_ylim(0.5, 40)
    fig.legend(["series"], loc="outside lower center")
    fig.canvas.draw()
    lo, hi = ax.get_ylim()
    off = [t.get_text() for t in ax.get_yticklabels() if not lo <= t.get_position()[1] <= hi]
    assert off, "expected the log locator to return off-range tick labels"
    assert plotting.layout_problems(fig) == []

"""Notebook 07 helpers: pure parts (no GPU, no litdata needed) plus an optional local LitData round trip."""

import math
import random

import pytest

from gpu_opt import streaming as st


def test_parse_k_list():
    assert st.parse_k_list("10, 1,50,10") == [1, 10, 50]
    assert st.parse_k_list("") == []
    with pytest.raises(ValueError):
        st.parse_k_list("0")


@pytest.mark.parametrize("spec,expected", [("64MB", 64_000_000), ("1.5GB", 1_500_000_000), ("2GiB", 2 * 2**30),
                                           ("512", 512), (1024, 1024), ("10 KiB", 10 * 1024)])
def test_parse_bytes(spec, expected):
    assert st.parse_bytes(spec) == expected


def test_parse_bytes_rejects_garbage():
    with pytest.raises(ValueError):
        st.parse_bytes("lots")


def test_human_bytes():
    assert st.human_bytes(999) == "999 B"
    assert st.human_bytes(126_400_000) == "126.4 MB"
    assert st.human_bytes(float("nan")) == "n/a"


def test_select_variants():
    assert st.select_variants("all") == list(st.VARIANTS)
    assert st.select_variants("L1,C2") == ["C2_local_copy", "L1_litdata_volume"]
    with pytest.raises(ValueError):
        st.select_variants("Z9")


def test_disk_skip_reason():
    assert st.disk_skip_reason("C2_local_copy", 50e9, 100e9) is None
    r = st.disk_skip_reason("C2_local_copy", 90e9, 100e9)
    assert r and "does not fit" in r
    # streaming variants need no local copy of the dataset
    assert st.disk_skip_reason("L1_litdata_volume", 1e15, 1e9) is None
    assert st.disk_skip_reason("L3_litdata_cache", 1e15, 1e9) is None
    assert st.disk_skip_reason("C2_local_copy", 1e12, float("nan")) is None


def test_rank_correlation():
    assert st.rank_correlation(list(range(100))) == pytest.approx(1.0)
    assert st.rank_correlation(list(range(100))[::-1]) == pytest.approx(-1.0)
    rng = random.Random(0)
    order = list(range(5000))
    rng.shuffle(order)
    assert abs(st.rank_correlation(order)) < 0.05
    assert math.isnan(st.rank_correlation([1, 0]))


def test_neighbour_locality():
    assert st.neighbour_locality(list(range(100)), 10) == pytest.approx(90 / 99)
    rng = random.Random(1)
    order = list(range(10_000))
    rng.shuffle(order)
    assert st.neighbour_locality(order, 1000) == pytest.approx(0.1, abs=0.02)  # 10 blocks -> ~1/10
    assert math.isnan(st.neighbour_locality([1, 2, 3], 0))


def test_io_rates():
    r = st.io_rates(1000, 50e6, 2.0)
    assert r == {"img_s": 500.0, "mb_s": 25.0}
    assert math.isnan(st.io_rates(1, 1, 0)["img_s"])


def test_linear_fit():
    a, b = st.linear_fit([1, 2, 3], [3, 5, 7])
    assert (a, b) == (pytest.approx(1.0), pytest.approx(2.0))
    assert st.linear_fit([4], [8]) == (0.0, 2.0)
    assert all(math.isnan(v) for v in st.linear_fit([], []))
    assert st.linear_fit([1, float("nan"), 3], [1, 5, 3]) == (pytest.approx(0.0), pytest.approx(1.0))


def test_crossover_numbers():
    # copy: 1 s per 1k images; build shards: 3 s per 1k; GPU 600 img/s; stream 2000 img/s; 70 KB/image; 100 GB free
    n = [1800, 18000, 90000]
    cx = st.crossover(n, [x / 1000 for x in n], [3 * x / 1000 + 2 for x in n], 2000, 600, 70e3, 100e9, epochs=10)
    assert cx["copy_s_per_1k"] == pytest.approx(1.0)
    assert cx["optimize_s_per_1k"] == pytest.approx(3.0)
    assert cx["optimize_intercept_s"] == pytest.approx(2.0)
    assert cx["reuse_break_even"] == pytest.approx(3.0)
    assert cx["stream_keeps_up"] == 1.0
    # staging share = 0.001 / (0.001 + 10/600)
    assert cx["copy_share_of_job"] == pytest.approx(0.001 / (0.001 + 10 / 600))
    assert cx["disk_limit_bytes"] == pytest.approx(85e9)
    assert cx["disk_limit_images"] == pytest.approx(85e9 / 70e3)


def test_crossover_separate_optimize_axis_and_missing():
    cx = st.crossover([1000, 2000], [1, 2], [10], float("nan"), 600, float("nan"), float("nan"),
                      optimize_n_images=[1000])
    assert cx["optimize_s_per_1k"] == pytest.approx(10.0)
    assert math.isnan(cx["stream_keeps_up"])
    assert math.isnan(cx["disk_limit_images"])


def test_recommendation_lines():
    cx = st.crossover([1000, 2000], [1, 2], [3, 6], 2000, 600, 70e3, 100e9)
    lines = st.recommendation(cx, 64e9, 70e3)
    text = "\n".join(lines)
    assert "Copy to local disk while the dataset fits" in text
    assert "page cache" in text
    assert ">= 3 trainings" in text
    assert "outpace the GPU" in text
    slow = st.recommendation(st.crossover([1000], [1], [3], 100, 600, 70e3, 100e9), None, 70e3)
    assert any("slower than the GPU" in ln for ln in slow)


def test_parse_meminfo():
    m = st.parse_meminfo("MemTotal:       65536 kB\nMemFree: 1 kB\nMemAvailable:   32768 kB\n")
    assert m == {"mem_total_bytes": 65536 * 1024, "mem_available_bytes": 32768 * 1024}
    assert math.isnan(st.parse_meminfo("")["mem_total_bytes"])


def test_litdata_status_failsafe():
    def boom(name):
        raise ImportError("no module named litdata")

    v, reason = st.litdata_status(boom)
    assert v is None and "not importable" in reason

    class Fake:
        __version__ = "9.9"
        optimize = StreamingDataset = None

    v, reason = st.litdata_status(lambda n: Fake)
    assert v == "9.9" and "StreamingDataLoader" in reason


def test_md5_status_ok_here():
    assert st.md5_status() == "ok"


def test_table_rows_typed_and_pivot():
    res = [{"phase": "io", "variant": "L1_litdata_volume", "status": "ok", "n_images": 1800, "cold_img_s": 900.0},
           {"phase": "io", "variant": "C2_local_copy", "status": "ok", "n_images": 1800, "cold_img_s": None},
           st.skipped("io", "B_ucvolumedataset", 1, "no SDK")]
    rows = st.table_rows(res, {"run_key": "r1"})
    assert set(rows[0]) == set(st.TABLE_COLUMNS)
    assert rows[0]["run_key"] == "r1" and rows[0]["cold_img_s"] == 900.0
    assert math.isnan(rows[1]["cold_img_s"]) and rows[2]["skip_reason"] == "no SDK"
    assert st.pivot(rows, "io", "cold_img_s") == {"L1_litdata_volume": {1800.0: 900.0}}


def test_errored_row():
    r = st.errored("train", "L3_litdata_cache", 10, ValueError("bad chunk"))
    assert r["status"].startswith("error: ValueError: bad chunk") and r["replicate_k"] == 10


def test_replica_paths(tmp_path):
    for r in range(2):
        (tmp_path / f"r{r}").mkdir()
        for n in ("a.jpg", "b.jpg"):
            (tmp_path / f"r{r}" / n).write_bytes(b"x")
    paths, missing = st.replica_paths(str(tmp_path), 2, ["a.jpg", "b.jpg", "c.jpg"])
    assert len(paths) == 4 and missing == 2


def test_shard_sample_indexing():
    np = pytest.importorskip("numpy")
    s = st.ShardSample(["a", "b"], {"a": b"AA", "b": b"BBB"}, {"a": [1, 0, 0]})
    x = s(3)  # replica 1 of "b"
    assert x["key"] == "b" and x["jpeg"] == b"BBB" and x["idx"] == 3
    assert x["target"].dtype == np.float32 and x["target"].tolist() == [0.0, 0.0, 0.0]


def test_litdata_round_trip(tmp_path):
    """optimize -> StreamingDataset (plain path and local: cache) -> io_pass; skipped without litdata."""
    pytest.importorskip("litdata")
    pytest.importorskip("torch")
    keys = [f"im{i:03d}" for i in range(40)]
    blobs = {k: bytes([i % 256]) * (100 + i) for i, k in enumerate(keys)}
    out = tmp_path / "shards"
    info = st.build_shards(st.ShardSample(keys, blobs, {}), len(keys) * 3, str(out), chunk_bytes="2KB", num_workers=2)
    assert info["n_shards"] > 1 and (out / "index.json").exists()
    for inp in (str(out), "local:" + str(out)):
        ds = st.litdata_dataset(inp, st.BytesItem(), shuffle=True, cache_dir=str(tmp_path / "cache"))
        res = st.io_pass(st.litdata_loader(ds, batch_size=8, num_workers=2, pin_memory=False, collate_fn=st.pairs_collate))
        assert res["n_items"] == 120 and sorted(res["order"]) == list(range(120))
        assert res["n_bytes"] == 3 * sum(len(b) for b in blobs.values())


def test_pairs_collate_and_train_ratio_line():
    assert st.pairs_collate([(3, 0), (5, 1)]) == ([3, 5], [0, 1])
    cx = st.crossover([1000], [1], [2], 1500, 680, 70e3, 1e11, stream_train_img_s=590)
    assert cx["stream_train_ratio"] == pytest.approx(590 / 680)
    assert any("87% of the fastest path" in ln for ln in st.recommendation(cx, None, 70e3))


def test_table_has_cold_state_and_notebook_has_no_workspace_literals():
    import pathlib
    import re

    assert st.TABLE_COLUMNS["cold_state"] == "string"
    row = st.table_rows([{"phase": "io", "variant": "B_ucvolumedataset", "cold_state": "warm at the volume"}], {})[0]
    assert row["cold_state"] == "warm at the volume"
    root = pathlib.Path(__file__).resolve().parents[1]
    nb = (root / "src/notebooks/07_litdata_streaming.py").read_text()
    defaults = dict(re.findall(r'dbutils\.widgets\.text\("(\w+)", "([^"]*)"\)', nb))
    assert defaults["manifest_table"] == "" and defaults["image_root"] == "", "data widgets must default to empty"
    assert defaults["catalog"] == "main" and defaults["schema"] == "cv_gpu_opt", "neutral catalog / schema defaults"
    for f in ("src/notebooks/07_litdata_streaming.py", "src/gpu_opt/streaming.py"):
        text = (root / f).read_text()
        assert not re.search(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", text), f"{f} contains an email address"
        assert not re.search(r"https://[\w.-]+\.(cloud\.databricks\.com|azuredatabricks\.net)", text), f"{f}: host"

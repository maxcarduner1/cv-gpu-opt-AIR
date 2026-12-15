"""Pure parts of gpu_opt.realdata (no GPU, no torch needed except the optional decode test)."""

import math
import pathlib
import types

import pytest

from gpu_opt import realdata as rd


# ---- YOLO labels --------------------------------------------------------------------------------
def test_parse_yolo_label_text_valid_blank_and_bad_lines():
    text = ("0 0.5 0.5 0.1 0.1\n\n2 0.25 0.75 0.2 0.3\n1 0.5 0.5 0.4\n3 0.5 0.5 0.1 0.1\n"
            "x 0.1 0.1 0.1 0.1\n0 1.2 0.5 0.1 0.1\n0.0 0.1 0.1 0.1 0.1\n")
    boxes, bad = rd.parse_yolo_label_text(text)
    assert boxes == [(0, 0.5, 0.5, 0.1, 0.1), (2, 0.25, 0.75, 0.2, 0.3), (0, 0.1, 0.1, 0.1, 0.1)]
    assert bad == 4  # 4 fields, class 3 out of range, non-numeric, coord > 1
    assert rd.counts_from_boxes(boxes) == [2, 0, 1]
    assert rd.parse_yolo_label_text("") == ([], 0)


def test_read_label_dir_reads_each_file_once_and_compares(tmp_path):
    (tmp_path / "img_a.txt").write_text("0 0.5 0.5 0.1 0.1\n0 0.4 0.4 0.1 0.1\n1 0.5 0.5 0.2 0.2\n")
    (tmp_path / "img_b.txt").write_text("")  # background image: empty label file
    (tmp_path / "notes.md").write_text("ignored")
    parsed, bad = rd.read_label_dir(str(tmp_path))
    assert parsed == {"img_a": [2, 1, 0], "img_b": [0, 0, 0]} and bad == 0
    expected = {"img_a": [2, 1, 0], "img_b": [0, 0, 1], "img_c": [0, 0, 0]}
    cmp = rd.compare_label_counts(expected, parsed)
    assert cmp == {"n_expected": 3, "n_label_files": 2, "n_mismatched": 1, "n_extra_label_files": 0}


# ---- manifest -> multi-label targets ------------------------------------------------------------
MANIFEST = [
    {"image_path": "/Volumes/c/s/v/yolo/train/images/a.jpg", "split": "train", "n_ball": 3, "n_bat": 0, "n_glove": 1},
    {"image_path": "/Volumes/c/s/v/yolo/train/images/b.rf.123.jpg", "split": "train", "n_ball": 0, "n_bat": 2,
     "n_glove": 0},
    {"image_path": "/Volumes/c/s/v/yolo/val/images/c.jpg", "split": "val", "n_ball": None, "n_bat": 0, "n_glove": 0},
]


def test_manifest_targets_multilabel_presence():
    t = rd.manifest_targets(MANIFEST)
    assert t == {"a": [1.0, 0.0, 1.0], "b.rf.123": [0.0, 1.0, 0.0], "c": [0.0, 0.0, 0.0]}
    assert rd.manifest_counts(MANIFEST)["a"] == [3, 0, 1]
    assert rd.multilabel_from_counts([float("nan"), 1, 0]) == [0.0, 1.0, 0.0]


def test_image_key_joins_volume_local_and_label_paths():
    assert rd.image_key("/Volumes/c/s/v/yolo/train/images/b.rf.123.jpg") == "b.rf.123"
    assert rd.image_key("/local_disk0/tmp/x/images/b.rf.123.jpg") == "b.rf.123"
    assert rd.image_key("b.rf.123.txt") == "b.rf.123"


def test_image_paths_follow_overridable_root_and_replicate():
    p = rd.image_paths(MANIFEST, "/Volumes/x/y/z/yolo")
    assert p == ["/Volumes/x/y/z/yolo/train/images/a.jpg", "/Volumes/x/y/z/yolo/train/images/b.rf.123.jpg",
                 "/Volumes/x/y/z/yolo/val/images/c.jpg"]
    assert rd.replicate(["a", "b"], 3) == ["a", "b"] * 3
    assert rd.replicate(["a"], 0) == ["a"]


def test_local_paths_maps_by_filename(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    paths, missing = rd.local_paths(["/Volumes/v/train/images/a.jpg", "/Volumes/v/train/images/zz.jpg"], str(tmp_path))
    assert paths == [str(tmp_path / "a.jpg")] and missing == 1


# ---- letterbox ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("w", "h", "size", "exp"),
    [
        (640, 640, 224, (224, 224, 0, 0, 0, 0)),
        (640, 360, 224, (224, 126, 0, 49, 0, 49)),  # 360 * 0.35 = 126 -> pad 98 split 49/49
        (512, 512, 224, (224, 224, 0, 0, 0, 0)),
        (360, 640, 224, (126, 224, 49, 0, 49, 0)),
        (100, 51, 64, (64, 33, 0, 15, 0, 16)),  # odd padding: extra pixel goes bottom/right
        (32, 32, 64, (64, 64, 0, 0, 0, 0)),  # upscales small images
    ],
)
def test_letterbox_params(w, h, size, exp):
    lb = rd.letterbox_params(w, h, size)
    assert (lb.new_w, lb.new_h, lb.pad_left, lb.pad_top, lb.pad_right, lb.pad_bottom) == exp
    assert lb.new_w + lb.pad_left + lb.pad_right == size and lb.new_h + lb.pad_top + lb.pad_bottom == size
    assert lb.scale == pytest.approx(min(size / w, size / h))


def test_letterbox_rejects_bad_input():
    with pytest.raises(ValueError):
        rd.letterbox_params(0, 10, 224)


def test_decode_letterboxes_to_uint8_chw(tmp_path):
    pytest.importorskip("torch")
    pil = pytest.importorskip("PIL.Image")
    p = tmp_path / "wide.jpg"
    pil.new("RGB", (640, 360), (255, 0, 0)).save(p, quality=95)
    t = rd.decode(str(p), 224)
    assert tuple(t.shape) == (3, 224, 224) and str(t.dtype) == "torch.uint8"
    assert t[:, 0, 112].tolist() == [rd.LETTERBOX_FILL] * 3  # top padding row
    assert t[0, 112, 112].item() > 240 and t[1, 112, 112].item() < 15  # red image content in the middle


# ---- throughput / staging / cpu math ------------------------------------------------------------
def test_summarize_epochs_cold_vs_steady_and_staging():
    s = rd.summarize_epochs([1800, 1800, 1800, 1800], [20.0, 3.0, 3.0, 3.0], staging_s=6.0)
    assert s["cold_img_s"] == pytest.approx(90.0)
    assert s["steady_img_s"] == pytest.approx(600.0)
    assert s["steady_epoch_s"] == pytest.approx(3.0)
    assert s["total_s"] == pytest.approx(35.0)
    assert s["effective_img_s"] == pytest.approx(7200 / 35)
    assert s["staging_share"] == pytest.approx(6 / 35)
    assert s["n_epochs"] == 4 and s["images_per_epoch"] == 1800
    with pytest.raises(ValueError):
        rd.summarize_epochs([1], [1.0, 2.0])
    assert rd.summarize_epochs([], [], staging_s=float("nan")) == {"staging_s": 0.0, "n_epochs": 0.0}
    one = rd.summarize_epochs([100], [2.0])
    assert one["cold_img_s"] == 50 and math.isnan(one["steady_img_s"])


def test_staging_break_even_epochs():
    assert rd.staging_break_even_epochs(10.0, 3.0, 8.0) == pytest.approx(2.0)
    assert rd.staging_break_even_epochs(0.0, 3.0, 8.0) == 0.0
    assert rd.staging_break_even_epochs(10.0, 8.0, 8.0) == float("inf")
    assert math.isnan(rd.staging_break_even_epochs(float("nan"), 3.0, 8.0))


def test_cpu_util_percent():
    assert rd.cpu_util_percent(40.0, 10.0, 8) == pytest.approx(50.0)
    assert math.isnan(rd.cpu_util_percent(None, 10.0, 8))
    assert math.isnan(rd.cpu_util_percent(1.0, 0.0, 8))


# ---- variant availability / skip handling --------------------------------------------------------
def test_air_data_features_all_present():
    mod = types.SimpleNamespace(UCVolumeDataset=object, DataLoader=object, parallel_copy_from_uc_volume=print)
    f = rd.air_data_features(lambda name: mod)
    assert f == {"DataLoader": None, "UCVolumeDataset": None, "parallel_copy_from_uc_volume": None}
    assert all(rd.skip_reason(v, f) is None for v in rd.VARIANTS)


def test_old_sdk_without_parallel_copy_skips_only_c2():
    mod = types.SimpleNamespace(UCVolumeDataset=object, DataLoader=object)
    f = rd.air_data_features(lambda name: mod)
    assert rd.skip_reason("B_ucvolumedataset", f) is None
    assert "parallel_copy_from_uc_volume not found" in rd.skip_reason("C2_parallel_copy", f)
    for v in ("A_fuse_naive", "A2_fuse_tuned", "C1_tar_local"):
        assert rd.skip_reason(v, f) is None


def test_missing_module_skips_b_and_c2_with_reason():
    def boom(name):
        raise ModuleNotFoundError("No module named 'databricks.air'")

    f = rd.air_data_features(boom)
    rb = rd.skip_reason("B_ucvolumedataset", f)
    assert rb.startswith("databricks.air.data not importable (ModuleNotFoundError")
    assert rb.count("not importable") == 1  # identical reasons are de-duplicated
    assert rd.skip_reason("C2_parallel_copy", f)
    assert rd.skip_reason("A_fuse_naive", f) is None
    res = rd.skipped_result("B_ucvolumedataset", rb)
    assert res["status"] == rd.STATUS_SKIPPED and res["skip_reason"] == rb and res["label"].startswith("B")


def test_select_variants():
    assert rd.select_variants("all") == list(rd.VARIANTS)
    assert rd.select_variants("") == list(rd.VARIANTS)
    assert rd.select_variants("A, C1") == ["A_fuse_naive", "C1_tar_local"]
    assert rd.select_variants("A',B_ucvolumedataset") == ["A2_fuse_tuned", "B_ucvolumedataset"]
    with pytest.raises(ValueError):
        rd.select_variants("Z")


def test_table_rows_typed_with_skipped_variant_and_speedup():
    results = [
        {"variant": "A_fuse_naive", "status": "ok", "steady_img_s": 100.0, "staging_s": 0.0, "gap_frac": 0.6},
        rd.skipped_result("B_ucvolumedataset", "databricks.air.data not importable"),
        {"variant": "C1_tar_local", "status": "ok", "steady_img_s": 600.0, "staging_s": 5.0,
         "air_dataloader_metrics": {"k": 1.0}},
    ]
    rows = rd.table_rows(results, {"run_key": "123", "pipeline_run_id": "123", "replicate_k": 1})
    assert [r["variant"] for r in rows] == ["A_fuse_naive", "B_ucvolumedataset", "C1_tar_local"]
    for r in rows:
        assert set(r) == set(rd.TABLE_COLUMNS)
        for c, t in rd.TABLE_COLUMNS.items():
            assert isinstance(r[c], float if t == "double" else str), (c, r[c])
    assert rows[0]["speedup_steady_vs_naive"] == 1.0 and rows[2]["speedup_steady_vs_naive"] == 6.0
    assert rows[1]["status"] == "skipped" and math.isnan(rows[1]["steady_img_s"]) and rows[1]["skip_reason"]
    assert rows[2]["air_dataloader_metrics"] == '{"k": 1.0}' and rows[0]["skip_reason"] == ""


def test_stage_parallel_copy_uses_injected_copy(tmp_path):
    def fake_copy(src, dst):
        (tmp_path / "dst" / "images").mkdir(parents=True)
        (tmp_path / "dst" / "images" / "a.jpg").write_bytes(b"x")

    r = rd.stage_parallel_copy("/Volumes/v/train", str(tmp_path / "dst"), copy_fn=fake_copy)
    assert r["n_files"] == 1 and r["staging_s"] >= 0


def test_stage_tar_extracts_and_times(tmp_path):
    import tarfile

    src = tmp_path / "src" / "yolo" / "train" / "images"
    src.mkdir(parents=True)
    (src / "a.jpg").write_bytes(b"jpeg")
    tar_path = tmp_path / "ds.tar"
    with tarfile.open(tar_path, "w") as t:
        t.add(tmp_path / "src" / "yolo", arcname="yolo")
    dst = tmp_path / "dst"
    dst.mkdir()
    r = rd.stage_tar(str(tar_path), str(dst))
    assert (dst / "yolo" / "train" / "images" / "a.jpg").read_bytes() == b"jpeg"
    assert not (dst / "ds.tar").exists() and r["staging_s"] == pytest.approx(r["copy_s"] + r["extract_s"])


# ---- credits ------------------------------------------------------------------------------------
def test_credits_markdown_groups_sources():
    rows = [
        {"source_dataset": "ws/ds-one", "source_version": "2", "license": "MIT", "attribution_url": "https://u/one"},
        {"source_dataset": "ws/ds-one", "source_version": "2", "license": "MIT", "attribution_url": "https://u/one"},
        {"source_dataset": "ws/ds-two", "source_version": "1", "license": "CC BY 4.0", "attribution_url": "https://u/two",
         "n_images": 698},
    ]
    md = rd.credits_markdown(rows)
    lines = md.splitlines()
    assert lines[0].startswith("| Source dataset") and len(lines) == 4
    assert "| ws/ds-one | 2 | MIT | 2 | [https://u/one](https://u/one) |" in lines
    assert "| ws/ds-two | 1 | CC BY 4.0 | 698 |" in lines[3]


def test_prior_readers_flags_warm_epoch_one():
    order = ["A_fuse_naive", "A2_fuse_tuned", "B_ucvolumedataset", "C1_tar_local", "C2_parallel_copy"]
    assert rd.prior_readers("A_fuse_naive", []) == []
    assert rd.prior_readers("A2_fuse_tuned", order[:1]) == ["A_fuse_naive"]
    assert rd.prior_readers("C1_tar_local", order[:3]) == []  # the tar is a different file
    assert rd.prior_readers("C2_parallel_copy", order[:4]) == ["A_fuse_naive", "A2_fuse_tuned", "B_ucvolumedataset"]


# ---- review fixes: incomplete staged copies, scratch-dir cleanup, loader kwargs ------------------
def test_staged_copy_with_missing_files_errors_instead_of_benchmarking(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")  # b.jpg was not staged
    vol = ["/Volumes/v/train/images/a.jpg", "/Volumes/v/train/images/b.jpg"]
    paths, missing = rd.local_paths(vol, str(tmp_path))
    assert missing == 1
    with pytest.raises(rd.IncompleteDataError) as ei:
        rd.require_complete("C1_tar_local", len(vol), missing, str(tmp_path))
    res = rd.errored_result("C1_tar_local", ei.value)
    assert res["status"].startswith("error: IncompleteDataError: C1_tar_local: 1 of 2 manifest images missing")
    assert res["n_missing"] == 1 and res["images_per_epoch_expected"] == 2
    row = rd.table_rows([res], {"run_key": "r"})[0]
    assert row["status"].startswith("error") and row["n_missing"] == 1.0
    assert math.isnan(row["steady_img_s"]) and math.isnan(row["images_trained"])  # nothing benchmarked
    rd.require_complete("C1_tar_local", 2, 0, str(tmp_path))  # complete copy: no error


def test_check_images_per_epoch():
    rd.check_images_per_epoch("B_ucvolumedataset", [1800, 1800], 1800)
    with pytest.raises(rd.IncompleteDataError) as ei:
        rd.check_images_per_epoch("B_ucvolumedataset", [1790, 1800], 1800)
    assert ei.value.n_missing == 10


def test_summary_reports_images_trained():
    s = rd.summarize_epochs([100, 100, 100], [1.0, 1.0, 1.0])
    assert s["images_per_epoch"] == 100 and s["images_trained"] == 300


def test_scratch_dirs_removed_when_staging_fails(tmp_path):
    root = tmp_path / "scratch"
    root.mkdir()
    created = []
    with pytest.raises(FileNotFoundError), rd.ScratchDirs(root=str(root)) as scratch:
        d = scratch.new("c1_tar_")
        created.append(d)
        (pathlib.Path(d) / "partial.jpg").write_bytes(b"half")  # partial data from an interrupted copy
        rd.stage_tar(str(tmp_path / "does_not_exist.tar"), d)
    assert created and not pathlib.Path(created[0]).exists()
    assert list(root.iterdir()) == []


def test_scratch_dirs_removed_when_parallel_copy_fails(tmp_path):
    def failing_copy(src, dst):
        (pathlib.Path(dst) / "images").mkdir()
        (pathlib.Path(dst) / "images" / "a.jpg").write_bytes(b"x")
        raise RuntimeError("CopyFailedError: 3 files failed")

    with pytest.raises(RuntimeError), rd.ScratchDirs(root=str(tmp_path)) as scratch:
        rd.stage_parallel_copy("/Volumes/v/train", scratch.new("c2_copy_"), copy_fn=failing_copy)
    assert list(tmp_path.iterdir()) == []


def test_scratch_dirs_removed_after_success_too(tmp_path):
    with rd.ScratchDirs(root=str(tmp_path)) as scratch:
        a, b = scratch.new("x_"), scratch.new("y_")
        assert pathlib.Path(a).is_dir() and pathlib.Path(b).is_dir() and a != b
    assert list(tmp_path.iterdir()) == []


def test_loader_kwargs_num_workers_zero_omits_worker_only_options():
    tuned0 = rd.loader_kwargs(0, 64, tuned=True)
    assert tuned0 == {"batch_size": 64, "shuffle": True, "num_workers": 0, "pin_memory": True}
    tuned8 = rd.loader_kwargs(8, 64, tuned=True)
    assert tuned8["persistent_workers"] is True and tuned8["prefetch_factor"] == 4 and tuned8["num_workers"] == 8
    assert rd.loader_kwargs(0, 64, tuned=False) == {"batch_size": 64, "shuffle": True, "num_workers": 0}
    with pytest.raises(ValueError):
        rd.loader_kwargs(-1, 64, tuned=True)


def test_loader_kwargs_are_accepted_by_torch_dataloader():
    torch_data = pytest.importorskip("torch.utils.data")
    ds = list(range(8))
    for nw in (0, 2):
        dl = torch_data.DataLoader(ds, **rd.loader_kwargs(nw, 4, tuned=True))  # must not raise for num_workers=0
        assert dl.num_workers == nw

from gpu_opt import capabilities as cap


def test_ids_unique():
    ids = [c.id for c in cap.CAPABILITIES]
    assert len(ids) == len(set(ids))


def test_mapping_most_specific():
    assert cap.capability_id_for("Nsight Systems", "nsys profile timeline (cuda,nvtx[,osrt])") == "nsys_timeline"
    assert cap.capability_id_for("NVML", "Clock throttle / event reasons") == "nvml_throttle"
    assert cap.capability_id_for("NVML", "pynvml device queries (util, mem, power, clocks, temp)") == "nvml"
    assert cap.capability_id_for("nvidia-smi", "Change clocks / power limit / persistence (nvidia-smi -lgc)") == "device_control"
    assert cap.capability_id_for("nvidia-smi", "nvidia-smi (summary)") == "nvidia_smi"
    assert cap.capability_id_for("bogus", "x") is None


def test_matrix_worst_status_wins_and_slots():
    rows = [
        {"category": "privileges", "capability": "Running as root (euid 0)", "status": "CAN'T", "detail": "euid=1000"},
        {"category": "privileges", "capability": "Linux perf events", "status": "CAN", "detail": ""},
        {"category": "MLflow", "capability": "mlflow.enable_system_metrics_logging", "status": "CAN", "detail": ""},
    ]
    m = {r["capability_id"]: r for r in cap.matrix(rows)}
    assert m["root_sudo"]["empirical_status"] == "CAN'T"
    assert m["mlflow_system_metrics"]["doc_status"] == "CAN" and m["mlflow_system_metrics"]["doc_url"]
    assert m["ncu_metrics"]["empirical_status"] == "NOT_PROBED"
    assert m["ncu_metrics"]["doc_status"] == cap.UNDOC_FV
    assert all(not c.doc_url or c.doc_url.startswith("https://") for c in cap.CAPABILITIES)
    assert not any("slack.com" in c.doc_url or "atlassian" in c.doc_url for c in cap.CAPABILITIES)

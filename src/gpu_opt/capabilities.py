"""Single source of truth for the serverless-GPU profiling CAN/CAN'T matrix.

Each capability has a stable ``id`` with two independent slots:

* **documented**: what Databricks / NVIDIA docs say (``doc_status`` + ``doc_url`` + ``doc_note``).
  ``PENDING`` means no citation has been confirmed yet -- fill these in from cited research.
* **empirical**: filled at runtime by ``00_gpu_capability_probe`` (``probe.py`` results are
  mapped onto ids with ``match``: (category, substring of capability label)).

The README "Profiling on Serverless GPU" table mirrors these ids; keep them in sync.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

DOCUMENTED_CAN, DOCUMENTED_CANT, DOCUMENTED_PARTIAL, PENDING = "CAN", "CAN'T", "PARTIAL", "PENDING"
UNDOC = "UNDOCUMENTED"  # no public doc -> rely on the empirical column (notebook 00)
UNDOC_FV = "UNDOCUMENTED (verified empirically)"

AIR = "https://docs.databricks.com/aws/en/machine-learning/ai-runtime"
DOC_TRACKING = f"{AIR}/monitor-deploy/tracking-observability"
DOC_NOTEBOOKS = f"{AIR}/connecting/notebooks"
DOC_GUIDES = f"{AIR}/guides/"
DOC_DOCKER = f"{AIR}/connecting/cli/docker-images"
DOC_DIST = f"{AIR}/connecting/distributed-training"
DOC_OVERVIEW = f"{AIR}/overview"
BLOG_QWEN = "https://www.databricks.com/blog/reducing-qwen-training-time-6x-ai-runtime"
COOKBOOK = "https://github.com/databricks-solutions/ai-runtime-cookbook"
MLFLOW_SYSMET = "https://mlflow.org/docs/latest/ml/tracking/system-metrics/"
MLFLOW_ENV = "https://mlflow.org/docs/latest/api_reference/python_api/mlflow.environment_variables.html"
NV_PERM = "https://developer.nvidia.com/ERR_NVGPUCTRPERM"
DOC_SYS_COMPUTE = "https://docs.databricks.com/aws/en/admin/system-tables/compute"
DOC_SYS_BILLING = "https://docs.databricks.com/aws/en/admin/system-tables/billing"
DOC_TENSORBOARD = "https://docs.databricks.com/aws/en/machine-learning/train-model/tensorboard"


@dataclass(frozen=True)
class Capability:
    id: str
    label: str
    match: tuple[str, str]  # (probe category, substring of ProbeResult.capability)
    doc_status: str = PENDING
    doc_url: str = ""
    doc_note: str = ""


# Public sources only (docs.databricks.com, databricks.com blog, mlflow.org, nvidia.com, github databricks-solutions).
CAPABILITIES: list[Capability] = [
    Capability(
        "nvidia_smi",
        "nvidia-smi (summary, --query-gpu, -q -d PERFORMANCE,CLOCK,POWER)",
        ("nvidia-smi", "nvidia-smi"),
        DOCUMENTED_CAN,
        DOC_NOTEBOOKS,
        "Documented for the notebook web terminal (environment version 5+).",
    ),
    Capability(
        "nvml",
        "NVML via nvidia-ml-py (util, memory, power, clocks, temp)",
        ("NVML", "pynvml"),
        UNDOC,
        MLFLOW_SYSMET,
        "Not documented for AI Runtime; MLflow's GPU system metrics are NVML-based. Use nvidia-ml-py (pynvml pkg is deprecated).",
    ),
    Capability("nvml_throttle", "NVML clock throttle / event reasons", ("NVML", "throttle"), UNDOC, "", "User-space NVML query."),
    Capability(
        "nvml_gpm",
        "NVML GPM metrics (SM/tensor activity, Hopper+)",
        ("NVML", "GPM"),
        UNDOC,
        "",
        "Hopper+ only by NVIDIA design; not available on Ampere (A10/A10G).",
    ),
    Capability(
        "mlflow_system_metrics",
        "MLflow system metrics (system/gpu_<i>_utilization_percentage, _memory_*, _power_*)",
        ("MLflow", "system_metrics"),
        DOCUMENTED_CAN,
        DOC_TRACKING,
        "Automatic for managed runs (air run, .distributed(), ai_runtime_task). Code run directly in a notebook needs "
        "mlflow.start_run(log_system_metrics=True). Default sampling 10 s (set_system_metrics_sampling_interval).",
    ),
    Capability(
        "gpu_resources_pane",
        "Notebook GPU resources pane (live util / memory / temp)",
        ("ui", "GPU resources pane"),
        DOCUMENTED_CAN,
        DOC_TRACKING,
        "UI feature (not probeable from code): 10 s refresh, 2 h history.",
    ),
    Capability(
        "torch_profiler_trace",
        "torch.profiler CUDA kernel tracing (CUPTI activity API)",
        ("CUPTI", "tracing"),
        DOCUMENTED_CAN,
        BLOG_QWEN,
        "Used in Databricks AI Runtime material (blog + ai-runtime-cookbook); no dedicated docs page. No counters needed.",
    ),
    Capability(
        "cupti_counters",
        "CUPTI HW performance counters (range profiler)",
        ("CUPTI", "HW performance counters"),
        UNDOC_FV,
        NV_PERM,
        "Same GPU performance counters as ncu; blocked when the host driver restricts profiling to admin users.",
    ),
    Capability(
        "perf_counter_restriction",
        "Host driver restricts GPU perf counters to admin (RmProfilingAdminOnly)",
        ("driver", "restricted"),
        UNDOC_FV,
        NV_PERM,
        "NVIDIA default since CVE-2018-6260; host driver setting, not changeable from a notebook or custom image.",
    ),
    Capability(
        "driver_version",
        "Host NVIDIA driver version",
        ("driver", "/proc/driver/nvidia/version"),
        DOCUMENTED_PARTIAL,
        DOC_DOCKER,
        "Readable, but the host driver is platform-managed and cannot be changed.",
    ),
    Capability(
        "nsys_preinstalled",
        "Nsight Systems preinstalled",
        ("Nsight Systems", "preinstalled"),
        UNDOC,
        "",
        "Not in the managed environments.",
    ),
    Capability(
        "nsys_install",
        "Nsight Systems rootless install",
        ("Nsight Systems", "rootless install"),
        UNDOC,
        DOC_DOCKER,
        "Unpack NVIDIA's .deb into a user folder, or bake it into a custom image (CLI workloads).",
    ),
    Capability(
        "nsys_timeline",
        "Nsight Systems timeline (cuda,nvtx[,osrt])",
        ("Nsight Systems", "profile timeline"),
        UNDOC_FV,
        DOC_DOCKER,
        "Verified empirically in `databricks air run` CLI jobs (custom image / self-installed nsys; see the nsys recipe). "
        "Interactive sessions can fail "
        "with 'Connection refused' (nsys daemon port is not allowed).",
    ),
    Capability(
        "nsys_gpu_metrics",
        "Nsight Systems --gpu-metrics-devices (HW sampling)",
        ("Nsight Systems", "gpu-metrics"),
        UNDOC_FV,
        NV_PERM,
        "Needs GPU perf counters -> ERR_NVGPUCTRPERM.",
    ),
    Capability("ncu_preinstalled", "Nsight Compute preinstalled", ("Nsight Compute", "preinstalled"), UNDOC, "", ""),
    Capability("ncu_install", "Nsight Compute rootless install", ("Nsight Compute", "rootless install"), UNDOC, "", ""),
    Capability(
        "ncu_metrics",
        "Nsight Compute kernel metrics (HW perf counters)",
        ("Nsight Compute", "kernel metrics"),
        UNDOC_FV,
        NV_PERM,
        "Not available: ERR_NVGPUCTRPERM on every path (notebook and CLI, even as root in a container). Reproduce the "
        "kernel on hardware where you control the driver.",
    ),
    Capability(
        "dcgm",
        "DCGM (dcgmi / nv-hostengine / exporter)",
        ("DCGM", "binaries"),
        UNDOC,
        "",
        "Not in the managed environments; basic fields might work from a user-space install (custom image).",
    ),
    Capability(
        "dcgm_prof",
        "DCGM_FI_PROF_* profiling fields (SM active, tensor active, DRAM active)",
        ("DCGM", "DCGM_FI_PROF"),
        UNDOC,
        NV_PERM,
        "Read the same counters as ncu -> expected blocked.",
    ),
    Capability(
        "root_sudo",
        "Root / passwordless sudo / apt",
        ("privileges", ""),
        UNDOC,
        "",
        "Not documented. CLI (air run) containers run as root with restricted Docker capabilities; see probe.",
    ),
    Capability(
        "linux_caps",
        "Linux capabilities (CAP_SYS_ADMIN / CAP_PERFMON)",
        ("privileges", "Linux capabilities"),
        UNDOC_FV,
        "",
        "Containers do not get CAP_SYS_ADMIN / CAP_PERFMON.",
    ),
    Capability("linux_perf", "Linux perf events (CPU HW counters)", ("privileges", "perf events"), UNDOC, "", ""),
    Capability(
        "device_control",
        "Change clocks / power limit / persistence",
        ("nvidia-smi", "Change clocks"),
        DOCUMENTED_CANT,
        DOC_DOCKER,
        "Host/driver is fully managed by the platform.",
    ),
    Capability(
        "custom_docker",
        "Custom Docker image (e.g. with Nsight / DCGM preinstalled)",
        ("ui", "custom docker"),
        DOCUMENTED_PARTIAL,
        DOC_DOCKER,
        "CLI (`databricks air run`) workloads only, base image databricksruntime/air, < 30 GB; host driver and container "
        "permissions stay platform-controlled.",
    ),
    Capability(
        "tensorboard",
        "TensorBoard inline in notebook (%load_ext tensorboard)",
        ("network", "port 6006"),
        UNDOC,
        DOC_TENSORBOARD,
        "General Databricks docs cover ports 6006-6106; not documented for AI Runtime. Fallback: traces on a UC volume, "
        "view locally (Perfetto/TensorBoard).",
    ),
    Capability(
        "system_tables_gpu",
        "GPU utilization in system tables",
        ("ui", "system tables"),
        DOCUMENTED_CANT,
        DOC_SYS_COMPUTE,
        "system.compute.node_timeline has no GPU columns / no serverless rows. Only billing: system.billing.usage "
        "(billing column product_features.serverless_gpu). Workaround: notebook 04 exports MLflow metrics to Delta.",
    ),
    Capability(
        "multi_gpu_notebook",
        "Multi-GPU in a notebook (@distributed)",
        ("ui", "multi-gpu"),
        DOCUMENTED_PARTIAL,
        DOC_DIST,
        "`from databricks.air import distributed` (databricks-sdk-air). A10 notebooks are single-GPU; multi-GPU notebooks "
        "need 8xH100/8xB300; multi-node (incl. A10) is CLI only.",
    ),
    Capability(
        "loopback_ports",
        "Loopback ports for local daemons (3000-3999 vs random high ports)",
        ("network", "Loopback"),
        UNDOC_FV,
        "",
        "Interactive sessions allow loopback only on a restricted port range; tools whose daemon picks a random high "
        "port (e.g. nsys) get 'Connection refused'.",
    ),
    Capability("egress", "Network egress (PyPI / NVIDIA downloads)", ("network", "Egress"), UNDOC, "", ""),
    Capability("host_cpu", "Usable CPUs / RAM (dataloader budget)", ("host", ""), UNDOC, "", ""),
]

BY_ID = {c.id: c for c in CAPABILITIES}


def capability_id_for(category: str, capability: str) -> str | None:
    """Map a probe row to a capability id (most specific substring match wins)."""
    best, best_len = None, -1
    for c in CAPABILITIES:
        cat, sub = c.match
        if cat == category and sub.lower() in capability.lower() and len(sub) > best_len:
            best, best_len = c.id, len(sub)
    return best


def annotate_rows(rows: Iterable[dict]) -> list[dict]:
    """Add capability_id + documented slots to probe rows (dicts with category/capability/status)."""
    out = []
    for r in rows:
        cid = capability_id_for(r.get("category", ""), r.get("capability", ""))
        c = BY_ID.get(cid) if cid else None
        out.append(
            {
                **r,
                "capability_id": cid or "",
                "doc_status": c.doc_status if c else PENDING,
                "doc_url": c.doc_url if c else "",
                "doc_note": c.doc_note if c else "",
            }
        )
    return out


def matrix(rows: Iterable[dict]) -> list[dict]:
    """One row per capability id: documented slot + aggregated empirical result (worst status wins)."""
    rank = {"CAN'T": 0, "PARTIAL": 1, "UNKNOWN": 2, "CAN": 3}
    emp: dict[str, dict] = {}
    for r in annotate_rows(rows):
        cid = r["capability_id"]
        if not cid:
            continue
        cur = emp.get(cid)
        if cur is None or rank.get(r["status"], 2) < rank.get(cur["status"], 2):
            emp[cid] = r
    res = []
    for c in CAPABILITIES:
        e = emp.get(c.id)
        res.append(
            {
                "capability_id": c.id,
                "capability": c.label,
                "doc_status": c.doc_status,
                "doc_url": c.doc_url,
                "doc_note": c.doc_note,
                "empirical_status": e["status"] if e else "NOT_PROBED",
                "empirical_detail": (e.get("detail") or "")[:300] if e else "",
            }
        )
    return res

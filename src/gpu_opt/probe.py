"""Fail-safe capability probes for serverless GPU (what profiling tooling actually works).

Every probe returns a ``ProbeResult`` and never raises. Subprocesses always have timeouts.
Pure helpers (``classify_profiler_output``, ``parse_kv_lines``, ``pick_latest_package``) are
unit-tested locally.
"""

from __future__ import annotations

import gzip
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import textwrap
import time
import urllib.request
from dataclasses import asdict, dataclass

CAN, CANT, PARTIAL, UNKNOWN = "CAN", "CAN'T", "PARTIAL", "UNKNOWN"


@dataclass
class ProbeResult:
    category: str
    capability: str
    status: str
    detail: str
    evidence: str = ""
    duration_s: float = 0.0

    def as_row(self) -> dict:
        d = asdict(self)
        d["evidence"] = (d["evidence"] or "")[:4000]
        d["detail"] = (d["detail"] or "")[:1000]
        return d


# ---------------------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------------------
PERM_PATTERNS = (
    "ERR_NVGPUCTRPERM",
    "CUPTI_ERROR_INSUFFICIENT_PRIVILEGES",
    "INSUFFICIENT_PRIVILEGES",
    "does not have permission to access NVIDIA GPU Performance Counters",
    "RestrictProfilingToAdminUsers",
    "Insufficient privilege",
)


def classify_profiler_output(text: str, returncode: int | None) -> tuple[str, str]:
    """Classify ncu/nsys/CUPTI output into (status, reason)."""
    t = text or ""
    for p in PERM_PATTERNS:
        if p.lower() in t.lower():
            return CANT, f"performance counters blocked ({p})"
    if returncode is None:
        return UNKNOWN, "timed out / did not run"
    if returncode == 127 or "not found" in t.lower() and "command" in t.lower():
        return CANT, "binary not found"
    if returncode == 0:
        return CAN, "ran successfully"
    return PARTIAL, f"exit code {returncode}"


def classify_cupti_counter_output(text: str, returncode: int | None) -> tuple[str, str]:
    """A run that exits 0 is NOT proof counters work: require counter values in the exported trace."""
    status, reason = classify_profiler_output(text, returncode)
    if status == CANT:
        return status, reason
    m = re.search(r"COUNTER_VALUES_FOUND (\S+)", text or "")
    if m and m.group(1) != "none":
        return CAN, f"counter values recorded: {m.group(1)}"
    if m:
        return CANT, "ran, but no counter values recorded (counters silently unavailable)"
    return (UNKNOWN if returncode is None else PARTIAL), f"could not verify counter values ({reason})"


CAP_BITS = {"CAP_SYS_ADMIN": 21, "CAP_SYS_PTRACE": 19, "CAP_PERFMON": 38, "CAP_SYS_RESOURCE": 24}


def decode_capabilities(status_text: str, field: str = "CapEff") -> dict[str, bool]:
    """Decode selected Linux capabilities from /proc/self/status (hex bitmask)."""
    m = re.search(rf"^{field}:\s*([0-9a-fA-F]+)", status_text or "", re.M)
    mask = int(m.group(1), 16) if m else 0
    return {name: bool(mask & (1 << bit)) for name, bit in CAP_BITS.items()}


def parse_kv_lines(text: str, sep: str = ":") -> dict[str, str]:
    out = {}
    for line in (text or "").splitlines():
        if sep in line:
            k, v = line.split(sep, 1)
            out[k.strip()] = v.strip()
    return out


def _version_tuple(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", s))


def pick_latest_package(packages_text: str, name_regex: str) -> tuple[str, str] | None:
    """From a Debian ``Packages`` index, return (package, filename) of the highest version
    whose Package name matches ``name_regex``."""
    best = None
    for stanza in packages_text.split("\n\n"):
        f = parse_kv_lines(stanza)
        pkg, fn, ver = f.get("Package", ""), f.get("Filename", ""), f.get("Version", "")
        if pkg and fn and re.match(name_regex, pkg):
            key = _version_tuple(ver or pkg)
            if best is None or key > best[0]:
                best = (key, pkg, fn)
    return (best[1], best[2]) if best else None


# ---------------------------------------------------------------------------------------
# subprocess helper
# ---------------------------------------------------------------------------------------
def run_cmd(cmd: list[str] | str, timeout: int = 60, env: dict | None = None) -> tuple[int | None, str]:
    """Run a command; returns (returncode or None on timeout/missing, combined output)."""
    try:
        p = subprocess.run(
            cmd,
            shell=isinstance(cmd, str),
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, **(env or {})},
        )
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except FileNotFoundError as e:
        return 127, str(e)
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"") + (e.stderr or b"") if isinstance(e.stdout, bytes) else str(e)
        return None, f"TIMEOUT after {timeout}s: {out!r}"[:2000]
    except Exception as e:  # noqa: BLE001
        return 1, f"{type(e).__name__}: {e}"


def _timed(fn):
    def wrapper(*a, **kw) -> list[ProbeResult]:
        t0 = time.time()
        try:
            res = fn(*a, **kw)
        except Exception as e:  # noqa: BLE001 - probes must never raise
            res = [ProbeResult("probe-error", fn.__name__, UNKNOWN, f"probe crashed: {type(e).__name__}: {e}")]
        res = res if isinstance(res, list) else [res]
        for r in res:
            r.duration_s = r.duration_s or round(time.time() - t0, 2)
        return res

    wrapper.__name__ = fn.__name__
    return wrapper


def _read(path: str, limit: int = 20000) -> str | None:
    try:
        with open(path) as f:
            return f.read(limit)
    except Exception:  # noqa: BLE001
        return None


# Small CUDA workload used by nsys/ncu/CUPTI probes.
TINY_CUDA_SCRIPT = textwrap.dedent(
    """
    import torch
    x = torch.randn(2048, 2048, device="cuda")
    for _ in range(5):
        y = x @ x
    torch.cuda.synchronize()
    print("TINY_OK", float(y.sum()))
    """
)


def _write_tiny_script(path: str = "/tmp/gpu_opt_tiny.py") -> str:
    with open(path, "w") as f:
        f.write(TINY_CUDA_SCRIPT)
    return path


# ---------------------------------------------------------------------------------------
# probes
# ---------------------------------------------------------------------------------------
@_timed
def probe_system() -> list[ProbeResult]:
    osr = parse_kv_lines(_read("/etc/os-release") or "", "=")
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    mem = parse_kv_lines(_read("/proc/meminfo") or "")
    cg_cpu = _read("/sys/fs/cgroup/cpu.max") or ""
    cg_mem = _read("/sys/fs/cgroup/memory.max") or ""
    detail = (
        f"OS={osr.get('PRETTY_NAME', '?').strip(chr(34))} kernel={os.uname().release} python={sys.version.split()[0]} "
        f"usable_cpus={cpus} MemTotal={mem.get('MemTotal', '?')} cgroup_cpu.max={cg_cpu.strip()} "
        f"cgroup_mem.max={cg_mem.strip()}"
    )
    return [
        ProbeResult("host", "OS / CPU / RAM visible", CAN, detail, evidence=f"cpus={cpus}"),
        ProbeResult(
            "host",
            "Dataloader CPU budget (usable CPUs)",
            CAN if (cpus or 0) >= 4 else PARTIAL,
            f"{cpus} CPUs usable -> start num_workers around {max(1, (cpus or 2) - 2)}",
        ),
    ]


@_timed
def probe_privileges() -> list[ProbeResult]:
    euid = os.geteuid() if hasattr(os, "geteuid") else -1
    rc, out = run_cmd(["sudo", "-n", "true"], timeout=10)
    paranoid = (_read("/proc/sys/kernel/perf_event_paranoid") or "").strip()
    _, id_out = run_cmd(["id"], timeout=10)
    status_txt = _read("/proc/self/status") or ""
    cap_lines = "\n".join(line for line in status_txt.splitlines() if line.startswith("Cap"))
    caps = decode_capabilities(status_txt)
    apt = shutil.which("apt-get")
    dpkg_writable = os.access("/var/lib/dpkg", os.W_OK)
    extra = [
        ProbeResult("privileges", "Process identity (id)", CAN, id_out.strip()[:300], id_out),
        ProbeResult(
            "privileges",
            "Linux capabilities (CAP_SYS_ADMIN / CAP_PERFMON in CapEff)",
            CAN if (caps["CAP_SYS_ADMIN"] or caps["CAP_PERFMON"]) else CANT,
            ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in caps.items()),
            cap_lines,
        ),
        ProbeResult(
            "privileges",
            "Install system packages (apt-get)",
            CAN if (apt and (euid == 0 or rc == 0) and dpkg_writable) else CANT,
            f"apt-get={apt} euid={euid} sudo_rc={rc} /var/lib/dpkg writable={dpkg_writable}",
        ),
    ]
    return extra + [
        ProbeResult("privileges", "Running as root (euid 0)", CAN if euid == 0 else CANT, f"euid={euid}"),
        ProbeResult("privileges", "Passwordless sudo", CAN if rc == 0 else CANT, f"rc={rc}", out[:500]),
        ProbeResult(
            "privileges",
            "Linux perf events (CPU HW counters)",
            CAN if paranoid in ("-1", "0", "1") else (CANT if paranoid else UNKNOWN),
            f"perf_event_paranoid={paranoid or 'unreadable'}",
        ),
    ]


QUERY_FIELDS = [
    "name",
    "driver_version",
    "compute_cap",
    "memory.total",
    "memory.used",
    "utilization.gpu",
    "utilization.memory",
    "power.draw",
    "power.limit",
    "power.max_limit",
    "clocks.sm",
    "clocks.max.sm",
    "clocks.mem",
    "temperature.gpu",
    "pstate",
    "clocks_event_reasons.active",
    "persistence_mode",
    "mig.mode.current",
    "pcie.link.gen.current",
    "pcie.link.width.current",
]


@_timed
def probe_nvidia_smi() -> list[ProbeResult]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return [ProbeResult("nvidia-smi", "nvidia-smi binary", CANT, "not on PATH")]
    res = []
    rc, out = run_cmd([smi], timeout=30)
    res.append(ProbeResult("nvidia-smi", "nvidia-smi (summary)", CAN if rc == 0 else CANT, f"rc={rc}", out))
    ok_fields, bad_fields, values = [], [], {}
    for f in QUERY_FIELDS:  # one at a time so a single unsupported field doesn't hide others
        rc, out = run_cmd([smi, f"--query-gpu={f}", "--format=csv,noheader"], timeout=20)
        if rc == 0 and "not supported" not in out.lower() and "invalid" not in out.lower():
            ok_fields.append(f)
            values[f] = out.strip()
        else:
            bad_fields.append(f)
    res.append(
        ProbeResult(
            "nvidia-smi",
            "nvidia-smi --query-gpu fields",
            CAN if not bad_fields else PARTIAL,
            f"{len(ok_fields)}/{len(QUERY_FIELDS)} fields readable; unsupported: {bad_fields}",
            "\n".join(f"{k}={v}" for k, v in values.items()),
        )
    )
    rc, out = run_cmd([smi, "-q", "-d", "PERFORMANCE,CLOCK,POWER"], timeout=30)
    res.append(ProbeResult("nvidia-smi", "nvidia-smi -q -d PERFORMANCE,CLOCK,POWER", CAN if rc == 0 else CANT, f"rc={rc}", out))
    rc, out = run_cmd([smi, "-q"], timeout=30)
    virt = re.search(r"Virtualization Mode\s*:\s*(.+)", out or "")
    res.append(
        ProbeResult(
            "nvidia-smi",
            "GPU virtualization / passthrough mode",
            CAN if rc == 0 else UNKNOWN,
            f"Virtualization Mode: {virt.group(1).strip() if virt else 'n/a'}",
        )
    )
    res.append(
        ProbeResult(
            "nvidia-smi",
            "Change clocks / power limit / persistence (nvidia-smi -lgc/-pl/-pm)",
            CANT,
            "Not attempted: requires root; on managed serverless GPU clocks/power are platform-controlled. "
            "Treat as CAN'T (verify: privileges probe shows euid != 0 and no sudo).",
        )
    )
    return res


@_timed
def probe_nvml() -> list[ProbeResult]:
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        drv = pynvml.nvmlSystemGetDriverVersion()
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        power = pynvml.nvmlDeviceGetPowerUsage(h) / 1000
        res = [
            ProbeResult(
                "NVML",
                "pynvml device queries (util, mem, power, clocks, temp)",
                CAN,
                f"{name} driver={drv} util={util.gpu}% power={power:.0f}W",
            )
        ]
        fn = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None) or getattr(
            pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None
        )
        try:
            mask = fn(h) if fn else None
            res.append(ProbeResult("NVML", "Clock throttle / event reasons", CAN if fn else CANT, f"mask={mask}"))
        except Exception as e:  # noqa: BLE001
            res.append(ProbeResult("NVML", "Clock throttle / event reasons", CANT, str(e)))
        try:
            sup = pynvml.nvmlGpmQueryDeviceSupport(h)
            ok = bool(getattr(sup, "isSupportedDevice", 0))
            res.append(
                ProbeResult(
                    "NVML",
                    "GPM metrics (SM activity / tensor util without admin; Hopper+)",
                    CAN if ok else CANT,
                    "supported" if ok else "not supported on this GPU (expected on A10/Ampere)",
                )
            )
        except Exception as e:  # noqa: BLE001
            res.append(ProbeResult("NVML", "GPM metrics (Hopper+)", CANT, f"{type(e).__name__}: {e}"))
        try:
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
            res.append(ProbeResult("NVML", "Per-process GPU memory (running processes)", CAN, f"{len(procs)} procs visible"))
        except Exception as e:  # noqa: BLE001
            res.append(ProbeResult("NVML", "Per-process GPU memory", CANT, str(e)))
        return res
    except Exception as e:  # noqa: BLE001
        return [ProbeResult("NVML", "pynvml import/init", CANT, f"{type(e).__name__}: {e}")]


@_timed
def probe_driver_proc() -> list[ProbeResult]:
    ver = _read("/proc/driver/nvidia/version")
    params = _read("/proc/driver/nvidia/params")
    res = [
        ProbeResult("driver", "/proc/driver/nvidia/version", CAN if ver else CANT, (ver or "unreadable").strip()[:300]),
    ]
    if params:
        prof_lines = "\n".join(line for line in params.splitlines() if "profiling" in line.lower())
        res.append(
            ProbeResult(
                "driver", "grep -i Profiling /proc/driver/nvidia/params", CAN, prof_lines or "no matching lines", prof_lines
            )
        )
        kv = parse_kv_lines(params)
        admin_only = kv.get("RmProfilingAdminOnly")
        res.append(
            ProbeResult(
                "driver",
                "Perf counters restricted to admin (NVreg_RestrictProfilingToAdminUsers)",
                CANT if admin_only == "1" else (CAN if admin_only == "0" else UNKNOWN),
                f"RmProfilingAdminOnly={admin_only} (1 => non-root users cannot read GPU perf counters)",
                params[:2000],
            )
        )
    else:
        res.append(ProbeResult("driver", "/proc/driver/nvidia/params", UNKNOWN, "unreadable"))
    return res


@_timed
def probe_torch_cuda() -> list[ProbeResult]:
    try:
        import torch

        if not torch.cuda.is_available():
            return [ProbeResult("CUDA", "torch.cuda.is_available()", CANT, f"torch={torch.__version__}")]
        p = torch.cuda.get_device_properties(0)
        detail = (
            f"torch={torch.__version__} cuda={torch.version.cuda} cudnn={torch.backends.cudnn.version()} "
            f"device={p.name} cc={p.major}.{p.minor} SMs={p.multi_processor_count} mem={p.total_memory / 2**30:.1f}GiB "
            f"bf16={torch.cuda.is_bf16_supported()}"
        )
        return [ProbeResult("CUDA", "PyTorch CUDA runtime", CAN, detail)]
    except Exception as e:  # noqa: BLE001
        return [ProbeResult("CUDA", "PyTorch import", CANT, f"{type(e).__name__}: {e}")]


@_timed
def probe_cupti_tracing() -> list[ProbeResult]:
    """torch.profiler kernel tracing (CUPTI Activity API) - does not need counter permissions."""
    try:
        import torch
        from torch.profiler import ProfilerActivity, profile

        x = torch.randn(1024, 1024, device="cuda")
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(3):
                x = x @ x
            torch.cuda.synchronize()
        evts = [e for e in prof.events() if getattr(e, "device_type", None) is not None and "CUDA" in str(e.device_type)]
        n = len(evts)
        return [
            ProbeResult(
                "CUPTI",
                "torch.profiler CUDA kernel tracing (CUPTI activity API)",
                CAN if n > 0 else PARTIAL,
                f"{n} CUDA-side events captured",
            )
        ]
    except Exception as e:  # noqa: BLE001
        return [ProbeResult("CUPTI", "torch.profiler CUDA tracing", CANT, f"{type(e).__name__}: {e}")]


@_timed
def probe_cupti_counters() -> list[ProbeResult]:
    """CUPTI range-profiler HW counters through torch.profiler experimental config (subprocess)."""
    script = textwrap.dedent(
        """
        import torch
        from torch.profiler import profile, ProfilerActivity
        from torch._C._profiler import _ExperimentalConfig
        cfg = _ExperimentalConfig(profiler_metrics=["kineto__cuda_core_flops", "sm__inst_executed.sum"],
                                  profiler_measure_per_kernel=True)
        x = torch.randn(1024, 1024, device="cuda")
        with profile(activities=[ProfilerActivity.CUDA], experimental_config=cfg) as p:
            for _ in range(3):
                x = x @ x
            torch.cuda.synchronize()
        p.export_chrome_trace("/tmp/gpu_opt_cupti_counters.json")
        txt = open("/tmp/gpu_opt_cupti_counters.json").read()
        hits = [m for m in ("kineto__cuda_core_flops", "sm__inst_executed") if m in txt]
        print("COUNTER_VALUES_FOUND", ",".join(hits) or "none")
        """
    )
    path = "/tmp/gpu_opt_cupti_counters.py"
    with open(path, "w") as f:
        f.write(script)
    rc, out = run_cmd([sys.executable, path], timeout=180)
    status, reason = classify_cupti_counter_output(out, rc)
    return [ProbeResult("CUPTI", "CUPTI HW performance counters (range profiler)", status, reason, out)]


# --- Nsight install (no root): download .deb from NVIDIA apt repos and extract ----------------
def _repo_ids() -> tuple[str, str, str]:
    osr = parse_kv_lines(_read("/etc/os-release") or "", "=")
    ver = osr.get("VERSION_ID", "22.04").strip('"').replace(".", "")
    distro = f"ubuntu{ver}"
    machine = os.uname().machine
    devtools_arch = "arm64" if machine in ("aarch64", "arm64") else "amd64"
    cuda_arch = "sbsa" if machine in ("aarch64", "arm64") else "x86_64"
    return distro, devtools_arch, cuda_arch


def _fetch(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "gpu-opt-probe"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed NVIDIA https URLs
        return r.read()


def _extract_deb(deb_path: str, dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    if shutil.which("dpkg-deb"):
        rc, out = run_cmd(["dpkg-deb", "-x", deb_path, dest], timeout=600)
        if rc == 0:
            return
    with open(deb_path, "rb") as f:  # minimal 'ar' reader
        data = f.read()
    if not data.startswith(b"!<arch>\n"):
        raise RuntimeError("not an ar archive")
    pos = 8
    while pos < len(data):
        hdr = data[pos : pos + 60]
        name = hdr[:16].decode().strip().rstrip("/")
        size = int(hdr[48:58].decode().strip())
        body = data[pos + 60 : pos + 60 + size]
        pos += 60 + size + (size % 2)
        if name.startswith("data.tar"):
            if name.endswith(".zst"):
                tmp = os.path.join(dest, name)
                with open(tmp, "wb") as t:
                    t.write(body)
                rc, out = run_cmd(["tar", "--zstd", "-xf", tmp, "-C", dest], timeout=600)
                os.remove(tmp)
                if rc != 0:
                    raise RuntimeError(f"zstd extract failed: {out[:300]}")
            else:
                with tarfile.open(fileobj=io.BytesIO(body)) as tf:
                    tf.extractall(dest)  # noqa: S202 - trusted NVIDIA package
            return
    raise RuntimeError("data.tar.* not found in .deb")


def _find_binary(root: str, name: str) -> str | None:
    """Find an executable ``name`` under ``root``; prefer a ``.../bin/<name>`` launcher."""
    hits = []
    for dirpath, _, files in os.walk(root):
        if name in files:
            p = os.path.join(dirpath, name)
            if os.path.isfile(p) and os.access(p, os.X_OK):
                hits.append(p)
    if not hits:
        return None
    hits.sort(key=lambda p: (not p.endswith(f"/bin/{name}"), len(p)))
    return hits[0]


def install_nsight(tool: str, dest_root: str = "/tmp/nsight", timeout: int = 900) -> tuple[str | None, str]:
    """Best-effort, rootless install of nsys ('nsys') or ncu ('ncu'). Returns (binary, log)."""
    distro, dt_arch, cuda_arch = _repo_ids()
    if tool == "nsys":
        base = f"https://developer.download.nvidia.com/devtools/repos/{distro}/{dt_arch}/"
        regex = r"^nsight-systems-cli-\d"
    else:
        base = f"https://developer.download.nvidia.com/compute/cuda/repos/{distro}/{cuda_arch}/"
        regex = r"^nsight-compute-\d"
    log = [f"repo={base}"]
    try:
        idx = gzip.decompress(_fetch(base + "Packages.gz", timeout=60)).decode("utf-8", "replace")
        picked = pick_latest_package(idx, regex)
        if not picked:
            return None, "\n".join(log + ["no matching package"])
        pkg, fn = picked
        url = base + fn.lstrip("./")
        log.append(f"downloading {pkg}: {url}")
        deb = os.path.join("/tmp", os.path.basename(fn))
        t0 = time.time()
        with urllib.request.urlopen(url, timeout=timeout) as r, open(deb, "wb") as f:  # noqa: S310
            shutil.copyfileobj(r, f, length=8 * 2**20)
        log.append(f"downloaded {os.path.getsize(deb) / 1e6:.0f} MB in {time.time() - t0:.0f}s")
        dest = os.path.join(dest_root, tool)
        _extract_deb(deb, dest)
        os.remove(deb)
        b = _find_binary(dest, tool)
        log.append(f"binary={b}")
        return b, "\n".join(log)
    except Exception as e:  # noqa: BLE001
        log.append(f"install failed: {type(e).__name__}: {e}")
        return None, "\n".join(log)


def _locate(tool: str) -> str | None:
    p = shutil.which(tool)
    if p:
        return p
    for pattern_root in ("/usr/local/cuda/bin", "/opt/nvidia", "/usr/local", "/tmp/nsight"):
        if os.path.isdir(pattern_root):
            b = _find_binary(pattern_root, tool)
            if b:
                return b
    return None


@_timed
def probe_nsys(try_install: bool = True) -> list[ProbeResult]:
    res = []
    b = _locate("nsys")
    res.append(ProbeResult("Nsight Systems", "nsys preinstalled on image", CAN if b else CANT, b or "not found"))
    if not b and try_install:
        b, log = install_nsight("nsys")
        res.append(
            ProbeResult(
                "Nsight Systems", "nsys rootless install (NVIDIA .deb extracted to /tmp)", CAN if b else CANT, b or "failed", log
            )
        )
    if not b:
        return res
    script = _write_tiny_script()
    rc, out = run_cmd([b, "status", "-e"], timeout=60)
    res.append(ProbeResult("Nsight Systems", "nsys status -e (environment check)", CAN if rc == 0 else PARTIAL, f"rc={rc}", out))
    # Try progressively lighter configs: OS-runtime tracing / CPU sampling need extra kernel features.
    attempts = [
        ("cuda,nvtx,osrt", []),
        ("cuda,nvtx", ["--sample=none", "--cpuctxsw=none"]),
        ("cuda", ["--sample=none", "--cpuctxsw=none", "--backtrace=none"]),
    ]
    logs, ok_cfg = [], None
    tmp_env = {"TMPDIR": "/tmp"}
    for i, (trace, extra) in enumerate(attempts):
        outp = f"/tmp/gpu_opt_nsys_{i}"
        cmd = [b, "profile", "-t", trace, *extra, "--force-overwrite=true", "-o", outp, sys.executable, script]
        rc, out = run_cmd(cmd, timeout=150, env=tmp_env)
        logs.append(f"$ {' '.join(cmd[1:-2])}\nrc={rc}\n{out[-1500:]}")
        if os.path.exists(outp + ".nsys-rep"):
            ok_cfg = f"-t {trace} {' '.join(extra)}".strip()
            break
    evidence = "\n\n".join(logs)
    if ok_cfg:
        status, reason = CAN, f"timeline captured (.nsys-rep written) with `{ok_cfg}`"
    else:
        status, reason = classify_profiler_output(evidence, rc)
        if status == CAN:
            status, reason = PARTIAL, "nsys exited but no .nsys-rep was written"
        if "connection refused" in evidence.lower():
            reason += " ('Connection refused' from nsys session daemon)"
    res.append(ProbeResult("Nsight Systems", "nsys profile timeline (cuda,nvtx[,osrt])", status, reason, evidence))
    rc, out = run_cmd(
        [
            b,
            "profile",
            "--gpu-metrics-devices=all",
            "--force-overwrite=true",
            "-o",
            "/tmp/gpu_opt_nsys_gm",
            sys.executable,
            script,
        ],
        timeout=300,
    )
    status, reason = classify_profiler_output(out, rc)
    if "gpu-metrics" in out.lower() and ("not supported" in out.lower() or "permission" in out.lower()):
        status, reason = CANT, "GPU metrics sampling unavailable (needs perf-counter access)"
    res.append(ProbeResult("Nsight Systems", "nsys --gpu-metrics-devices (HW counter sampling)", status, reason, out))
    return res


@_timed
def probe_ncu(try_install: bool = True) -> list[ProbeResult]:
    res = []
    b = _locate("ncu")
    res.append(ProbeResult("Nsight Compute", "ncu preinstalled on image", CAN if b else CANT, b or "not found"))
    if not b and try_install:
        b, log = install_nsight("ncu")
        res.append(
            ProbeResult(
                "Nsight Compute", "ncu rootless install (NVIDIA .deb extracted to /tmp)", CAN if b else CANT, b or "failed", log
            )
        )
    if not b:
        return res
    script = _write_tiny_script()
    rc, out = run_cmd(
        [b, "--metrics", "sm__throughput.avg.pct_of_peak_sustained_elapsed", "-c", "1", sys.executable, script], timeout=300
    )
    status, reason = classify_profiler_output(out, rc)
    if status == CAN and "==PROF==" in out and "sm__throughput" not in out:
        status, reason = PARTIAL, "ran but no metric rows"
    res.append(ProbeResult("Nsight Compute", "ncu kernel metrics (HW perf counters)", status, reason, out))
    return res


@_timed
def probe_dcgm() -> list[ProbeResult]:
    res = []
    dcgmi = shutil.which("dcgmi")
    host = shutil.which("nv-hostengine")
    res.append(
        ProbeResult("DCGM", "dcgmi / nv-hostengine binaries", CAN if dcgmi else CANT, f"dcgmi={dcgmi} nv-hostengine={host}")
    )
    if dcgmi:
        rc, out = run_cmd([dcgmi, "discovery", "-l"], timeout=30)
        res.append(ProbeResult("DCGM", "dcgmi discovery (hostengine reachable)", CAN if rc == 0 else CANT, f"rc={rc}", out))
        rc, out = run_cmd([dcgmi, "dmon", "-e", "1002,1004,1005", "-c", "3"], timeout=30)
        st, reason = classify_profiler_output(out, rc)
        res.append(ProbeResult("DCGM", "DCGM_FI_PROF_* (SM active, tensor active, DRAM active)", st, reason, out))
    else:
        res.append(
            ProbeResult(
                "DCGM",
                "DCGM_FI_PROF_* (SM active, tensor active, DRAM active)",
                CANT,
                "not attempted: no DCGM in image; PROF fields read the same GPU perf counters as ncu "
                "(blocked when RmProfilingAdminOnly=1)",
            )
        )
    rc, out = run_cmd("curl -s -m 3 http://localhost:9400/metrics | head -5", timeout=10)
    res.append(
        ProbeResult(
            "DCGM",
            "dcgm-exporter endpoint (localhost:9400)",
            CAN if rc == 0 and "DCGM_FI" in out else CANT,
            "exporter reachable" if "DCGM_FI" in out else "no exporter",
        )
    )
    return res


@_timed
def probe_egress() -> list[ProbeResult]:
    res = []
    for name, url in [
        ("PyPI", "https://pypi.org/simple/pip/"),
        ("NVIDIA dev downloads", "https://developer.download.nvidia.com/compute/cuda/repos/"),
        ("Ultralytics assets (GitHub)", "https://github.com/ultralytics/assets/releases"),
    ]:
        try:
            _fetch(url, timeout=10)
            res.append(ProbeResult("network", f"Egress to {name}", CAN, url))
        except Exception as e:  # noqa: BLE001
            res.append(ProbeResult("network", f"Egress to {name}", CANT, f"{type(e).__name__}: {e}"))
    return res


def _loopback_ok(port: int) -> tuple[bool, str]:
    import socket

    try:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(1)
        cli = socket.create_connection(("127.0.0.1", port), timeout=3)
        conn, _ = srv.accept()
        conn.close()
        cli.close()
        srv.close()
        return True, "bind+connect ok"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


@_timed
def probe_loopback_ports() -> list[ProbeResult]:
    """TensorBoard (6006) / nsys-daemon style local ports. Only tests loopback, not the notebook UI proxy."""
    res = []
    for port, why in [
        (6006, "TensorBoard default"),
        (3000, "AI Runtime-allowed range 3000-3999"),
        (45555, "random high port (nsys-like)"),
    ]:
        ok, detail = _loopback_ok(port)
        res.append(
            ProbeResult(
                "network",
                f"Loopback listen/connect on port {port} ({why}) - TensorBoard / daemon feasibility",
                CAN if ok else CANT,
                detail + " (inline TensorBoard UI proxying is not tested; fallback: view traces locally)",
            )
        )
    return res


@_timed
def probe_mlflow_system_metrics() -> list[ProbeResult]:
    try:
        import mlflow
        import psutil  # noqa: F401

        mlflow.enable_system_metrics_logging()
        return [
            ProbeResult("MLflow", "mlflow.enable_system_metrics_logging (GPU via pynvml)", CAN, f"mlflow={mlflow.__version__}")
        ]
    except Exception as e:  # noqa: BLE001
        return [ProbeResult("MLflow", "MLflow system metrics", CANT, f"{type(e).__name__}: {e}")]


def run_all(try_install_nsight: bool = True) -> list[ProbeResult]:
    probes = [
        probe_system,
        probe_privileges,
        probe_driver_proc,
        probe_nvidia_smi,
        probe_nvml,
        probe_torch_cuda,
        probe_cupti_tracing,
        probe_cupti_counters,
        lambda: probe_nsys(try_install_nsight),
        lambda: probe_ncu(try_install_nsight),
        probe_dcgm,
        probe_egress,
        probe_loopback_ports,
        probe_mlflow_system_metrics,
    ]
    out: list[ProbeResult] = []
    for p in probes:
        out.extend(p())
    return out

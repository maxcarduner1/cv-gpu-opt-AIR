"""gpu_opt: helpers for profiling and optimizing PyTorch CV workloads on Databricks serverless GPU.

Modules with no GPU / torch dependency (safe to import anywhere, unit tested):
    hw          - A10 / H100 peak specs
    metrics     - MFU, throughput, step breakdown, NVML aggregation
    scorecard   - A10 saturation scorecard + H100 readiness rubric
Modules that lazily import torch / pynvml / mlflow:
    nvml_sampler, profiling, mlflow_utils, workload, inference, probe, uc
"""

__version__ = "0.1.0"

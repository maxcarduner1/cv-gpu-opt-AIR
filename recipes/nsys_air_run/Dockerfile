# Option B: custom image with the Nsight Systems CLI preinstalled - for `databricks air run` CLI workloads only
# (custom images are not available to notebooks). Host driver and container permissions stay platform-controlled,
# so HW counters (ncu / --gpu-metrics-devices) are still unavailable inside this image.
# Base images + push instructions: https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/cli/docker-images
# Pick a tag from https://hub.docker.com/r/databricksruntime/air/tags (CUDA 12 or -cu13 variants). Image must be < 30 GB.
FROM databricksruntime/air:dcs-base-aws-runtime

# NVIDIA devtools apt repo (match the base image's Ubuntu release: ubuntu2204 or ubuntu2404).
RUN echo "deb [trusted=yes] https://developer.download.nvidia.com/devtools/repos/ubuntu2404/amd64/ /" \
      > /etc/apt/sources.list.d/nvidia-devtools.list && \
    apt-get update && apt-get install -y --no-install-recommends nsight-systems-cli && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 nvidia-ml-py psutil

# syntax=docker/dockerfile:1
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /uvx /bin/

# -------------------------
# Core env configuration
# -------------------------
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive
ENV KERAS_BACKEND=jax
ENV JAX_DEFAULT_MATMUL_PRECISION=float32
ENV PYTHONPATH=/workdir/src

# The environment lives outside /workdir, so mounting the repo there does not hide it.
# UV_NO_SYNC makes `uv run` use it as is.
ENV VIRTUAL_ENV=/opt/venv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV UV_PYTHON_DOWNLOADS=never
ENV UV_LINK_MODE=copy
ENV UV_NO_SYNC=1
ENV PATH=/opt/venv/bin:/root/.local/bin:$PATH

# -------------------------
# System dependencies
# -------------------------
# g++ is the host compiler of nvcc, which field_jax uses to compile its CUDA kernels on first use.
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    git \
    libegl1 \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libxcb-cursor0 \
    libxkbcommon0 \
    libdbus-1-3 \
    libfontconfig1 \
    ca-certificates \
    curl \
    wget \
    ssh \
    && rm -rf /var/lib/apt/lists/*

# -------------------------
# Workspace
# -------------------------
WORKDIR /workdir

# Third-party dependencies, in a layer that only depends on the manifests and the lock file.
# uv.lock is not committed: run `uv lock` first on a fresh checkout.
COPY pyproject.toml uv.lock README.md ./
COPY libs/ulmtools-0.1.1-cp37-abi3-manylinux_2_34_x86_64.whl libs/
COPY libs/imagelib/pyproject.toml libs/imagelib/
COPY libs/plotlib/pyproject.toml libs/plotlib/
COPY libs/latextoolkit/pyproject.toml libs/latextoolkit/
COPY libs/storepari/pyproject.toml libs/storepari/
COPY libs/zea/pyproject.toml libs/zea/
COPY field_jax/pyproject.toml field_jax/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-workspace --no-install-package field-jax

# The local packages, installed as editable links into /workdir
COPY libs/ ./libs/
COPY field_jax/ ./field_jax/
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen && uv pip install pytest && uv tool install ruff && uv tool install ty

CMD ["bash"]

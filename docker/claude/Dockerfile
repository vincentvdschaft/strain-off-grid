# The project image (../../Dockerfile) plus Claude Code, to work on this repo
# from the Claude app. Use shell/claude-remote.sh to build and run it.
ARG BASE_IMAGE=strain
FROM ${BASE_IMAGE}

RUN apt-get update && apt-get install -y --no-install-recommends \
    jq \
    less \
    procps \
    ripgrep \
    && rm -rf /var/lib/apt/lists/*

# Installs to /root/.local/bin, which is already on the path. The config files it leaves are
# removed, so the config volume starts empty.
RUN curl -fsSL https://claude.ai/install.sh | bash && claude --version \
    && rm -rf /root/.claude /root/.claude.json

# Keeps the login, settings and sessions in one directory, so one volume persists them
ENV CLAUDE_CONFIG_DIR=/root/.claude

# The repo is mounted from the host and may have a different owner
RUN git config --system --add safe.directory '*'

# Shared server: do not reserve GPU memory up front, and cap what one process can use
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false
ENV XLA_PYTHON_CLIENT_MEM_FRACTION=0.25

# Every command picks the emptiest GPU when it starts. BASH_ENV covers the commands Claude runs,
# .bashrc the interactive shells. PCI_BUS_ID makes CUDA number the GPUs like nvidia-smi.
COPY pick-gpu.sh /usr/local/share/pick-gpu.sh
RUN echo '. /usr/local/share/pick-gpu.sh' >> /root/.bashrc
ENV BASH_ENV=/usr/local/share/pick-gpu.sh
ENV CUDA_DEVICE_ORDER=PCI_BUS_ID

CMD ["claude", "remote-control"]

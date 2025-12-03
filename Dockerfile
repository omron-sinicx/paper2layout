FROM nvidia/cuda:12.2.0-devel-ubuntu22.04

# settings
ENV PATH="/root/.local/bin:$PATH"
ENV SHELL /bin/bash
ENV PYTHONUNBUFFERED 1
ENV UV_TORCH_BACKEND auto

# install packages
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    ca-certificates \
    python3-dev \
    python3-pip \
    python3-venv \
    screen \
    jq
ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh

# clear cache
RUN rm -rf /var/lib/apt/lists/*

# install python packages
ADD . /workspace
WORKDIR /workspace
RUN uv sync --locked

# packaging for development
RUN uv pip install -e . --link-mode=copy

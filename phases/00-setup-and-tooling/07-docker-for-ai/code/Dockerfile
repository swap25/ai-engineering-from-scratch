# Smaller default: runtime. Full toolkit: --build-arg CUDA_VARIANT=devel
ARG CUDA_VARIANT=runtime
FROM nvidia/cuda:12.4.1-${CUDA_VARIANT}-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
    git \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1

RUN python3.12 -m ensurepip --upgrade && python3.12 -m pip install --no-cache-dir --upgrade pip setuptools wheel

RUN python3.12 -m pip install --no-cache-dir \
    torch==2.5.1 \
    torchvision==0.20.1 \
    torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu124

RUN python -m pip install --no-cache-dir \
    numpy \
    pandas \
    scikit-learn \
    matplotlib \
    jupyter \
    transformers \
    datasets \
    accelerate \
    safetensors

# Ubuntu ships blinker via distutils; Flask needs a newer blinker.
RUN python -m pip install --no-cache-dir --ignore-installed blinker flask

WORKDIR /workspace

COPY app.py /workspace/app.py

VOLUME ["/workspace", "/models"]

EXPOSE 8888 5000

CMD ["python", "-m", "flask", "--app", "/workspace/app.py", "run", "--host=0.0.0.0", "--port=5000"]

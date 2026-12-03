FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update -qq && \
    apt-get install -yqq --no-install-recommends \
        python3-pip \
        libxext6 \
        libsm6 \
        ffmpeg && \
    rm -rf /var/lib/apt/lists/*

RUN pip install \
        torch==2.11.0 \
        torchvision==0.26.0 \
        torchaudio==2.11.0 \
        --index-url https://download.pytorch.org/whl/cpu

RUN pip install \
        tqdm==4.66.5 \
        matplotlib==3.9.2 \
        jupyterlab==4.2.5                    

WORKDIR /src

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--notebook-dir=/src", "--allow-root"]

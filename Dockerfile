FROM --platform=linux/amd64 python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    ASL_PROJECT_ROOT=/app \
    ASL_DATASET_ROOT=/app/data/dataset_Aya_ASL \
    ASL_OUTPUT_ROOT=/app/outputs

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml requirements.docker.txt ./
COPY src/ ./src/

RUN python -m pip install --upgrade pip setuptools wheel \
    && pip install -r requirements.docker.txt \
    && pip install --no-deps --no-build-isolation -e .

COPY . .

CMD ["bash"]

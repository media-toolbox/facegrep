FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# build-essential is needed to build insightface if no wheel matches;
# libgl1 / libglib2.0-0 are required by opencv-python at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install insightface onnxruntime opencv-python numpy

COPY filter_person.py ./

ENTRYPOINT ["python", "filter_person.py"]

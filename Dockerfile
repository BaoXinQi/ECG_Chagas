# Match the Python and numerical-library versions used for the DGX experiments.
FROM python:3.10.20-slim-bookworm@sha256:019e31cc1f52e4139d338bca44f27b71339a9da261738fd80fab9cf4595152fc

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

## DO NOT EDIT these 3 lines.
RUN mkdir /challenge
COPY ./ /challenge
WORKDIR /challenge

RUN if [ -f model/pl_model.pt ]; then cp model/pl_model.pt assets/pl_model.pt; fi

RUN python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip check

FROM python:3.11-slim@sha256:d53230baf257e695b3d3096b8bfe47bb24ebde171eb74b9d3c5164cf017849cf
ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 TOKENIZERS_PARALLELISM=false
RUN --mount=type=bind,source=.cache/wheels,target=/wheels,readonly pip install --no-cache-dir /wheels/torch-2.16.0+cpu-cp311-cp311-manylinux_2_28_x86_64.whl
RUN pip install --no-cache-dir transformers==5.27.1 peft==0.22.0 pip-audit
RUN pip install --no-cache-dir --upgrade pip==26.2.0 setuptools==84.1.0
RUN pip check
WORKDIR /work

CMD ["python", "-c", "raise SystemExit('Legacy container serving is retired; use the verified native Gemma host launcher.')"]

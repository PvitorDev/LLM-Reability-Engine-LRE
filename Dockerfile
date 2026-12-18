FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY docker/entrypoint.sh /usr/local/bin/lre-entrypoint
COPY docker/healthcheck.py /usr/local/bin/lre-healthcheck.py

RUN python -m pip install ".[server]" \
    && groupadd --system --gid 10001 lre \
    && useradd --system --uid 10001 --gid lre --no-create-home --shell /usr/sbin/nologin lre \
    && chmod 0555 /usr/local/bin/lre-entrypoint /usr/local/bin/lre-healthcheck.py

USER 10001:10001

ENTRYPOINT ["lre-entrypoint"]
CMD ["lre-server"]

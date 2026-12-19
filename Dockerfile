FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE constraints.txt ./
ENV PIP_CONSTRAINT=/app/constraints.txt PIP_BUILD_CONSTRAINT=/app/constraints.txt
COPY src ./src
COPY docker/entrypoint.sh /usr/local/bin/lre-entrypoint
COPY docker/healthcheck.py /usr/local/bin/lre-healthcheck.py

ARG LRE_OTEL_ENABLED=false
RUN python -m pip install ".[server]" \
    && if [ "$LRE_OTEL_ENABLED" = "true" ]; then python -m pip install ".[server,observability]"; fi \
    && python -c "from importlib import metadata; d = metadata.distribution('llm-reliability-engine'); assert any(str(p).endswith('/licenses/LICENSE') and p.locate().is_file() for p in d.files)" \
    && groupadd --system --gid 10001 lre \
    && useradd --system --uid 10001 --gid lre --no-create-home --shell /usr/sbin/nologin lre \
    && chmod 0555 /usr/local/bin/lre-entrypoint /usr/local/bin/lre-healthcheck.py

USER 10001:10001

ENTRYPOINT ["lre-entrypoint"]
CMD ["lre-server"]

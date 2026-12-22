FROM ghcr.io/astral-sh/uv:0.14-python3.13-trixie-slim@sha256:c6596cb2d83b5631eadfed47fc0e764ff04410627982464a773739d93a8a23a6

# Compile Python bytecode for faster startup (.venv only)
ENV UV_COMPILE_BYTECODE=1
# Use copy mode to avoid issues with file permissions in mixed environments
ENV UV_LINK_MODE=copy
# Prevent Python from writing .pyc files at runtime
ENV PYTHONDONTWRITEBYTECODE=1
ENV MPLCONFIGDIR=/tmp
ENV PORT=8000
ENV PATH="/app/.venv/bin:$PATH"
# Datasets are stored in <CHAP_DATA>/datasets, the volume the API and the worker share
ENV CHAP_DATA=/data

ARG GIT_REVISION=""
ENV GIT_REVISION=${GIT_REVISION}

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt update && apt upgrade -y && \
    apt install -y --no-install-recommends git curl && \
    apt clean && rm -rf /var/lib/apt/lists/* && \
\
    # The same uid and gid as the worker image, so both can write the volumes they share
    groupadd --gid 1002 chap && \
    useradd --uid 1002 --gid 1002 --no-create-home --shell /usr/sbin/nologin chap

WORKDIR /app

COPY --chown=root:root ./pyproject.toml ./uv.lock ./.python-version ./gunicorn.conf.py ./alembic.ini README.md LICENSE ./
COPY --chown=root:root ./chap_core ./chap_core
COPY --chown=root:root ./config ./config
COPY --chown=root:root ./alembic ./alembic

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev && \
    python -m compileall -q chap_core/

# Named volumes copy this on first mount, so the chap user can write to it
RUN mkdir -p /data/datasets && chown chap:chap /data/datasets

HEALTHCHECK CMD curl --fail http://localhost:${PORT}/health || exit 1

USER chap

# gunicorn binds to 0.0.0.0:$PORT and starts $WEB_CONCURRENCY workers (1 when unset) by
# default. Flags here would override those settings, so the deployment sets them instead.
CMD [ \
    "gunicorn", "-c", "gunicorn.conf.py", "-k", "uvicorn.workers.UvicornWorker", "chap_core.rest_api.app:app" \
  ]

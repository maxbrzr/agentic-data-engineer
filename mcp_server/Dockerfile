FROM python:3.12-slim-trixie

# Pinned uv binary (same version as used to create mcp_server/uv.lock).
COPY --from=ghcr.io/astral-sh/uv:0.11.21 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1 \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Dependencies from the server's own small project (mcp_server/pyproject.toml),
# not from the main project.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=mcp_server/uv.lock,target=uv.lock \
    --mount=type=bind,source=mcp_server/pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-editable

COPY mcp_server ./mcp_server

RUN useradd --system --uid 10001 --no-create-home mcp
USER 10001

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000

CMD ["uvicorn", "mcp_server.server:app", "--host", "0.0.0.0", "--port", "8000"]

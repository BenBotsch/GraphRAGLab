# Serving image: the API on a prebuilt index. Build after `grl download` and `grl index`.
# Ollama runs outside the container; point OLLAMA_HOST at it.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev
COPY data ./data

RUN useradd --system --uid 10001 app
USER app
ENV GRL_DATA=/app/data OLLAMA_HOST=http://host.docker.internal:11434
EXPOSE 8000
HEALTHCHECK CMD ["/app/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
CMD ["/app/.venv/bin/grl", "serve", "--host", "0.0.0.0", "--port", "8000"]

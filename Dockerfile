# market-event-radar: scheduler + Telegram bot + static dashboard generator.
# Not financial advice. The tool never places orders.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Europe/Berlin

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

# Default configuration; mount your own files over these (see docker-compose.yml).
COPY config.yaml events.yaml event_history.yaml ./

RUN useradd --create-home --uid 1000 radar \
    && mkdir -p /app/data /app/site \
    && chown -R radar:radar /app
USER radar

VOLUME ["/app/data", "/app/site"]

# `radar serve` writes a heartbeat every minute; `radar health` checks its age.
HEALTHCHECK --interval=2m --timeout=20s --start-period=3m --retries=3 \
    CMD radar health --max-age 300 || exit 1

CMD ["radar", "serve"]

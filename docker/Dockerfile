FROM python:3.12-slim

LABEL maintainer="AI Gateway Lite"
LABEL description="Single-file, zero-dependency AI API gateway"

WORKDIR /app

# Copy the single gateway file
COPY gateway.py .

# Optional: copy config if present
COPY config.example.yaml /app/config.yaml

# Non-root user
RUN useradd --create-home --shell /bin/bash gateway && \
    chown -R gateway:gateway /app
USER gateway

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')" || exit 1

ENTRYPOINT ["python", "gateway.py"]
CMD ["--config", "/app/config.yaml"]

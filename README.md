# AI Gateway Lite

**One file. All models. Zero dependencies.**

A single-file, zero-dependency AI API gateway that routes requests to multiple LLM providers with load balancing, automatic failover, usage tracking, and response caching. Deploy in 10 seconds.

```
pip install nothing
python gateway.py
```

---

## Why?

| Feature | AI Gateway Lite | LiteLLM | OpenRouter |
|---------|:-:|:-:|:-:|
| Single file | **1 file** | 500+ files | SaaS |
| Dependencies | **0** | 50+ | N/A |
| Self-hosted | Yes | Yes | No |
| Setup time | **10 seconds** | Minutes | Minutes |
| OpenAI-compatible | Yes | Yes | Yes |
| Cost | **Free** | Free/Paid | Per-token fee |

## Architecture

```
                         AI Gateway Lite
                    ┌─────────────────────────┐
                    │   ┌─────────────────┐   │
  Client Request    │   │  Auth & Rate    │   │
  (OpenAI format)──>│──>│  Limiter        │   │
                    │   └────────┬────────┘   │
                    │            │             │
                    │   ┌────────▼────────┐   │
                    │   │  Request Cache  │   │      ┌──────────────┐
                    │   │  (LRU + TTL)    │   │  ┌──>│ OpenAI       │
                    │   └────────┬────────┘   │  │   └──────────────┘
                    │            │             │  │   ┌──────────────┐
                    │   ┌────────▼────────┐   │  ├──>│ Anthropic    │
                    │   │  Load Balancer  │   │  │   └──────────────┘
                    │   │  (RR/Weighted/  │───│──┤   ┌──────────────┐
                    │   │   Latency)      │   │  ├──>│ DeepSeek     │
                    │   └────────┬────────┘   │  │   └──────────────┘
                    │            │             │  │   ┌──────────────┐
                    │   ┌────────▼────────┐   │  ├──>│ Ollama       │
                    │   │  Auto Failover  │   │  │   └──────────────┘
                    │   │  + Retry w/     │───│──┤   ┌──────────────┐
                    │   │  Exp. Backoff   │   │  ├──>│ Azure OpenAI │
                    │   └────────┬────────┘   │  │   └──────────────┘
                    │            │             │  │   ┌──────────────┐
                    │   ┌────────▼────────┐   │  └──>│ Google       │
                    │   │  Usage Tracker  │   │      └──────────────┘
                    │   │  (per-key/model)│   │
                    │   └─────────────────┘   │
                    └─────────────────────────┘
```

## Quick Start

### 1. Download

```bash
curl -O https://raw.githubusercontent.com/hzt/ai-gateway-lite/main/gateway.py
```

### 2. Configure

Create `config.yaml` (or `config.json`):

```yaml
server:
  port: 8080

providers:
  - name: openai
    type: openai
    base_url: https://api.openai.com
    api_key: sk-your-openai-key
    models: [gpt-4o, gpt-4o-mini, gpt-3.5-turbo]

  - name: anthropic
    type: anthropic
    base_url: https://api.anthropic.com
    api_key: sk-ant-your-key
    models: [claude-3-opus, claude-3-sonnet, claude-3-haiku]

  - name: deepseek
    type: deepseek
    base_url: https://api.deepseek.com
    api_key: sk-your-deepseek-key
    models: [deepseek-chat, deepseek-coder]
```

### 3. Run

```bash
python gateway.py
```

That's it. Your gateway is live at `http://localhost:8080`.

### 4. Use

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

## Features

### Multi-Provider Routing

Route to **OpenAI**, **Anthropic**, **DeepSeek**, **Ollama**, **Azure OpenAI**, and **Google Gemini** through a single OpenAI-compatible endpoint.

```yaml
providers:
  - name: openai-primary
    type: openai
    base_url: https://api.openai.com
    api_key: ${OPENAI_API_KEY}
    models: [gpt-4o, gpt-4o-mini]
    weight: 3

  - name: openai-backup
    type: openai
    base_url: https://api.openai.com
    api_key: ${OPENAI_BACKUP_KEY}
    models: [gpt-4o, gpt-4o-mini]
    weight: 1
```

### Automatic Failover

If a provider is down, the gateway automatically tries the next one. Retry with exponential backoff is built in.

```yaml
retry:
  max_retries: 2
  base_delay: 0.5    # seconds
  max_delay: 10.0    # seconds
```

### Load Balancing

Three strategies:

| Strategy | Description |
|----------|-------------|
| `round-robin` | Rotate through providers sequentially |
| `weighted` | Route proportionally to provider weights |
| `least-latency` | Prefer the provider with lowest average latency |

```yaml
load_balancing:
  strategy: least-latency
```

### Usage Tracking

Track tokens, cost, and latency per API key, model, and provider.

```bash
curl http://localhost:8080/admin/stats | python -m json.tool
```

```json
{
  "uptime_seconds": 3600.0,
  "global": {
    "total_requests": 1542,
    "total_input_tokens": 482000,
    "total_output_tokens": 215000,
    "total_cost_usd": 4.82,
    "avg_latency_ms": 342.5,
    "p99_latency_ms": 1250.3
  },
  "by_model": { "gpt-4o": { "..." : "..." } },
  "by_api_key": { "key-1": { "..." : "..." } }
}
```

### API Key Authentication

```yaml
auth:
  enabled: true
  keys:
    - my-secret-key-1
    - my-secret-key-2
```

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer my-secret-key-1" \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}'
```

### Rate Limiting

Per-key token-bucket rate limiting:

```yaml
rate_limit:
  enabled: true
  requests_per_minute: 60
```

### Response Caching

In-memory LRU cache with TTL. Identical requests get instant responses:

```yaml
cache:
  enabled: true
  max_size: 256       # max cached responses
  ttl_seconds: 300    # 5 minute TTL
```

### Streaming Support

Full SSE streaming support. Works with any OpenAI-compatible client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="your-key")
for chunk in client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="")
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/v1/chat/completions` | Chat completions (OpenAI-compatible) |
| `GET` | `/v1/models` | List available models |
| `GET` | `/admin/stats` | Usage statistics & provider health |
| `GET` | `/health` | Health check |

## Configuration

### Environment Variables

All config options can be overridden with environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `GATEWAY_HOST` | Bind address | `0.0.0.0` |
| `GATEWAY_PORT` | Listen port | `8080` |
| `GATEWAY_AUTH_ENABLED` | Enable auth | `false` |
| `GATEWAY_AUTH_KEYS` | Comma-separated keys | |
| `GATEWAY_RATE_LIMIT_ENABLED` | Enable rate limiting | `false` |
| `GATEWAY_RATE_LIMIT_RPM` | Requests per minute | `60` |
| `GATEWAY_CACHE_ENABLED` | Enable caching | `false` |
| `GATEWAY_CACHE_MAX_SIZE` | Max cached items | `256` |
| `GATEWAY_CACHE_TTL` | Cache TTL (seconds) | `300` |
| `GATEWAY_LOG_LEVEL` | Log level | `INFO` |

### Common Configurations

**Local Development (Ollama + OpenAI fallback)**

```yaml
server:
  port: 8080

providers:
  - name: ollama-local
    type: ollama
    base_url: http://localhost:11434
    models: [llama3, codellama, mistral]

  - name: openai-fallback
    type: openai
    base_url: https://api.openai.com
    api_key: sk-...
    models: [gpt-4o-mini]

load_balancing:
  strategy: round-robin
```

**Production (Multi-provider with failover)**

```yaml
server:
  port: 8080

auth:
  enabled: true
  keys: [prod-key-1, prod-key-2]

rate_limit:
  enabled: true
  requests_per_minute: 120

cache:
  enabled: true
  max_size: 512
  ttl_seconds: 600

retry:
  max_retries: 3
  base_delay: 1.0

load_balancing:
  strategy: least-latency

providers:
  - name: openai
    type: openai
    base_url: https://api.openai.com
    api_key: sk-...
    models: [gpt-4o, gpt-4o-mini]
    weight: 3
    timeout: 30

  - name: anthropic
    type: anthropic
    base_url: https://api.anthropic.com
    api_key: sk-ant-...
    models: [claude-3-sonnet, claude-3-haiku]
    weight: 2
    timeout: 30

  - name: deepseek
    type: deepseek
    base_url: https://api.deepseek.com
    api_key: sk-...
    models: [deepseek-chat]
    weight: 1
    timeout: 30
```

## Deployment

### Python (Direct)

```bash
python gateway.py --config config.yaml --port 8080
```

### Docker

```bash
docker build -t ai-gateway-lite -f docker/Dockerfile .
docker run -p 8080:8080 -v $(pwd)/config.yaml:/app/config.yaml ai-gateway-lite
```

### Docker One-Liner

```bash
docker run -p 8080:8080 \
  -e GATEWAY_PORT=8080 \
  -e GATEWAY_AUTH_KEYS=my-key \
  -v $(pwd)/config.yaml:/app/config.yaml \
  ai-gateway-lite
```

### systemd

```ini
[Unit]
Description=AI Gateway Lite
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/ai-gateway-lite
ExecStart=/usr/bin/python3 /opt/ai-gateway-lite/gateway.py --config /opt/ai-gateway-lite/config.yaml
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

## Provider Setup Guides

<details>
<summary><strong>OpenAI</strong></summary>

```yaml
- name: openai
  type: openai
  base_url: https://api.openai.com
  api_key: sk-your-key
  models: [gpt-4o, gpt-4o-mini, gpt-3.5-turbo]
```
</details>

<details>
<summary><strong>Anthropic</strong></summary>

```yaml
- name: anthropic
  type: anthropic
  base_url: https://api.anthropic.com
  api_key: sk-ant-your-key
  models: [claude-3-opus, claude-3-sonnet, claude-3-haiku]
```

The gateway automatically converts between OpenAI chat format and Anthropic's messages API.
</details>

<details>
<summary><strong>DeepSeek</strong></summary>

```yaml
- name: deepseek
  type: deepseek
  base_url: https://api.deepseek.com
  api_key: sk-your-key
  models: [deepseek-chat, deepseek-coder]
```
</details>

<details>
<summary><strong>Ollama (Local)</strong></summary>

```yaml
- name: ollama
  type: ollama
  base_url: http://localhost:11434
  models: [llama3, codellama, mistral, phi3]
```

No API key needed. Make sure Ollama is running locally.
</details>

<details>
<summary><strong>Azure OpenAI</strong></summary>

```yaml
- name: azure
  type: azure
  base_url: https://your-resource.openai.azure.com
  api_key: your-azure-key
  models: [gpt-4o, gpt-4o-mini]
  extra:
    api_version: "2024-02-01"
    deployments:
      gpt-4o: my-gpt4o-deployment
      gpt-4o-mini: my-gpt4o-mini-deployment
```
</details>

<details>
<summary><strong>Google Gemini</strong></summary>

```yaml
- name: google
  type: google
  base_url: https://generativelanguage.googleapis.com
  api_key: your-google-api-key
  models: [gemini-1.5-pro, gemini-1.5-flash]
```
</details>

## Requirements

- Python 3.10+
- That's it. No pip install needed.

Optional: `pyyaml` for YAML config support. Without it, use `config.json`.

## License

MIT

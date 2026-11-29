# AI Swarm Engine

Production-ready multi-node AI inference fabric with VRAM pooling, DAG/Judge swarms, distributed MCP, and air-gap enforcement.

**Currently deployed on dual RTX 3050 (6GB each) with LM Studio backend.**

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      CONTROLLER NODE                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │   Router     │  │  Swarm       │  │  Monitor     │          │
│  │  (Port 1235) │◄─│  Engine      │──│  (TUI/Web)   │          │
│  └──────┬───────┘  └──────┬───────┘  └──────────────┘          │
│         │                 │                                      │
│         ▼                 ▼                                      │
│  ┌──────────────────────────────────────┐                       │
│  │       Shared State (SQLite)          │                       │
│  │       Circuit Breakers               │                       │
│  │       MCP Router                     │                       │
│  └──────────────────────────────────────┘                       │
└──────────────────────────┬──────────────────────────────────────┘
                           │ Tailscale / LM Link (Encrypted Mesh)
            ┌───────────────┼───────────────┐
            ▼               ▼               ▼
     ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
     │  WORKER 1   │ │  WORKER 2   │ │  WORKER N   │
     │ (2x RTX 3050)│ │             │ │             │
     │             │ │             │ │             │
     │ lms server  │ │ lms server  │ │ lms server  │
     │ :1234/v1    │ │ :1234/v1    │ │ :1234/v1    │
     │ LM Link     │ │ LM Link     │ │ LM Link     │
     │             │ │             │ │             │
     │ MCP Server  │ │ MCP Server  │ │ MCP Server  │
     │ :8080       │ │ :8080       │ │ :8080       │
     │ Telemetry   │ │ Telemetry   │ │ Telemetry   │
     │ :9090       │ │ :9090       │ │ :9090       │
     └─────────────┘ └─────────────┘ └─────────────┘
```

## Current Working Setup (Dual RTX 3050)

### Hardware
- **GPU 0**: NVIDIA GeForce RTX 3050 (6GB VRAM)
- **GPU 1**: NVIDIA GeForce RTX 3050 (6GB VRAM)
- **Tailscale IP**: `100.92.78.28` (configured as `127.0.0.1` for local testing)

### Loaded Models (5 models × 2 GPUs = 10 instances)
| Model | Size | VRAM | GPU 0 | GPU 1 |
|-------|------|------|-------|-------|
| `liquid/lfm2.5-1.2b` | 1.25 GB | ~1.1 GB | ✅ | ✅ |
| `nemotron-mini-4b-instruct` | 2.41 GB | ~2.2 GB | ✅ | ✅ |
| `parable-granite-4.1-3b-claude-fable-5` | 1.96 GB | ~1.8 GB | ✅ | ✅ |
| `xlam-2-3b-fc-r` | 1.71 GB | ~1.6 GB | ✅ | ✅ |
| `autonomous-loop-studio` | 2.74 GB | ~2.5 GB | ✅ | ✅ |

**Total VRAM used**: ~9.2 GB per GPU (leaves ~1 GB headroom on 6GB cards)

### Services Running
- **Router**: `http://127.0.0.1:1235` (OpenAI-compatible `/v1/models`, `/v1/chat/completions`)
- **LM Studio**: `http://127.0.0.1:1234` (source of truth for models)
- **Web Dashboard**: `http://127.0.0.1:8081` (when monitor runs in web mode)
- **Native Desktop App**: `ai-swarm-engine` (pywebview GUI)

---

## Quick Start

### 1. Prerequisites (One-time)
```bash
# Install LM Studio CLI
curl -fsSL https://lmstudio.ai/install.sh | sh

# Start LM Studio server
lms server start --port 1234

# Load models (run once, persists in LM Studio)
lms load liquid/lfm2.5-1.2b --gpu 0
lms load nemotron-mini-4b-instruct --gpu 0
lms load parable-granite-4.1-3b-claude-fable-5 --gpu 1
lms load xlam-2-3b-fc-r --gpu 0
lms load autonomous-loop-studio --gpu 1
```

### 2. Install AI Swarm Engine
```bash
cd /home/livingroom/JAWBS/ai-swarm-engine

# Create venv with system packages (required for pywebview GTK)
python3 -m venv .venv --system-site-packages
source .venv/bin/activate
pip install -r requirements.txt

# Install CLI wrapper & desktop shortcut
./install_ubuntu.sh
```

### 3. Run

**Native Desktop App (GUI):**
```bash
ai-swarm-engine
# or
python desktop_app.py
```

**Router Only (background):**
```bash
python -m uvicorn router:app --host 127.0.0.1 --port 1235 --log-level info
```

**Terminal UI Monitor:**
```bash
python -m monitor tui
```

**Web Dashboard:**
```bash
python -m monitor web 8081
# Open http://127.0.0.1:8081
```

**Swarm REPL:**
```bash
python -m swarm repl
```

**Run Specific Swarm:**
```bash
python -m swarm run --swarm config/swarms/code-review.yaml --prompt "Review this function"
python -m swarm run --swarm config/swarms/judge-consensus.yaml --prompt "Design a rate limiter"
python -m swarm run --swarm config/swarms/research-analysis.yaml --prompt "Compare RAG vs fine-tuning"
```

---

## Verify Installation

```bash
# Health check
curl -s http://127.0.0.1:1235/health | jq

# List aggregated models (10 instances across 2 GPUs)
curl -s http://127.0.0.1:1235/v1/models | jq

# Test inference
curl -s http://127.0.0.1:1235/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"nemotron-mini-4b-instruct","messages":[{"role":"user","content":"Hello"}],"max_tokens":50}' | jq
```

---

## Key Features Implemented

| Feature | Status | Details |
|---------|--------|---------|
| **VRAM Pooling** | ✅ | Per-GPU async mutex serializes requests; prevents thrashing |
| **JIT Prewarming** | ✅ | 1-token dummy requests to next DAG node while upstream generates |
| **Thermal Load Balancing** | ✅ | Routes to coolest GPU with most free VRAM |
| **Auto Failover** | ✅ | OOM/busy/timeout → fallback model or smaller quant (recursion capped at 2) |
| **Circuit Breakers** | ✅ | Token budget, turn limit, n-gram repetition, thermal, power |
| **Shared State** | ✅ | SQLite artifact store with versioning + WAL mode |
| **Distributed MCP** | ⏳ | Tools execute on designated worker via HTTP over tailnet |
| **Air-Gap Firewall** | ⏳ | nftables rules in `systemd/ai-swarm.nft` (requires sudo) |
| **Native Desktop App** | ✅ | pywebview GUI with fixed JS init race condition |
| **CLI Wrapper** | ✅ | `ai-swarm-engine` in `~/.local/bin` + desktop shortcut |

---

## Desktop App Fix (JS Init Race Condition)

**Problem**: `document.readyState === 'complete'` when pywebview loads `file://` HTML, so `DOMContentLoaded` never fires.

**Solution** (`desktop_app.py:1147-1165`):
```javascript
// Lazy API getter (window.pywebview.api not ready at script load)
let API = null;
function getAPI() { if (!API) API = window.pywebview?.api; return API; }

// Init runs immediately when readyState !== 'loading'
async function init() {
    try {
        window.initRan = true;
        await startTelemetry();
        loadViewData('hardware');
    } catch (e) {
        window.initError = e.message;
    }
}
window.elseBranchRan = (document.readyState !== 'loading');
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
} else {
    init();
}
```

---

## Configuration

### `config.yaml` (Current Working Config)
```yaml
controller:
  bind: "127.0.0.1:1235"
  log_level: "INFO"

nodes:
  - id: "worker1"
    name: "Dual-RTX-3050-Node"
    tailscale_ip: "127.0.0.1"    # Was 100.92.78.28 for tailnet
    lm_link_port: 1234
    mcp_port: 8080
    gpus:
      - id: "gpu0"
        name: "RTX 3050"
        vram_gb: 6
        device_index: 0
      - id: "gpu1"
        name: "RTX 3050"
        vram_gb: 6
        device_index: 1
    models:
      - "liquid/lfm2.5-1.2b"
      - "nemotron-mini-4b-instruct"
      - "parable-granite-4.1-3b-claude-fable-5"
      - "xlam-2-3b-fc-r"
      - "autonomous-loop-studio"
    labels: ["coding", "general"]

router:
  prewarm_enabled: true
  prewarm_tokens: 1
  health_check_interval_sec: 10
  request_timeout_sec: 120
  max_retries: 3
  thermal_throttle_celsius: 80
  vram_safety_margin_gb: 1.0

failover:
  enabled: true
  fallback_models:
    - "liquid/lfm2.5-1.2b"

telemetry:
  port: 9090
  bind: "0.0.0.0"
  collection_interval_sec: 5

shared_state:
  type: "sqlite"
  path: "./data/swarm_state.db"
  wal_mode: true

circuit_breakers:
  max_tokens_per_agent: 8192
  max_turns_per_agent: 20
  repetition_ngram: 4
  repetition_threshold: 0.15
  tdp_limit_watts: 70    # RTX 3050 TDP
  temp_limit_celsius: 83
```

---

## Swarm Definitions (in `config/swarms/`)

### 1. Code Review Pipeline (DAG)
```yaml
# Sequential: analyzer → security → synthesizer
name: "code-review-pipeline"
type: "dag"
nodes:
  - id: "analyzer"
    agent: "code_analyzer"
    model: "deepseek-coder-6.7b"  # Falls back to nemotron-mini-4b-instruct
    prompt_template: "Analyze: {{input}}"
    output_key: "analysis"
  - id: "security"
    agent: "security_auditor"
    model: "qwen2.5-7b"
    depends_on: ["analyzer"]
    prompt_template: "Security audit: {{analysis}}\nCode: {{input}}"
    output_key: "security"
  - id: "synthesizer"
    agent: "lead_reviewer"
    model: "qwen2.5-7b"
    depends_on: ["security"]
    prompt_template: "Final report: {{security}}"
    output_key: "final_review"
entry_point: "analyzer"
output: "synthesizer.final_review"
```

### 2. Judge Consensus (Parallel)
```yaml
# 3 judges + synthesizer, min 2 agreement
name: "judge-consensus"
type: "judge"
judge:
  judges:
    - id: "judge1"
      model: "qwen2.5-7b"
      node_preference: "worker1"
      system_prompt: "Correctness expert"
    - id: "judge2"
      model: "llama3.1-8b"
      node_preference: "worker1"
      system_prompt: "Security expert"
    - id: "judge3"
      model: "mixtral-8x7b"
      node_preference: "worker2"
      system_prompt: "Architecture expert"
  synthesizer:
    id: "synthesizer"
    model: "qwen2.5-7b"
    system_prompt: "Merge reviews"
  consensus:
    min_agreement: 2
    divergence_action: "escalate"
  prompt_template: "{{user_prompt}}"
```

### 3. Research Analysis (DAG with parallel branches)
```yaml
name: "research-analysis"
type: "dag"
nodes:
  - id: "planner"
    agent: "research_planner"
    model: "qwen2.5-7b"
    prompt_template: "Plan research: {{input}}"
    output_key: "plan"
  - id: "searcher"
    agent: "web_searcher"
    model: "nemotron-mini-4b"
    depends_on: ["planner"]
    prompt_template: "Search queries for: {{plan}}"
    output_key: "queries"
  - id: "analyst1"
    agent: "analyst"
    model: "parable-granite-4.1"
    depends_on: ["searcher"]
    prompt_template: "Analyze perspective 1: {{queries}}"
    output_key: "analysis1"
  - id: "analyst2"
    agent: "analyst"
    model: "xlam-2-3b-fc-r"
    depends_on: ["searcher"]
    prompt_template: "Analyze perspective 2: {{queries}}"
    output_key: "analysis2"
  - id: "synthesizer"
    agent: "synthesizer"
    model: "qwen2.5-7b"
    depends_on: ["analyst1", "analyst2"]
    prompt_template: "Synthesize: {{analysis1}} | {{analysis2}}"
    output_key: "final"
entry_point: "planner"
output: "synthesizer.final"
```

---

## API Endpoints

### Router (OpenAI-compatible) — Port 1235
```
GET  /health                          # Health check
GET  /v1/models                       # List aggregated models (10 instances)
POST /v1/chat/completions             # Chat completion (streaming supported)
GET  /router/stats                    # Router statistics
POST /router/prewarm/{model}          # Manual prewarm
GET  /router/circuit-breakers         # Circuit breaker status
```

### MCP Server (Worker Nodes) — Port 8080
```
GET  /health                          # Health check
GET  /tools                           # List available tools
POST /tools/{tool_name}               # Execute tool
```

### Telemetry Agent (All Nodes) — Port 9090
```
GET  /health                          # Health check
GET  /gpus                            # All GPU metrics
GET  /gpu/{gpu_id}                    # Single GPU metrics
```

---

## Directory Structure

```
ai-swarm-engine/
├── config.yaml                 # Main configuration (current working)
├── config.yaml.example         # Template
├── requirements.txt            # Python dependencies
├── EXECUTION_GUIDE.md          # Detailed deployment guide
├── README.md                   # This file
├── router.py                   # Compute router + OpenAI proxy (port 1235)
├── swarm.py                    # Swarm engine (DAG + Judge consensus)
├── monitor.py                  # TUI + Web dashboard (port 8081)
├── desktop_app.py              # Native pywebview GUI app
├── telemetry.py                # GPU metrics collection
├── telemetry_agent.py          # Per-node telemetry server
├── mcp_router.py               # Distributed MCP client
├── mcp_server.py               # Per-node MCP tool server
├── shared_state.py             # SQLite artifact store (WAL mode)
├── circuit_breaker.py          # Runaway protection
├── config.py                   # Config models (Pydantic)
├── native_dialogs.py           # File picker dialogs
├── launch-swarm.sh             # Terminal launcher script
├── install_ubuntu.sh           # Installer (CLI + desktop entry)
├── uninstall_ubuntu.sh         # Clean uninstall
├── ai-swarm-engine.desktop     # Desktop entry
├── icon.svg                    # App icon
├── systemd/                    # Systemd service files
│   ├── ai-swarm-router.service
│   ├── ai-swarm-router-user.service
│   ├── ai-swarm-mcp@.service
│   ├── ai-swarm-telemetry.service
│   └── ai-swarm.nft            # Air-gap firewall rules
├── config/swarms/              # Swarm definitions
│   ├── code-review.yaml
│   ├── judge-consensus.yaml
│   └── research-analysis.yaml
└── data/                       # SQLite DB (auto-created, WAL mode)
    └── swarm_state.db
```

---

## Systemd Services (Require sudo)

```bash
# Air-gap firewall (run once)
sudo nft -f /home/livingroom/JAWBS/ai-swarm-engine/systemd/ai-swarm.nft
sudo systemctl enable --now nftables

# Install services
sudo cp /home/livingroom/JAWBS/ai-swarm-engine/systemd/ai-swarm*.service /etc/systemd/system/
sudo systemctl daemon-reload

# Controller services
sudo systemctl enable --now ai-swarm-router
sudo systemctl enable --now ai-swarm-telemetry

# Worker services (per GPU)
sudo systemctl enable --now ai-swarm-mcp@gpu0
sudo systemctl enable --now ai-swarm-mcp@gpu1
```

---

## Troubleshooting

| Issue | Check | Fix |
|-------|-------|-----|
| Router empty models | `curl http://127.0.0.1:1234/v1/models` | LM Studio server not running |
| VRAM OOM | `nvidia-smi` shows >5.5GB used | Stop llama-server, unload unused models |
| Desktop app blank | `document.readyState` race | Fixed in `desktop_app.py:1147-1165` |
| ImportError: gi | `python -c "import gi"` | Venv created with `--system-site-packages` |
| Model thrashing | Router logs frequent mutex | Increase `vram_safety_margin_gb` |
| High latency | Monitor p99 >500ms | Check thermal, enable prewarm |

---

## Offline Mode (No Tailnet)

```yaml
# config.yaml
controller:
  bind: "127.0.0.1:1235"

nodes:
  - id: "worker1"
    tailscale_ip: "127.0.0.1"
    lm_link_port: 1234
```

```bash
# LM Studio binds localhost only
lms server start --host 127.0.0.1 --port 1234

# Router discovers via localhost
export AI_SWARM_OFFLINE=1
```

---

## License

MIT
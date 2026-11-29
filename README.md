# AI Swarm Engine

Production-ready multi-node AI inference fabric with VRAM pooling, DAG/Judge swarms, distributed MCP, air-gap enforcement, and **LAN-based multi-node orchestration**.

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
│  │       LAN Manager                    │                       │
│  │       mDNS Discovery                 │                       │
│  └──────────────────────────────────────┘                       │
└──────────────────────────┬──────────────────────────────────────┘
                           │ LAN / Tailscale / LM Link (Encrypted Mesh)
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
- **LAN**: mDNS/Zeroconf discovery on port 1235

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

## LAN Networking Features (NEW)

### Multi-Node Discovery & Orchestration

The system now supports **LAN-based multi-node swarm coordination** using mDNS/Zeroconf discovery:

```
┌──────────────────────────────────────────────────────────────────────────┐
│                        LAN DISCOVERY FLOW                                │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   Controller Node                          Worker Node                   │
│   ───────────────                          ───────────                   │
│       │                                        │                          │
│       │  mDNS Query (_ai-swarm-engine._tcp)   │                          │
│       │─────────────────────────────────────►│                          │
│       │                                        │                          │
│       │  mDNS Response (SRV + TXT records)    │                          │
│       │◄─────────────────────────────────────│                          │
│       │  {host, port, gpu_summary, backends,  │                          │
│       │   version, hardware_profile}          │                          │
│       │                                        │                          │
│       │  Health Check (/health)               │                          │
│       │─────────────────────────────────────►│                          │
│       │                                        │                          │
│       │  {online, vram, models, ping_ms}      │                          │
│       │◄─────────────────────────────────────│                          │
│       │                                        │                          │
│       │  Benchmark (/v1/chat/completions)     │                          │
│       │─────────────────────────────────────►│                          │
│       │                                        │                          │
│       │  {latency_ms, throughput_tok/s}       │                          │
│       │◄─────────────────────────────────────│                          │
│       │                                        │                          │
│       └──────────────────┬───────────────────┘                          │
│                          ▼                                              │
│              ┌─────────────────────────┐                               │
│              │   Shared State (SQLite) │                               │
│              │   benchmark_results     │◄─── Stored with attribution   │
│              │   (node_id, metrics,    │                               │
│              │    hardware_profile)    │                               │
│              └─────────────────────────┘                               │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

### Dashboard: Network & LAN Panel

The web dashboard includes a comprehensive **Network tab** with:

#### 1. LAN Discovery Status
- mDNS enabled/disabled status
- Service name and port
- Discovered node count
- Remote node count (online/total)

#### 2. Discovered Nodes Table (mDNS)
| Name | Type | Host:Port | Hardware | Backends | Version | Source | Last Seen |
|------|------|-----------|----------|----------|---------|--------|-----------|
| worker-2 | aibench | 192.168.1.50:1235 | RTX 3080:10GB | ollama,lmstudio | 1.0.0 | mdns | 14:32:15 |

#### 3. Remote Compute Nodes
Managed nodes with real-time status:
- **Status badge**: Online (green) / Offline (gray)
- **VRAM mini-bar**: Visual usage indicator
- **Loaded models**: Currently loaded on each node
- **Latency**: Ping time to node
- **Benchmark score**: Throughput (tok/s) from last benchmark
- **Actions**: Benchmark, Check health buttons

#### 4. Benchmark Leaderboard
Sortable leaderboard with filters:
- **Benchmark type**: Inference Latency / Throughput / Model Load Time
- **Execution target**: Remote Nodes / Local
- **Columns**: Rank, Node, Model, Throughput, Latency, VRAM, Timestamp
- **Data source**: Shared state `benchmark_results` table

#### 5. LAN Configuration Display
Read-only view of LAN settings (requires restart to change):
- LAN enabled, mDNS enabled, port, service name
- Controller host, allowed networks (CIDR)

#### 6. Authentication Token Management
- **Generate Token**: Creates new API token with 24h TTL
- **List Tokens**: Shows token, created, expires, active/revoked status
- **Revoke Token**: Deactivates token immediately

### Remote Node Manager (`remote_manager.py`)

```python
from remote_manager import RemoteNodeManager, start_remote_manager

# Start manager (auto-discovers via mDNS)
manager = await start_remote_manager(api_token="your-token")

# Get online nodes
nodes = manager.get_online_nodes()

# Benchmark a specific node
result = await manager.benchmark_node("node-id", model="nemotron-mini-4b-instruct")
# Returns: latency_ms, throughput_tok_s, vram_total_gb, vram_free_gb, models_available

# Benchmark all online nodes
results = await manager.benchmark_all_online()

# Get best node for a model
best = manager.get_best_node_for_model("nemotron-mini-4b-instruct")

# Get benchmark history
history = manager.get_benchmark_history(node_id="node-id", limit=50)
```

### Benchmark Result Attribution

All benchmarks are stored in **shared_state** with full attribution:

```python
# Schema (shared_state.py)
@dataclass
class BenchmarkResult:
    id: str                          # UUID
    benchmark_name: str              # e.g., "inference_latency"
    model: str                       # Model tested
    execution_target: str            # "local" or "remote"
    node_id: str | None              # Remote node UUID
    node_name: str | None            # Human-readable name
    hardware_profile: dict | None    # {gpu_summary, vram_total_gb, ...}
    metrics: dict                    # {latency_ms, throughput_tok_s, tokens}
    raw_output: str | None           # Error message if failed
    created_at: datetime
    tags: list[str]                  # ["remote", "aibench", "mdns"]
```

**Query leaderboard:**
```python
from shared_state import get_shared_state

shared = await get_shared_state()
leaderboard = await shared.get_benchmark_leaderboard(
    benchmark_name="inference_latency",
    execution_target="remote",
    metric="throughput_tok_s",
    limit=10
)
```

### Router LAN API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/lan/status` | GET | LAN configuration status |
| `/lan/config` | POST | Update LAN config (requires token) |
| `/lan/token` | POST | Create API token |
| `/lan/tokens` | GET | List all tokens |
| `/lan/tokens/{id}` | DELETE | Revoke token |
| `/lan/remote-nodes` | POST/GET | Add/list remote nodes |
| `/lan/remote-nodes/{id}` | GET/DELETE | Get/delete remote node |
| `/lan/remote-nodes/{id}/health-check` | POST | Trigger health check |

**Authentication**: All LAN endpoints require `X-API-Key` header (except loopback).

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
| **mDNS Discovery** | ✅ | Zeroconf service discovery for LAN nodes |
| **Remote Node Manager** | ✅ | Health monitoring, benchmarking, node selection |
| **Benchmark Attribution** | ✅ | Full hardware/metrics tagging in shared state |
| **Network Dashboard Panel** | ✅ | Discovered nodes, remote nodes, leaderboard, tokens |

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

# LAN Networking (NEW)
lan:
  enabled: true
  mdns_enabled: true
  port: 1235
  mdns_service_name: "ai-swarm-engine"
  controller_host: "auto"
  allowed_networks:
    - "100.64.0.0/10"    # Tailscale CGNAT
    - "192.168.0.0/16"   # Local LAN
    - "10.0.0.0/8"       # Private networks
  remote_node_timeout_sec: 10
  api_token: ""          # Auto-generated on first token creation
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

### LAN Management — Port 1235 (requires X-API-Key)
```
GET  /lan/status                      # LAN config status
POST /lan/config                      # Update LAN config
POST /lan/token                       # Create API token
GET  /lan/tokens                      # List tokens
DELETE /lan/tokens/{id}               # Revoke token
POST /lan/remote-nodes                # Add remote node
GET  /lan/remote-nodes                # List remote nodes
GET  /lan/remote-nodes/{id}           # Get remote node
DELETE /lan/remote-nodes/{id}         # Delete remote node
POST /lan/remote-nodes/{id}/health-check  # Trigger health check
```

### Dashboard API — Port 8081
```
GET  /api/discovered                  # mDNS discovered nodes
GET  /api/remote/nodes                # Managed remote nodes
GET  /api/remote/nodes/{id}           # Specific remote node
POST /api/remote/nodes/{id}/benchmark # Benchmark node
POST /api/remote/benchmark-all        # Benchmark all online
GET  /api/remote/benchmarks           # Benchmark history
GET  /api/benchmarks/leaderboard      # Leaderboard from shared_state
WS   /ws                              # WebSocket real-time updates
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
├── mdns_discovery.py           # mDNS/Zeroconf discovery (NEW)
├── remote_manager.py           # Remote node manager (NEW)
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
├── dashboard.html              # Web dashboard (Tactile Cyber-Industrial theme)
├── command_deck.py             # Dashboard backend (FastAPI + WebSocket)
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
| mDNS not discovering | `systemctl status avahi-daemon` | Install/start avahi-daemon |
| Remote node offline | Check `/lan/remote-nodes/{id}/health-check` | Verify firewall, API token, network |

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

## Screenshots

### Web Dashboard - Main View
![Dashboard Main](docs/images/dashboard-main.png)

*Main dashboard showing VRAM pool gauge, throughput sparkline, mesh topology, and hardware cards for each GPU.*

### Web Dashboard - Network & LAN Panel
![Network Panel](docs/images/network-panel.png)

*Network tab with LAN Discovery status, Discovered Nodes table, Remote Compute Nodes with VRAM bars, Benchmark Leaderboard, and Authentication Token management.*

### Web Dashboard - Benchmark Leaderboard
![Leaderboard](docs/images/leaderboard.png)

*Benchmark leaderboard showing remote node performance ranked by throughput (tok/s) with latency, VRAM, and hardware details.*

### Native Desktop App
![Desktop App](docs/images/desktop-app.png)

*Native pywebview GUI application with the same Tactical Cyber-Industrial design system.*

### Mesh Topology Visualization
![Topology](docs/images/topology.png)

*Live mesh topology canvas showing controller (lavender) and worker (olive) nodes with animated routing edges.*

---

## License

MIT
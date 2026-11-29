# AI Swarm Engine - Production Execution Guide

## 1. Mesh, LM Link & Air-Gap Provisioning

### 1.1 Tailscale Tailnet Setup (Controller + Workers)

```bash
# On ALL nodes: Install Tailscale
curl -fsSL https://tailscale.com/install.sh | sh

# Authenticate each node to the same tailnet
sudo tailscale up --accept-dns=false --advertise-routes=10.0.0.0/8

# Verify mesh connectivity
tailscale status
tailscale ping <worker-tailscale-ip>
```

### 1.2 Tailscale ACL (tailnet policy file) - Lock to Inference + Telemetry Only

```json
// Save as: /etc/tailscale/acl.hujson (or via admin console)
{
  "groups": {
    "group:controllers": ["controller@"],
    "group:workers": ["worker1@", "worker2@"],
    "group:telemetry": ["controller@", "worker1@", "worker2@"]
  },
  "acls": [
    // LM Link inference traffic (port 1234) - Controller -> Workers
    {"action": "accept", "src": ["group:controllers"], "dst": ["group:workers:1234"]},
    // LM Link reverse (workers don't initiate inference)
    // Telemetry agent (port 9090) - bidirectional
    {"action": "accept", "src": ["group:telemetry"], "dst": ["group:telemetry:9090"]},
    // MCP tool execution (port 8080) - Controller -> Workers
    {"action": "accept", "src": ["group:controllers"], "dst": ["group:workers:8080"]},
    // Deny all other tailnet traffic
    {"action": "deny", "src": ["*"], "dst": ["*:*"]}
  ],
  "ssh": [
    {"action": "accept", "src": ["group:controllers"], "dst": ["group:workers"]}
  ]
}
```

### 1.3 LM Studio / `llmster` Headless Worker Setup (Per Worker Node)

```bash
# Install LM Studio CLI (lms) + llmster daemon
# Linux:
curl -fsSL https://lmstudio.ai/install.sh | sh
# Or download AppImage and extract lms/llmster binaries

# Enable and start llmster daemon (systemd)
sudo systemctl enable --now llmster

# Verify daemon running
lms daemon status

# Start LM Studio server bound ONLY to Tailscale interface + localhost
# Get Tailscale IP first:
TAILSCALE_IP=$(tailscale ip -4)
lms server start --host 127.0.0.1 --host $TAILSCALE_IP --port 1234

# Enable LM Link (mesh model serving)
lms link enable

# Pin preferred device (GPU) to avoid CPU fallback
lms config set preferredDevice gpu

# Load models (examples - adjust to your VRAM)
lms load qwen2.5-7b-instruct-q4_k_m      # ~4.5GB VRAM
lms load llama3.1-8b-instruct-q4_k_m     # ~5GB VRAM
lms load deepseek-coder-6.7b-q4_k_m      # ~4GB VRAM

# Verify loaded models
lms ps
lms models list

# Test local endpoint
curl -s http://127.0.0.1:1234/v1/models | jq
curl -s http://$TAILSCALE_IP:1234/v1/models | jq
```

### 1.4 Controller Node: Thin Router (Optional)

```bash
# Controller runs the Python router (router.py) on 127.0.0.1:1234
# It proxies to worker LM Link endpoints
# No LM Studio needed on Controller unless running fallback models
```

### 1.5 Air-Gap Kill-Switch (Linux - nftables)

```bash
# Save as: /etc/nftables/ai-swarm.nft
#!/usr/sbin/nft -f

flush ruleset

table inet ai_swarm {
  # Allow localhost
  chain input {
    type filter hook input priority 0; policy drop;
    iifname "lo" accept
    iifname "tailscale0" accept
    # Allow established/related
    ct state established,related accept
    # Allow Tailscale UDP (control plane)
    udp dport 41640 accept
    # Allow LM Link mesh (WireGuard-like)
    # LM Link uses Tailscale userspace - already covered by tailscale0
    log prefix "AI_SWARM_BLOCK: " flags all
  }

  chain forward {
    type filter hook forward priority 0; policy drop;
  }

  chain output {
    type filter hook output priority 0; policy drop;
    oifname "lo" accept
    oifname "tailscale0" accept
    ct state established,related accept
    udp dport 41640 accept
    log prefix "AI_SWARM_BLOCK_OUT: " flags all
  }
}

# Apply:
sudo nft -f /etc/nftables/ai-swarm.nft
sudo systemctl enable --now nftables
```

### 1.6 Air-Gap Kill-Switch (Windows - PowerShell)

```powershell
# Run as Administrator
# Block all outbound except localhost + Tailscale subnet (100.64.0.0/10)
New-NetFirewallRule -DisplayName "AI Swarm Allow Localhost" -Direction Outbound -Action Allow -RemoteAddress 127.0.0.1,::1 -Profile Any
New-NetFirewallRule -DisplayName "AI Swarm Allow Tailnet" -Direction Outbound -Action Allow -RemoteAddress 100.64.0.0/10 -Profile Any
New-NetFirewallRule -DisplayName "AI Swarm Block All Else" -Direction Outbound -Action Block -Profile Any
# Enable logging for blocked
Set-NetFirewallProfile -All -LogFileName "%systemroot%\system32\LogFiles\Firewall\pfirewall.log" -LogMaxSizeKilobytes 4096 -LogAllowed False -LogBlocked True
```

---

## 2. Compute Routing & VRAM Protection Layer

### 2.1 Deploy Router (Controller Node)

```bash
cd /home/livingroom/JAWBS/ai-swarm-engine
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Configure nodes in config.yaml (see example below)
cp config.yaml.example config.yaml
# Edit config.yaml with your Tailscale IPs, GPU specs, models

# Run router (foreground for logs)
python -m router

# Or as systemd service:
sudo cp systemd/ai-swarm-router.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ai-swarm-router
```

### 2.2 Verify Router

```bash
# Health check
curl -s http://127.0.0.1:1234/health | jq

# List aggregated models
curl -s http://127.0.0.1:1234/v1/models | jq

# Test inference routing
curl -s http://127.0.0.1:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-7b-instruct-q4_k_m","messages":[{"role":"user","content":"Hello"}],"max_tokens":10}' | jq
```

---

## 3. Swarm Engine, Shared State & Distributed MCP

### 3.1 Deploy Swarm Engine (Controller Node)

```bash
# Same venv as router
# Configure swarm definitions in config/swarms/
ls config/swarms/

# Run a swarm DAG
python -m swarm run --swarm config/swarms/code-review.yaml

# Run Judge consensus mode
python -m swarm run --swarm config/swarms/judge-consensus.yaml --prompt "Refactor this function for performance"

# Interactive REPL
python -m swarm repl
```

### 3.2 MCP Tool Server (Worker Nodes - Optional)

```bash
# On each worker that should execute MCP tools:
cd /home/livingroom/JAWBS/ai-swarm-engine
python -m mcp_server --port 8080 --allowed-tools filesystem,git,bash,sqlite

# Systemd:
sudo cp systemd/ai-swarm-mcp@.service /etc/systemd/system/
sudo systemctl enable --now ai-swarm-mcp@worker1
```

---

## 4. Live Mesh Telemetry HUD

### 4.1 Terminal UI (Rich)

```bash
# On Controller (or any node with tailnet access)
python -m monitor --mode tui
```

### 4.2 Web Dashboard (Optional)

```bash
python -m monitor --mode web --port 8081
# Open http://<controller-tailscale-ip>:8081 in browser (tailnet only)
```

---

## 5. Example Hardware Topology (Fill In Your Specs)

| Role | OS | CPU | RAM | GPU/VRAM | Tailscale IP | Preferred Models |
|------|-----|-----|-----|----------|--------------|------------------|
| Controller | Ubuntu 24.04 | AMD 7950X | 128GB | RTX 4090 (24GB) | 100.x.y.1 | Fallback: phi3-mini-q4 |
| Worker 1 | Ubuntu 24.04 | Intel 13700K | 64GB | RTX 3090 (24GB) | 100.x.y.10 | qwen2.5-7b, llama3.1-8b, deepseek-coder-6.7b |
| Worker 2 | Ubuntu 24.04 | AMD 7900X | 96GB | 2x RTX 4080 (16GB each) | 100.x.y.11 | mixtral-8x7b-q4 (split), llama3.1-70b-q4 (offload) |

**Single-GPU nodes**: Worker 1 (serialize via router mutex)
**Multi-GPU nodes**: Worker 2 (router sees 2 logical GPUs, can run 2 models concurrently)

---

## 6. Config.yaml Example

```yaml
# config.yaml
controller:
  bind: "127.0.0.1:1234"
  log_level: "INFO"

nodes:
  - id: "worker1"
    name: "RTX-3090-Node"
    tailscale_ip: "100.x.y.10"
    lm_link_port: 1234
    mcp_port: 8080
    gpus:
      - id: "gpu0"
        name: "RTX 3090"
        vram_gb: 24
        device_index: 0
    models:
      - "qwen2.5-7b-instruct-q4_k_m"
      - "llama3.1-8b-instruct-q4_k_m"
      - "deepseek-coder-6.7b-q4_k_m"
    labels: ["coding", "general"]

  - id: "worker2"
    name: "Dual-4080-Node"
    tailscale_ip: "100.x.y.11"
    lm_link_port: 1234
    mcp_port: 8080
    gpus:
      - id: "gpu0"
        name: "RTX 4080"
        vram_gb: 16
        device_index: 0
      - id: "gpu1"
        name: "RTX 4080"
        vram_gb: 16
        device_index: 1
    models:
      - "mixtral-8x7b-instruct-q4_k_m"
      - "llama3.1-70b-instruct-q4_k_m"
    labels: ["large-context", "reasoning"]

router:
  prewarm_enabled: true
  prewarm_tokens: 1
  health_check_interval_sec: 10
  request_timeout_sec: 120
  max_retries: 3
  retry_backoff_base: 1.5
  thermal_throttle_celsius: 80
  vram_safety_margin_gb: 1.0

failover:
  enabled: true
  fallback_models:
    - "phi3-mini-4k-instruct-q4_k_m"
  oom_retry_smaller_quant: true

telemetry:
  port: 9090
  bind: "0.0.0.0"  # tailscale0 only via nftables
  collection_interval_sec: 5

shared_state:
  type: "sqlite"
  path: "./data/swarm_state.db"
  # type: "redis"
  # url: "redis://127.0.0.1:6379/0"

circuit_breakers:
  max_tokens_per_agent: 8192
  max_turns_per_agent: 20
  repetition_ngram: 4
  repetition_threshold: 0.15
  tdp_limit_watts: 350
  temp_limit_celsius: 83
```

---

## 7. Swarm Definition Examples

### 7.1 Sequential DAG (Code Review Pipeline)

```yaml
# config/swarms/code-review.yaml
name: "code-review-pipeline"
description: "Sequential code analysis -> security -> performance -> summary"
type: "dag"
nodes:
  - id: "analyzer"
    agent: "code_analyzer"
    model: "deepseek-coder-6.7b-q4_k_m"
    prompt_template: "Analyze this code for correctness and style:\n{{input}}"
    output_key: "analysis"
  
  - id: "security"
    agent: "security_auditor"
    model: "qwen2.5-7b-instruct-q4_k_m"
    depends_on: ["analyzer"]
    prompt_template: "Security audit based on analysis:\n{{analysis}}\n\nCode:\n{{input}}"
    output_key: "security"
  
  - id: "performance"
    agent: "performance_engineer"
    model: "llama3.1-8b-instruct-q4_k_m"
    depends_on: ["analyzer"]
    prompt_template: "Performance review based on analysis:\n{{analysis}}\n\nCode:\n{{input}}"
    output_key: "performance"
  
  - id: "synthesizer"
    agent: "lead_reviewer"
    model: "qwen2.5-7b-instruct-q4_k_m"
    depends_on: ["security", "performance"]
    prompt_template: "Synthesize final review:\nSecurity: {{security}}\nPerformance: {{performance}}\nOriginal Analysis: {{analysis}}"
    output_key: "final_review"

entry_point: "analyzer"
output: "synthesizer.final_review"
```

### 7.2 Judge Consensus Mode

```yaml
# config/swarms/judge-consensus.yaml
name: "judge-consensus"
description: "Parallel multi-model consensus with synthesizer"
type: "judge"
judges:
  - id: "judge1"
    model: "qwen2.5-7b-instruct-q4_k_m"
    node_preference: "worker1"
    system_prompt: "You are a senior engineer. Be concise, focus on correctness."
  
  - id: "judge2"
    model: "llama3.1-8b-instruct-q4_k_m"
    node_preference: "worker1"
    system_prompt: "You are a security expert. Find vulnerabilities."
  
  - id: "judge3"
    model: "mixtral-8x7b-instruct-q4_k_m"
    node_preference: "worker2"
    system_prompt: "You are an architect. Focus on design patterns and scalability."

synthesizer:
  id: "synthesizer"
  model: "qwen2.5-7b-instruct-q4_k_m"
  system_prompt: "Merge the three reviews into a single actionable report. Resolve conflicts."

consensus:
  min_agreement: 2  # At least 2 judges must agree on major findings
  divergence_action: "escalate"  # or "majority_vote"

prompt_template: "{{user_prompt}}"
```

---

## 8. Systemd Service Files

### 8.1 Router Service

```ini
# systemd/ai-swarm-router.service
[Unit]
Description=AI Swarm Router (OpenAI-compatible)
After=network-online.target tailscale.service
Wants=network-online.target tailscale.service

[Service]
Type=exec
User=livingroom
WorkingDirectory=/home/livingroom/JAWBS/ai-swarm-engine
Environment=PATH=/home/livingroom/JAWBS/ai-swarm-engine/.venv/bin:/usr/bin
ExecStart=/home/livingroom/JAWBS/ai-swarm-engine/.venv/bin/python -m router
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal
SyslogIdentifier=ai-swarm-router

# Air-gap: restrict network namespace (optional, advanced)
# PrivateNetwork=yes
# NetworkNamespacePath=/run/netns/ai-swarm

[Install]
WantedBy=multi-user.target
```

### 8.2 MCP Server Template

```ini
# systemd/ai-swarm-mcp@.service
[Unit]
Description=AI Swarm MCP Server (%i)
After=network-online.target tailscale.service
Wants=network-online.target tailscale.service

[Service]
Type=exec
User=livingroom
WorkingDirectory=/home/livingroom/JAWBS/ai-swarm-engine
Environment=PATH=/home/livingroom/JAWBS/ai-swarm-engine/.venv/bin:/usr/bin
ExecStart=/home/livingroom/JAWBS/ai-swarm-engine/.venv/bin/python -m mcp_server --port 8080 --node-id %i
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal
SyslogIdentifier=ai-swarm-mcp-%i

[Install]
WantedBy=multi-user.target
```

### 8.3 Telemetry Agent (Per Node)

```ini
# systemd/ai-swarm-telemetry.service
[Unit]
Description=AI Swarm Telemetry Agent
After=network-online.target tailscale.service
Wants=network-online.target tailscale.service

[Service]
Type=exec
User=livingroom
WorkingDirectory=/home/livingroom/JAWBS/ai-swarm-engine
Environment=PATH=/home/livingroom/JAWBS/ai-swarm-engine/.venv/bin:/usr/bin
ExecStart=/home/livingroom/JAWBS/ai-swarm-engine/.venv/bin/python -m telemetry_agent
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal
SyslogIdentifier=ai-swarm-telemetry

[Install]
WantedBy=multi-user.target
```

---

## 9. Quick Start Checklist

```bash
# 1. Provision tailnet + ACLs (Section 1.1-1.2)
# 2. On each worker: Install LM Studio, start llmster, lms server, lms link, load models (1.3)
# 3. On all nodes: Apply air-gap nftables/Windows Firewall (1.5-1.6)
# 4. On Controller: Clone repo, create venv, install deps, configure config.yaml
# 5. Start router: systemctl start ai-swarm-router
# 6. Verify: curl http://127.0.0.1:1234/health && curl http://127.0.0.1:1234/v1/models
# 7. Start MCP servers on workers (optional): systemctl start ai-swarm-mcp@worker1
# 8. Start telemetry on all nodes: systemctl start ai-swarm-telemetry
# 9. Run swarm: python -m swarm run --swarm config/swarms/code-review.yaml
# 10. Monitor: python -m monitor --mode tui
```

---

## 10. Troubleshooting

| Issue | Diagnostic | Fix |
|-------|------------|-----|
| Router can't reach worker | `tailscale ping <worker-ip>`; `curl http://<worker-ip>:1234/v1/models` | Check ACL, firewall, lms server binding |
| Model unload/reload thrashing | Router logs show "acquired mutex" frequently | Increase `vram_safety_margin_gb`, check single-GPU serialization |
| OOM on worker | `dmesg -T | grep -i oom`; GPU memory full | Enable failover, use smaller quant, offload layers |
| High latency | `monitor` shows >500ms p99 | Check thermal throttling, enable prewarm, verify LM Link mesh health |
| MCP tool timeout | Swarm logs show tool timeout | Increase tool timeout, check MCP server logs on worker |

---

## 11. Offline/Hardened Mode

```bash
# Disable all external routes, bind only to localhost
# In config.yaml:
controller:
  bind: "127.0.0.1:1234"

# On workers: lms server start --host 127.0.0.1 --port 1234 (no tailnet IP)
# Router uses SSH tunnels over Tailscale for telemetry only
# Set env: export AI_SWARM_OFFLINE=1
```
#!/bin/bash
# install_ubuntu.sh - Install AI Swarm Engine as native Ubuntu desktop application
# Run with: bash install_ubuntu.sh

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

APP_NAME="ai-swarm-engine"
APP_DIR="/home/livingroom/JAWBS/ai-swarm-engine"
VENV_DIR="$APP_DIR/.venv"
DESKTOP_FILE="$HOME/.local/share/applications/ai-swarm-engine.desktop"
BIN_LINK="$HOME/.local/bin/ai-swarm-engine"
ICON_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"
ICON_FILE="$ICON_DIR/ai-swarm-engine.svg"

log() { echo -e "${BLUE}[INFO]${NC} $*"; }
success() { echo -e "${GREEN}[OK]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# Check Ubuntu version
if ! grep -q "Ubuntu" /etc/os-release; then
    warn "This script is designed for Ubuntu. Continuing anyway..."
fi

log "Installing system dependencies..."
sudo apt-get update -qq
sudo apt-get install -y \
    python3 \
    python3-venv \
    python3-gi \
    python3-gi-cairo \
    gir1.2-gtk-3.0 \
    gir1.2-webkit2-4.1 \
    libnotify-bin \
    curl \
    jq \
    nvidia-smi >/dev/null 2>&1 || true

# Check for NVIDIA GPU
HAS_NVIDIA=false
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    HAS_NVIDIA=true
    log "NVIDIA GPU detected - will set WebKitGTK compositing flags"
fi

log "Creating virtual environment with --system-site-packages..."
cd "$APP_DIR"
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR" --system-site-packages
    success "Virtual environment created"
else
    log "Virtual environment already exists"
fi

log "Installing Python dependencies..."
"$VENV_DIR/bin/pip" install --upgrade pip -q
"$VENV_DIR/bin/pip" install -r requirements.txt -q
"$VENV_DIR/bin/pip" install pywebview -q
success "Python dependencies installed"

log "Creating application icon..."
mkdir -p "$ICON_DIR"
cat > "$ICON_FILE" << 'EOF'
<svg width="256" height="256" viewBox="0 0 256 256" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:#0d1117"/>
      <stop offset="100%" style="stop-color:#161b22"/>
    </linearGradient>
    <linearGradient id="nodeGrad1" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:#58a6ff"/>
      <stop offset="100%" style="stop-color:#1f6feb"/>
    </linearGradient>
    <linearGradient id="nodeGrad2" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:#3fb950"/>
      <stop offset="100%" style="stop-color:#2ea043"/>
    </linearGradient>
    <linearGradient id="nodeGrad3" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:#d29922"/>
      <stop offset="100%" style="stop-color:#9e6a03"/>
    </linearGradient>
    <linearGradient id="linkGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" style="stop-color:#58a6ff"/>
      <stop offset="50%" style="stop-color:#a371f7"/>
      <stop offset="100%" style="stop-color:#d29922"/>
    </linearGradient>
    <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
      <feGaussianBlur stdDeviation="3" result="coloredBlur"/>
      <feMerge>
        <feMergeNode in="coloredBlur"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
  </defs>
  <rect width="256" height="256" rx="32" fill="url(#bgGrad)"/>
  <g stroke="url(#linkGrad)" stroke-width="2" fill="none" opacity="0.6">
    <path d="M 96 96 Q 128 128 160 96" stroke-dasharray="8,4"/>
    <path d="M 96 96 Q 128 64 160 96" stroke-dasharray="8,4"/>
    <path d="M 128 96 L 128 160"/>
  </g>
  <circle cx="128" cy="96" r="24" fill="url(#nodeGrad1)" filter="url(#glow)">
    <animate attributeName="r" values="24;26;24" dur="2s" repeatCount="indefinite"/>
  </circle>
  <text x="128" y="102" text-anchor="middle" fill="white" font-size="16" font-weight="bold" font-family="monospace">⚡</text>
  <circle cx="64" cy="160" r="18" fill="url(#nodeGrad2)" filter="url(#glow)"/>
  <text x="64" y="166" text-anchor="middle" fill="white" font-size="12" font-weight="bold" font-family="monospace">GPU</text>
  <circle cx="192" cy="160" r="18" fill="url(#nodeGrad3)" filter="url(#glow)"/>
  <text x="192" y="166" text-anchor="middle" fill="white" font-size="12" font-weight="bold" font-family="monospace">GPU</text>
  <g stroke="url(#nodeGrad1)" stroke-width="1.5" fill="none" opacity="0.5">
    <circle cx="128" cy="96" r="30">
      <animate attributeName="r" values="30;40;50" dur="3s" repeatCount="indefinite"/>
      <animate attributeName="opacity" values="0.5;0;0" dur="3s" repeatCount="indefinite"/>
    </circle>
    <circle cx="128" cy="96" r="30">
      <animate attributeName="r" values="30;40;50" dur="3s" repeatCount="indefinite" begin="1s"/>
      <animate attributeName="opacity" values="0.5;0;0" dur="3s" repeatCount="indefinite" begin="1s"/>
    </circle>
    <circle cx="128" cy="96" r="30">
      <animate attributeName="r" values="30;40;50" dur="3s" repeatCount="indefinite" begin="2s"/>
      <animate attributeName="opacity" values="0.5;0;0" dur="3s" repeatCount="indefinite" begin="2s"/>
    </circle>
  </g>
  <g fill="url(#linkGrad)">
    <circle cx="80" cy="112" r="3" opacity="0.8">
      <animateMotion path="M 80 112 Q 104 104 128 96" dur="2s" repeatCount="indefinite" rotate="auto"/>
    </circle>
    <circle cx="176" cy="112" r="3" opacity="0.8">
      <animateMotion path="M 176 112 Q 152 104 128 96" dur="2s" repeatCount="indefinite" rotate="auto"/>
    </circle>
    <circle cx="128" cy="112" r="3" opacity="0.8">
      <animateMotion path="M 128 112 L 128 144" dur="1.5s" repeatCount="indefinite" rotate="auto"/>
    </circle>
  </g>
  <text x="128" y="230" text-anchor="middle" fill="#8b949e" font-size="11" font-family="monospace" font-weight="500">AI SWARM ENGINE</text>
</svg>
EOF
success "Icon created at $ICON_FILE"

log "Creating desktop entry..."
mkdir -p "$(dirname "$DESKTOP_FILE")"
cat > "$DESKTOP_FILE" << EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=AI Swarm Engine
GenericName=Multi-node AI Inference Fabric
Comment=Private Mesh Inference Fabric - DAG/Judge Swarms, VRAM Pooling, Distributed MCP
Exec=$VENV_DIR/bin/python $APP_DIR/desktop_app.py
Icon=ai-swarm-engine
Terminal=false
Categories=Development;Science;ArtificialIntelligence;
Keywords=AI;LLM;Swarm;Inference;Mesh;Ollama;LM Studio;
StartupNotify=true
StartupWMClass=ai-swarm-engine
Actions=Router;Swarm;Monitor;WebDashboard;

[Desktop Action Router]
Name=Start Router Only
Exec=$VENV_DIR/bin/python $APP_DIR/desktop_app.py --router-only

[Desktop Action Swarm]
Name=Run Swarm REPL
Exec=$VENV_DIR/bin/python $APP_DIR/desktop_app.py --swarm-repl

[Desktop Action Monitor]
Name=Open TUI Monitor
Exec=$VENV_DIR/bin/python -m monitor

[Desktop Action WebDashboard]
Name=Open Web Dashboard
Exec=$VENV_DIR/bin/python -m monitor web 8081
EOF

success "Desktop entry created"

log "Creating CLI symlink..."
mkdir -p "$(dirname "$BIN_LINK")"
cat > "$BIN_LINK" << EOF
#!/bin/bash
cd "$APP_DIR"
exec "$VENV_DIR/bin/python" "$APP_DIR/desktop_app.py" "\$@"
EOF
chmod +x "$BIN_LINK"
success "CLI symlink created at $BIN_LINK"

log "Updating desktop database..."
update-desktop-database "$HOME/.local/share/applications/" 2>/dev/null || true
gtk-update-icon-cache -f -t "$HOME/.local/share/icons/hicolor/" 2>/dev/null || true

log "Verifying installation..."
if [ -f "$DESKTOP_FILE" ] && [ -f "$BIN_LINK" ] && [ -f "$ICON_FILE" ]; then
    success "Installation complete!"
    echo
    echo "Launch from:"
    echo "  • Ubuntu Activities menu: Search 'AI Swarm Engine'"
    echo "  • Terminal: ai-swarm-engine"
    echo "  • Direct: $VENV_DIR/bin/python $APP_DIR/desktop_app.py"
    echo
    echo "Router runs on http://127.0.0.1:1235 (OpenAI-compatible)"
    echo "Web dashboard: http://127.0.0.1:8081"
else
    error "Installation verification failed"
fi
#!/bin/bash
# uninstall_ubuntu.sh - Remove AI Swarm Engine desktop integration
# Run with: bash uninstall_ubuntu.sh

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

DESKTOP_FILE="$HOME/.local/share/applications/ai-swarm-engine.desktop"
BIN_LINK="$HOME/.local/bin/ai-swarm-engine"
ICON_FILE="$HOME/.local/share/icons/hicolor/scalable/apps/ai-swarm-engine.svg"
ICON_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"

log() { echo -e "${BLUE}[INFO]${NC} $*"; }
success() { echo -e "${GREEN}[OK]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }

log "Removing desktop integration..."

# Remove desktop entry
if [ -f "$DESKTOP_FILE" ]; then
    rm -f "$DESKTOP_FILE"
    success "Removed desktop entry"
else
    warn "Desktop entry not found"
fi

# Remove CLI symlink
if [ -f "$BIN_LINK" ]; then
    rm -f "$BIN_LINK"
    success "Removed CLI symlink"
else
    warn "CLI symlink not found"
fi

# Remove icon
if [ -f "$ICON_FILE" ]; then
    rm -f "$ICON_FILE"
    success "Removed icon"
else
    warn "Icon not found"
fi

# Clean up empty icon directory
if [ -d "$ICON_DIR" ] && [ -z "$(ls -A "$ICON_DIR")" ]; then
    rmdir "$ICON_DIR" 2>/dev/null || true
fi

log "Updating desktop database..."
update-desktop-database "$HOME/.local/share/applications/" 2>/dev/null || true
gtk-update-icon-cache -f -t "$HOME/.local/share/icons/hicolor/" 2>/dev/null || true

success "Uninstall complete!"
echo
echo "Note: The following are preserved (not removed):"
echo "  • Virtual environment: ~/JAWBS/ai-swarm-engine/.venv"
echo "  • Project code: ~/JAWBS/ai-swarm-engine/"
echo "  • SQLite database: ~/JAWBS/ai-swarm-engine/data/swarm_state.db"
echo "  • Config: ~/JAWBS/ai-swarm-engine/config.yaml"
echo
echo "To completely remove, delete: ~/JAWBS/ai-swarm-engine/"
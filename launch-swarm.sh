#!/bin/bash
# AI Swarm Engine Launcher
# Usage: ./launch-swarm.sh [router|swarm|monitor|all]

set -e

PROJECT_DIR="/home/livingroom/JAWBS/ai-swarm-engine"
VENV_DIR="$PROJECT_DIR/.venv"
PYTHON="$VENV_DIR/bin/python"

cd "$PROJECT_DIR"

case "${1:-all}" in
  router)
    echo "Starting Router on port 1235..."
    exec $PYTHON -m uvicorn router:app --host 127.0.0.1 --port 1235 --log-level info
    ;;
  
  swarm)
    if [ -z "$2" ]; then
      echo "Usage: $0 swarm <swarm_name> [prompt]"
      exit 1
    fi
    SWARM_NAME="$2"
    PROMPT="${3:-}"
    if [ -n "$PROMPT" ]; then
      exec $PYTHON -m swarm run --swarm "$SWARM_NAME" --prompt "$PROMPT"
    else
      exec $PYTHON -m swarm repl
    fi
    ;;
  
  monitor)
    echo "Starting Monitor TUI..."
    exec $PYTHON -m monitor
    ;;
  
  web)
    echo "Starting Web Dashboard on port 8081..."
    exec $PYTHON -m monitor --mode web --port 8081
    ;;
  
  all)
    echo "Starting AI Swarm Engine (Router + Swarm REPL)..."
    echo "Router will run in background. Press Ctrl+C to stop all."
    
    # Start router in background
    $PYTHON -m uvicorn router:app --host 127.0.0.1 --port 1235 --log-level info &
    ROUTER_PID=$!
    
    # Wait for router to be ready
    echo "Waiting for router to start..."
    for i in {1..10}; do
      if curl -s http://127.0.0.1:1235/health >/dev/null 2>&1; then
        echo "Router ready!"
        break
      fi
      sleep 1
    done
    
    # Start swarm REPL
    echo "Starting Swarm REPL..."
    $PYTHON -m swarm repl
    
    # Cleanup on exit
    kill $ROUTER_PID 2>/dev/null || true
    ;;
  
  *)
    echo "Usage: $0 [router|swarm|monitor|web|all]"
    echo "  router           - Start router only"
    echo "  swarm <name> [prompt] - Run a swarm"
    echo "  monitor          - Start TUI monitor"
    echo "  web              - Start web dashboard"
    echo "  all              - Start router + swarm REPL (default)"
    exit 1
    ;;
esac
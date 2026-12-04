#!/usr/bin/env bash
# ESA SEF Policy Agent: the policy-only Gradio app, served for colleagues through the
# phi-gateway at https://phi-gateway.tce.ples.dedyn.io/<host>/<port>/ (gateway Basic Auth).
#
#   app/run_sef_policy_agent.sh setup    # build the slim venv on local disk (once per node)
#   app/run_sef_policy_agent.sh start    # run in a detached screen session
#   app/run_sef_policy_agent.sh stop | status | logs
#
# Why a separate venv on local disk: starting from the NFS home takes 10-25 min (and
# Gradio's server start can time out); from local disk it starts in ~15 s. It only holds
# what the policy tab needs (CPU torch), pinned to the versions in uv.lock.
#
# Environment overrides: SEF_POLICY_VENV, PORT (7860), GRADIO_ROOT_PATH (default
# /<short hostname>/<port>; set it empty to serve at / for an SSH tunnel), SEF_DATA_DIR.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEF_SERVICE="${SEF_SERVICE:-$REPO/../sef/services/policy_rag}"
VENV="${SEF_POLICY_VENV:-/var/tmp/$USER/sef-policy-agent-venv}"
PORT="${PORT:-7860}"
ROOT_PATH="${GRADIO_ROOT_PATH-/$(hostname -s)/$PORT}"
SESSION="sef-policy-agent"
LOG_DIR="$REPO/logs"

setup() {
    local constraints
    constraints="$(mktemp)"
    (cd "$REPO" && uv export --frozen --no-hashes --no-emit-project --no-emit-package policy-rag) \
        | grep -vE '^\s*#|^-e|^torch==|^nvidia-|^triton==' > "$constraints"
    mkdir -p "$(dirname "$VENV")" && chmod 700 "$(dirname "$VENV")"
    UV_LINK_MODE=copy uv venv --python /usr/bin/python3.12 "$VENV" -q
    UV_LINK_MODE=copy uv pip install -q --python "$VENV/bin/python" \
        --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.11.0+cpu" \
        -c "$constraints" \
        gradio openai langchain-openai python-dotenv sentence-transformers pillow numpy \
        -e "$SEF_SERVICE"
    rm -f "$constraints"
    echo "venv ready: $VENV"
}

running() { screen -ls 2>/dev/null | grep -q "[.]$SESSION[[:space:]]"; }

start() {
    if running; then echo "already running (screen -r $SESSION)"; return; fi
    if [[ ! -x "$VENV/bin/python" ]]; then
        echo "no venv at $VENV: run '$0 setup' first" >&2; exit 1
    fi
    mkdir -p "$LOG_DIR"
    local log="$LOG_DIR/sef_policy_agent_$(date +%Y%m%d_%H%M%S).log"
    screen -dmS "$SESSION" bash -c \
        "cd '$REPO' && PYTHONPATH='$REPO/src' exec '$VENV/bin/python' -u app/gr_app.py \
         --policy-only --port '$PORT' --root-path '$ROOT_PATH' >> '$log' 2>&1"
    echo "started in screen '$SESSION', log: $log"
    echo "gateway URL: https://phi-gateway.tce.ples.dedyn.io${ROOT_PATH}/"
}

stop() {
    if running; then screen -S "$SESSION" -X quit && echo "stopped"; else echo "not running"; fi
}

status() {
    if running; then echo "screen session: running"; else echo "screen session: not running"; fi
    curl -s -o /dev/null -m 5 -w "http://localhost:$PORT/ -> %{http_code}\n" \
        "http://localhost:$PORT/" || echo "port $PORT: not answering"
}

logs() { tail -f "$(ls -t "$LOG_DIR"/sef_policy_agent_*.log | head -1)"; }

case "${1:-}" in
    setup) setup ;;
    start) start ;;
    stop) stop ;;
    status) status ;;
    logs) logs ;;
    *) echo "usage: $0 {setup|start|stop|status|logs}" >&2; exit 2 ;;
esac

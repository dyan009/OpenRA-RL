#!/usr/bin/env bash
# Run a real-time Agent-vs-Agent match against the local OpenRA build.
#
# No Docker: starts the headless multi-session daemon from ./OpenRA and
# runs the Python match runner inside the conda "openra" environment.
#
# Usage:
#   ./scripts/run_agent_vs_agent.sh
#   ./scripts/run_agent_vs_agent.sh --config examples/config-agent-vs-agent-script.yaml
#   ./scripts/run_agent_vs_agent.sh --duration 120 --ticks 3000
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${GRPC_PORT:-9999}"
DAEMON_LOG="${OPENRA_DAEMON_LOG:-/tmp/openra-rl-daemon.log}"

# A per-user .NET install is not always on PATH.
if ! command -v dotnet >/dev/null 2>&1 && [ -x "${HOME}/.dotnet/dotnet" ]; then
    export PATH="${HOME}/.dotnet:${PATH}"
fi
export DOTNET_ROLL_FORWARD=LatestMajor
export OPENRA_PATH="${OPENRA_PATH:-${ROOT}/OpenRA}"
export RL_GRPC_PORT="${PORT}"

port_busy() {
    if command -v ss >/dev/null 2>&1; then
        ss -ltn 2>/dev/null | grep -q ":${PORT} "
    else
        (echo >/dev/tcp/127.0.0.1/"${PORT}") >/dev/null 2>&1
    fi
}

if ! port_busy; then
    echo "Starting local OpenRA daemon on port ${PORT} (log: ${DAEMON_LOG})"
    (
        cd "${ROOT}/OpenRA"
        nohup dotnet bin/OpenRA.dll \
            "Engine.EngineDir=${OPENRA_PATH}" \
            Game.Mod=ra \
            "Launch.MultiSession=${PORT}" \
            Game.Platform=Null \
            Server.RecordReplays=True \
            >"${DAEMON_LOG}" 2>&1 &
        echo $! > /tmp/openra-rl-daemon.pid
    )
    for _ in $(seq 1 60); do
        if port_busy; then
            break
        fi
        sleep 1
    done
fi

if ! port_busy; then
    echo "OpenRA daemon failed to listen on ${PORT}; see ${DAEMON_LOG}" >&2
    tail -30 "${DAEMON_LOG}" >&2 || true
    exit 1
fi

if ! curl -fsS --max-time 3 "http://127.0.0.1:8000/v1/models" >/dev/null; then
    echo "WARNING: local model server is not reachable at http://127.0.0.1:8000/v1/models" >&2
    echo "         LLM players will time out; start vLLM/Qwen first or use the script config." >&2
fi

cd "${ROOT}"
exec conda run --no-capture-output -n openra python -m openra_env.multi_agent "$@"

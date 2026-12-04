#!/usr/bin/env bash
# Launch N parallel LLM agents against the local OpenRA server.
#
# Each agent gets its own WebSocket session (independent game) on the same
# local server. All agents use the same vLLM endpoint/model.
#
# Prerequisites:
#   conda activate openra
#   ./scripts/run_local_server.sh       # local OpenRA on :8010
#
# Usage:
#   ./scripts/run_parallel_games.sh              # 8 agents
#   ./scripts/run_parallel_games.sh 4            # 4 agents
#   ./scripts/run_parallel_games.sh 8 500 5400   # N, max turns, max seconds
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
N="${1:-8}"
TURNS="${2:-500}"
MAX_TIME="${3:-5400}"
SERVER="${OPENRA_URL:-http://localhost:8010}"
CONFIG="${CONFIG:-examples/config-vllm-parallel.yaml}"
AGENT_PREFIX="${AGENT_PREFIX:-Qwen3.5-4B-G}"

if ! curl -sf --max-time 5 "${SERVER}/health" >/dev/null; then
    echo "ERROR: OpenRA server is not healthy at ${SERVER}" >&2
    echo "Start it first: ./scripts/run_local_server.sh" >&2
    exit 1
fi

STAMP="$(date +%Y%m%dT%H%M%S)"
LOG_DIR="${LOG_DIR:-/tmp/opencode/openra-parallel-${STAMP}}"
mkdir -p "${LOG_DIR}"
: > "${LOG_DIR}/pids.txt"
: > "${LOG_DIR}/status.txt"

echo "Launching ${N} agents against ${SERVER}"
echo "Config: ${CONFIG}"
echo "Logs:   ${LOG_DIR}"
if [ "${MAX_TIME}" = "0" ]; then
    echo "Turns:  ${TURNS} | max time: unlimited per agent"
else
    echo "Turns:  ${TURNS} | max time: ${MAX_TIME}s per agent"
fi

pids=()
names=()
for i in $(seq 1 "${N}"); do
    name="${AGENT_PREFIX}${i}"
    names+=("${name}")
    (
        cd "${ROOT}" || exit 1
        AGENT_NAME="${name}" \
        python examples/llm_agent.py \
            --config "${CONFIG}" \
            --max-turns "${TURNS}" \
            --max-time "${MAX_TIME}" \
            --log-file "${LOG_DIR}/agent${i}.log" \
            > "${LOG_DIR}/agent${i}.out" 2>&1
    ) &
    pids+=("$!")
    echo "$! ${name}" >> "${LOG_DIR}/pids.txt"
    echo "  started ${name} (pid $!)"
    sleep 0.5
done

echo "All agents started. Waiting for completion..."
for idx in "${!pids[@]}"; do
    pid="${pids[$idx]}"
    name="${names[$idx]}"
    if wait "${pid}"; then
        status=0
    else
        status=$?
    fi
    echo "${name} exit=${status}" | tee -a "${LOG_DIR}/status.txt"
done

echo
echo "All agents finished. Logs: ${LOG_DIR}"
echo "Status: ${LOG_DIR}/status.txt"
echo "Run artifacts: ${HOME}/.openra-rl/runs/"
echo "Replays: ${HOME}/.config/openra/Replays/ra/"

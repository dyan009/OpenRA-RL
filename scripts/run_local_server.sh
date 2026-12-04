#!/usr/bin/env bash
# Launch the OpenRA-RL FastAPI server against the locally built OpenRA tree.
#
# This does NOT use Docker: the game engine is launched directly from
# ${ROOT}/OpenRA with the headless Null renderer.
#
# Prerequisite: activate the project environment first, e.g. `conda activate openra`.
#
# Usage:
#   ./scripts/run_local_server.sh            # port 8010
#   ./scripts/run_local_server.sh 8020       # custom port
#   PORT=8020 ./scripts/run_local_server.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${1:-${PORT:-8010}}"

# A per-user .NET install is not always on PATH.
if ! command -v dotnet >/dev/null 2>&1 && [ -x "${HOME}/.dotnet/dotnet" ]; then
    export PATH="${HOME}/.dotnet:${PATH}"
fi

export OPENRA_PATH="${OPENRA_PATH:-${ROOT}/OpenRA}"
export RECORD_REPLAYS="${RECORD_REPLAYS:-true}"
# Trajectory recording for world-model / JEPA training (off by default).
export RECORD_TRAJECTORIES="${RECORD_TRAJECTORIES:-false}"
export TRAJECTORY_DIR="${TRAJECTORY_DIR:-${HOME}/.openra-rl/trajectories}"
# Keep planning short by default; override for a longer strategy phase.
export PLANNING_MAX_TURNS="${PLANNING_MAX_TURNS:-1}"
export PLANNING_MAX_TIME="${PLANNING_MAX_TIME:-20}"

cd "${ROOT}"
exec python openra_env/server/app.py --port "${PORT}" --openra-path "${OPENRA_PATH}"

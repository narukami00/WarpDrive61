#!/usr/bin/env bash
set -euo pipefail

# Manage the multiplexed WSL2 Hermes gateway serving default, research, and warp61 (Sunna).
# Note: WSL2 on this host does not use systemd (`systemctl --user` times out), so the
# gateway runs detached via `nohup setsid hermes gateway run`.
#
# Usage: start-warp61-gateway.sh {status|start|ensure|check|logs [N]}

STATE_FILE="${HERMES_GATEWAY_STATE:-${HOME}/.hermes/gateway_state.json}"
LOG_DIR="${HOME}/.hermes/logs"
GATEWAY_LOG="${LOG_DIR}/gateway.log"
LAUNCHER_LOG="${LOG_DIR}/gateway-launcher.log"
TARGET_PLATFORM="${WARP61_GATEWAY_PLATFORM:-warp61:telegram}"
WAIT_EXISTING_SECS="${WARP61_WAIT_EXISTING_SECS:-35}"
WAIT_NEW_SECS="${WARP61_WAIT_NEW_SECS:-45}"

# Parsed state globals (populated by read_state).
GW_PID=""
GW_KIND=""
GW_STATE="missing"
GW_PROFILES=""
GW_WARP61_STATE="missing"
GW_TELEGRAM_STATE="missing"
GW_RESEARCH_STATE="missing"
GW_CONNECTED_COUNT="0"
GW_TOTAL_PLATFORMS="0"

read_state() {
  GW_PID=""
  GW_KIND=""
  GW_STATE="missing"
  GW_PROFILES=""
  GW_WARP61_STATE="missing"
  GW_TELEGRAM_STATE="missing"
  GW_RESEARCH_STATE="missing"
  GW_CONNECTED_COUNT="0"
  GW_TOTAL_PLATFORMS="0"

  if [[ ! -f "${STATE_FILE}" ]]; then
    return 0
  fi

  local parsed
  parsed="$(python3 - "${STATE_FILE}" "${TARGET_PLATFORM}" <<'PY'
import json, sys

state_path, target_plat = sys.argv[1], sys.argv[2]
try:
    with open(state_path, "r", encoding="utf-8") as f:
        data = json.load(f)
except Exception:
    print("||||||||0|0")
    sys.exit(0)

if not isinstance(data, dict):
    print("||||||||0|0")
    sys.exit(0)

pid = data.get("pid")
pid_s = str(pid) if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else ""
kind = str(data.get("kind") or "")
gw_state = str(data.get("gateway_state") or "unknown")
profiles = data.get("served_profiles")
if isinstance(profiles, list):
    profiles_s = ",".join(str(p) for p in profiles)
else:
    profiles_s = ""

platforms = data.get("platforms")
if not isinstance(platforms, dict):
    platforms = {}

def plat_state(name):
    entry = platforms.get(name)
    if isinstance(entry, dict):
        return str(entry.get("state") or "unknown")
    return "missing"

connected_count = sum(
    1 for v in platforms.values()
    if isinstance(v, dict) and v.get("state") == "connected"
)

fields = [
    pid_s,
    kind,
    gw_state,
    profiles_s,
    plat_state(target_plat),
    plat_state("telegram"),
    plat_state("research:telegram"),
    str(connected_count),
    str(len(platforms)),
]
print("|".join(f.replace("|", " ").replace("\n", " ") for f in fields))
PY
)"
  IFS='|' read -r GW_PID GW_KIND GW_STATE GW_PROFILES GW_WARP61_STATE GW_TELEGRAM_STATE GW_RESEARCH_STATE GW_CONNECTED_COUNT GW_TOTAL_PLATFORMS <<< "${parsed}"
}

is_gateway_pid_alive() {
  local pid="$1"
  if [[ ! "${pid}" =~ ^[0-9]+$ ]]; then
    return 1
  fi
  if ! kill -0 "${pid}" 2>/dev/null; then
    return 1
  fi
  local cmd
  cmd="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
  [[ "${cmd}" == *"hermes"* || "${cmd}" == *"gateway"* ]]
}

find_live_gateway_process() {
  ps -eo pid=,args= | awk '
    /gateway run/ && (/hermes_cli\.main/ || /hermes_cli\/main\.py/ || /\/hermes[[:space:]]+gateway[[:space:]]+run/ || /^ *[0-9]+ +hermes +gateway +run/) {
      if ($0 !~ /awk/) { print $1; exit }
    }
  ' || true
}

print_status() {
  read_state
  local alive=0
  if is_gateway_pid_alive "${GW_PID}"; then
    alive=1
  fi

  local state_label="stopped"
  if [[ "${alive}" -eq 1 && "${GW_WARP61_STATE}" == "connected" ]]; then
    state_label="running (ready)"
  elif [[ "${alive}" -eq 1 ]]; then
    state_label="running (waiting for ${TARGET_PLATFORM})"
  fi

  echo "status: ${state_label}"
  echo "pid: ${GW_PID:-none} (alive: $([[ "${alive}" -eq 1 ]] && echo yes || echo no))"
  echo "gateway_state: ${GW_STATE}"
  echo "served_profiles: ${GW_PROFILES:-none}"
  echo "${TARGET_PLATFORM}: ${GW_WARP61_STATE}"
  echo "telegram: ${GW_TELEGRAM_STATE}"
  echo "research:telegram: ${GW_RESEARCH_STATE}"
  echo "platforms_connected: ${GW_CONNECTED_COUNT}/${GW_TOTAL_PLATFORMS}"
  echo "state_file: ${STATE_FILE}"
  echo "gateway_log: ${GATEWAY_LOG}"

  if [[ "${alive}" -eq 1 && "${GW_WARP61_STATE}" == "connected" ]]; then
    return 0
  fi
  return 1
}

wait_for_connected() {
  local timeout_secs="$1"
  local label="$2"
  local elapsed=0

  while [[ "${elapsed}" -lt "${timeout_secs}" ]]; do
    read_state
    if is_gateway_pid_alive "${GW_PID}"; then
      if [[ "${GW_WARP61_STATE}" == "connected" ]]; then
        echo "[warp61-gateway] ready (pid ${GW_PID}); ${TARGET_PLATFORM}=connected; profiles=${GW_PROFILES:-unknown}; platforms=${GW_CONNECTED_COUNT}/${GW_TOTAL_PLATFORMS}"
        return 0
      fi
    elif [[ -n "${label}" && "${elapsed}" -ge 3 ]]; then
      if ! kill -0 "${label}" 2>/dev/null; then
        echo "[warp61-gateway] ERROR: launched gateway process (pid ${label}) exited early." >&2
        if [[ -f "${LAUNCHER_LOG}" ]]; then
          echo "[warp61-gateway] --- tail ${LAUNCHER_LOG} ---" >&2
          tail -n 20 "${LAUNCHER_LOG}" >&2 || true
        fi
        return 1
      fi
    fi
    sleep 1
    elapsed=$((elapsed + 1))
  done

  read_state
  echo "[warp61-gateway] ERROR: timed out after ${timeout_secs}s waiting for ${TARGET_PLATFORM}=connected (pid=${GW_PID:-none}, gateway_state=${GW_STATE}, ${TARGET_PLATFORM}=${GW_WARP61_STATE})." >&2
  return 1
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TTS_HELPER="${SCRIPT_DIR}/start-warp61-tts.sh"

ensure_tts_daemon() {
  if [[ "${WARP61_NO_TTS_DAEMON:-0}" == "1" ]]; then
    return 0
  fi
  if [[ -f "${TTS_HELPER}" ]]; then
    bash "${TTS_HELPER}" ensure || true
  fi
}

cmd_ensure() {
  ensure_tts_daemon
  read_state

  # Case 1: Live multiplexed gateway already running and serving warp61:telegram.
  if is_gateway_pid_alive "${GW_PID}" && [[ "${GW_WARP61_STATE}" == "connected" ]]; then
    echo "[warp61-gateway] already running (pid ${GW_PID}); ${TARGET_PLATFORM}=connected; profiles=${GW_PROFILES:-unknown}; platforms=${GW_CONNECTED_COUNT}/${GW_TOTAL_PLATFORMS}"
    return 0
  fi

  # Case 2: Live gateway exists but warp61:telegram is still connecting.
  if is_gateway_pid_alive "${GW_PID}"; then
    echo "[warp61-gateway] gateway pid ${GW_PID} is alive (gateway_state=${GW_STATE}, ${TARGET_PLATFORM}=${GW_WARP61_STATE}); waiting up to ${WAIT_EXISTING_SECS}s..."
    wait_for_connected "${WAIT_EXISTING_SECS}" ""
    return $?
  fi

  # Case 2b: A gateway run process may already be starting before updating gateway_state.json.
  local existing_pid
  existing_pid="$(find_live_gateway_process)"
  if [[ -n "${existing_pid}" ]] && is_gateway_pid_alive "${existing_pid}"; then
    echo "[warp61-gateway] gateway process pid ${existing_pid} is already starting; waiting up to ${WAIT_EXISTING_SECS}s..."
    wait_for_connected "${WAIT_EXISTING_SECS}" "${existing_pid}"
    return $?
  fi

  # Case 3: No live Hermes gateway running -> launch detached in WSL2.
  export PATH="${HOME}/.local/bin:${HOME}/.hermes/hermes-agent/venv/bin:${PATH}"
  export NO_PROXY="localhost,127.0.0.1"

  if ! command -v hermes >/dev/null 2>&1; then
    echo "[warp61-gateway] ERROR: 'hermes' executable not found on PATH (${PATH})." >&2
    return 1
  fi

  mkdir -p "${LOG_DIR}"
  echo "[warp61-gateway] no live gateway found; starting detached 'hermes gateway run' (log: ${LAUNCHER_LOG})..."
  printf '\n=== warp61-gateway launch %s ===\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" >> "${LAUNCHER_LOG}"
  nohup setsid hermes gateway run >> "${LAUNCHER_LOG}" 2>&1 < /dev/null &
  local new_pid=$!

  echo "[warp61-gateway] launched pid ${new_pid}; waiting up to ${WAIT_NEW_SECS}s for ${TARGET_PLATFORM}=connected..."
  if wait_for_connected "${WAIT_NEW_SECS}" "${new_pid}"; then
    return 0
  fi

  if [[ -f "${LAUNCHER_LOG}" ]]; then
    echo "[warp61-gateway] --- tail ${LAUNCHER_LOG} ---" >&2
    tail -n 20 "${LAUNCHER_LOG}" >&2 || true
  fi
  return 1
}

cmd_check() {
  read_state
  if is_gateway_pid_alive "${GW_PID}" && [[ "${GW_WARP61_STATE}" == "connected" ]]; then
    echo "[warp61-gateway] OK (pid ${GW_PID}, ${TARGET_PLATFORM}=connected)"
    return 0
  fi
  echo "[warp61-gateway] NOT READY (pid=${GW_PID:-none}, ${TARGET_PLATFORM}=${GW_WARP61_STATE})" >&2
  return 1
}

cmd_logs() {
  local lines="${1:-40}"
  if [[ ! -f "${GATEWAY_LOG}" ]]; then
    echo "[warp61-gateway] no log file at ${GATEWAY_LOG}"
    return 0
  fi
  tail -n "${lines}" "${GATEWAY_LOG}"
}

usage() {
  cat <<EOF
Usage: $(basename "$0") {status|start|ensure|check|logs [N]}

Commands:
  status      Print running PID, served profiles, and Telegram platform states.
  start       Alias for ensure (idempotent; never spawns a duplicate gateway).
  ensure      Keep live gateway untouched; wait if connecting; start detached if down.
  check       Exit 0 iff gateway PID is alive and ${TARGET_PLATFORM} is connected.
  logs [N]    Tail last N lines of ${GATEWAY_LOG} (default: 40).
EOF
}

ACTION="${1:-status}"
shift || true

case "${ACTION}" in
  status)       print_status ;;
  start|ensure) cmd_ensure ;;
  check)        cmd_check ;;
  logs)         cmd_logs "${1:-40}" ;;
  -h|--help|help) usage ;;
  *)
    echo "[warp61-gateway] unknown command: ${ACTION}" >&2
    usage >&2
    exit 2
    ;;
esac

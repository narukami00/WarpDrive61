#!/usr/bin/env bash
set -euo pipefail

# Manage the WarpDrive61 WSL2 <-> Windows loopback bridge (wsl_bridge.py).
# Usage: start-warp61-bridge.sh {start|stop|status|check|restart|logs [N]}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BRIDGE_PY="${SCRIPT_DIR}/wsl_bridge.py"
PORT="${WARP61_PORT:-8787}"
TARGET_PORT="${WARP61_TARGET_PORT:-${PORT}}"
CACHE_DIR="${HOME}/.cache"
PID_FILE="${WARP61_PID_FILE:-${CACHE_DIR}/warp61-bridge.pid}"
LOG_FILE="${WARP61_LOG_FILE:-${CACHE_DIR}/warp61-bridge.log}"

mkdir -p "${CACHE_DIR}"

if [[ ! -f "${BRIDGE_PY}" ]]; then
  echo "[warp61-bridge] ERROR: missing ${BRIDGE_PY}" >&2
  exit 1
fi

is_port_listening() {
  python3 - "$1" <<'PY'
import socket, sys
port = int(sys.argv[1])
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(0.5)
try:
    s.connect(("127.0.0.1", port))
except OSError:
    sys.exit(1)
else:
    sys.exit(0)
finally:
    s.close()
PY
}

read_pid_file() {
  if [[ -f "${PID_FILE}" ]]; then
    local pid
    pid="$(tr -d '[:space:]' < "${PID_FILE}" || true)"
    if [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null; then
      echo "${pid}"
      return 0
    fi
  fi
  return 1
}

is_bridge_pid() {
  local pid="$1"
  local cmd
  cmd="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
  [[ "${cmd}" == *"wsl_bridge.py"* ]]
}

find_bridge_pids() {
  local pids=()
  local pid
  if pid="$(read_pid_file)" && is_bridge_pid "${pid}"; then
    pids+=("${pid}")
  fi
  # Also detect pre-existing or manually launched wsl_bridge.py processes on this port.
  while read -r p args; do
    [[ -z "${p:-}" || -z "${args:-}" ]] && continue
    if [[ "${args}" == *"wsl_bridge.py"* ]] && [[ "${args}" == *"--port ${PORT}"* || "${args}" == *"--port=${PORT}"* ]]; then
      if [[ "${args}" != *"--win-stdio"* ]] && [[ "${args}" != *"--check"* ]] && [[ "${args}" != *"--self-test"* ]]; then
        local seen=0
        for existing in "${pids[@]:-}"; do
          [[ "${existing}" == "${p}" ]] && seen=1
        done
        if [[ "${seen}" -eq 0 ]]; then
          pids+=("${p}")
        fi
      fi
    fi
  done < <(ps -eo pid=,args=)
  if [[ "${#pids[@]}" -gt 0 ]]; then
    printf '%s\n' "${pids[@]}"
  fi
}

cleanup_stale_pid() {
  if [[ -f "${PID_FILE}" ]]; then
    local pid
    pid="$(tr -d '[:space:]' < "${PID_FILE}" || true)"
    if ! [[ "${pid}" =~ ^[0-9]+$ ]] || ! kill -0 "${pid}" 2>/dev/null || ! is_bridge_pid "${pid}"; then
      rm -f "${PID_FILE}"
    fi
  fi
}

cmd_start() {
  cleanup_stale_pid
  local pids=()
  mapfile -t pids < <(find_bridge_pids || true)

  if is_port_listening "${PORT}"; then
    if [[ "${#pids[@]}" -gt 0 ]]; then
      echo "[warp61-bridge] already running on 127.0.0.1:${PORT} (pid ${pids[*]})"
      return 0
    fi
    echo "[warp61-bridge] ERROR: 127.0.0.1:${PORT} is already in use by another process" >&2
    return 1
  fi

  if [[ "${#pids[@]}" -gt 0 ]]; then
    echo "[warp61-bridge] warning: stale bridge pid(s) ${pids[*]} found without listener; stopping them first" >&2
    cmd_stop
  fi

  echo "[warp61-bridge] starting 127.0.0.1:${PORT} -> Windows 127.0.0.1:${TARGET_PORT} (log: ${LOG_FILE})"
  nohup setsid python3 -u "${BRIDGE_PY}" --port "${PORT}" --target-port "${TARGET_PORT}" \
    >>"${LOG_FILE}" 2>&1 </dev/null &
  local new_pid=$!
  echo "${new_pid}" > "${PID_FILE}"

  local i
  for i in $(seq 1 50); do
    if ! kill -0 "${new_pid}" 2>/dev/null; then
      echo "[warp61-bridge] ERROR: bridge exited early; recent log:" >&2
      tail -n 20 "${LOG_FILE}" >&2 || true
      rm -f "${PID_FILE}"
      return 1
    fi
    if is_port_listening "${PORT}"; then
      echo "[warp61-bridge] ready on 127.0.0.1:${PORT} (pid ${new_pid})"
      return 0
    fi
    sleep 0.1
  done

  echo "[warp61-bridge] ERROR: timed out waiting for 127.0.0.1:${PORT}; recent log:" >&2
  tail -n 20 "${LOG_FILE}" >&2 || true
  return 1
}

cmd_stop() {
  local pids=()
  mapfile -t pids < <(find_bridge_pids || true)
  if [[ "${#pids[@]}" -eq 0 ]]; then
    cleanup_stale_pid
    echo "[warp61-bridge] not running (port ${PORT})"
    return 0
  fi

  echo "[warp61-bridge] stopping pid(s): ${pids[*]}"
  local pid
  for pid in "${pids[@]}"; do
    kill -TERM "${pid}" 2>/dev/null || true
  done

  local i alive
  for i in $(seq 1 30); do
    alive=0
    for pid in "${pids[@]}"; do
      if kill -0 "${pid}" 2>/dev/null; then
        alive=1
      fi
    done
    [[ "${alive}" -eq 0 ]] && break
    sleep 0.1
  done

  for pid in "${pids[@]}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      echo "[warp61-bridge] force-killing pid ${pid}"
      kill -KILL "${pid}" 2>/dev/null || true
    fi
  done

  rm -f "${PID_FILE}"
  echo "[warp61-bridge] stopped"
}

cmd_status() {
  cleanup_stale_pid
  local pids=()
  mapfile -t pids < <(find_bridge_pids || true)
  local listening=0
  if is_port_listening "${PORT}"; then
    listening=1
  fi

  local pidfile_state="none"
  if [[ -f "${PID_FILE}" ]]; then
    pidfile_state="$(tr -d '[:space:]' < "${PID_FILE}")"
  fi

  if [[ "${listening}" -eq 1 && "${#pids[@]}" -gt 0 ]]; then
    echo "status: running"
    echo "listen: 127.0.0.1:${PORT} -> Windows 127.0.0.1:${TARGET_PORT}"
    echo "pid(s): ${pids[*]}"
    echo "pidfile: ${PID_FILE} (${pidfile_state})"
    echo "log: ${LOG_FILE}"
    return 0
  elif [[ "${listening}" -eq 1 ]]; then
    echo "status: port-in-use (non-bridge or unrecognized process on 127.0.0.1:${PORT})"
    return 1
  elif [[ "${#pids[@]}" -gt 0 ]]; then
    echo "status: degraded (pid(s) ${pids[*]} alive, but 127.0.0.1:${PORT} not listening)"
    return 1
  else
    echo "status: stopped (port ${PORT})"
    echo "log: ${LOG_FILE}"
    return 1
  fi
}

cmd_check() {
  python3 "${BRIDGE_PY}" --check --target-port "${TARGET_PORT}"
}

cmd_logs() {
  local lines="${1:-50}"
  if [[ ! -f "${LOG_FILE}" ]]; then
    echo "[warp61-bridge] no log file yet at ${LOG_FILE}"
    return 0
  fi
  tail -n "${lines}" "${LOG_FILE}"
}

usage() {
  cat <<EOF
Usage: $(basename "$0") {start|stop|status|check|restart|logs [N]}

Env overrides:
  WARP61_PORT         Local WSL2 listen port (default: 8787)
  WARP61_TARGET_PORT  Windows loopback target port (default: WARP61_PORT)
  WARP61_PID_FILE     PID file path (default: ~/.cache/warp61-bridge.pid)
  WARP61_LOG_FILE     Log file path (default: ~/.cache/warp61-bridge.log)
EOF
}

ACTION="${1:-status}"
shift || true

case "${ACTION}" in
  start)   cmd_start ;;
  stop)    cmd_stop ;;
  status)  cmd_status ;;
  check)   cmd_check ;;
  restart) cmd_stop; cmd_start ;;
  logs)    cmd_logs "${1:-50}" ;;
  -h|--help|help) usage ;;
  *)
    echo "[warp61-bridge] unknown command: ${ACTION}" >&2
    usage >&2
    exit 2
    ;;
esac

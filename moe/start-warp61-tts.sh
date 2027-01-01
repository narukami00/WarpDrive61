#!/usr/bin/env bash
set -euo pipefail

# Manage Sunna's preloaded local CPU Chatterbox Nano TTS daemon in WSL2.
# Binds strictly to 127.0.0.1:8789 so `sunna_speak.py` skips cold model loading.
#
# Usage: start-warp61-tts.sh {start|ensure|stop|status|check|restart|logs [N]}

PORT="${SUNNA_TTS_PORT:-8789}"
PY_BIN="${SUNNA_TTS_PYTHON:-${HOME}/.local/share/lucy-nano/bin/python}"
DAEMON_PY="${HOME}/.hermes/profiles/warp61/skills/warpdrive/sunna-voice/sunna_tts_daemon.py"
PID_FILE="${WARP61_TTS_PID_FILE:-${HOME}/.cache/warp61-tts.pid}"
LOG_FILE="${WARP61_TTS_LOG_FILE:-${HOME}/.cache/warp61-tts.log}"

probe_health() {
  curl -sf --max-time 2 "http://127.0.0.1:${PORT}/health" 2>/dev/null || true
}

is_alive() {
  if [[ -f "${PID_FILE}" ]]; then
    local pid
    pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
    if [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null; then
      local cmd
      cmd="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
      if [[ "${cmd}" == *"sunna_tts_daemon.py"* ]]; then
        return 0
      fi
    fi
  fi
  return 1
}

cmd_start() {
  local wait_ready="${1:-0}"
  local h
  h="$(probe_health)"
  if [[ -n "${h}" ]]; then
    echo "[warp61-tts] already running on 127.0.0.1:${PORT} (${h})"
    return 0
  fi

  if [[ ! -x "${PY_BIN}" || ! -f "${DAEMON_PY}" ]]; then
    echo "[warp61-tts] ERROR: missing ${PY_BIN} or ${DAEMON_PY}" >&2
    return 1
  fi

  mkdir -p "$(dirname "${PID_FILE}")" "$(dirname "${LOG_FILE}")"
  printf '\n=== warp61-tts launch %s ===\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" >> "${LOG_FILE}"
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
    nohup setsid "${PY_BIN}" -u "${DAEMON_PY}" --port "${PORT}" >> "${LOG_FILE}" 2>&1 < /dev/null &
  local pid=$!
  echo "${pid}" > "${PID_FILE}"
  echo "[warp61-tts] started pid ${pid} on 127.0.0.1:${PORT} (preloading Chatterbox Nano on CPU...)"

  if [[ "${wait_ready}" == "1" ]]; then
    local elapsed=0
    while [[ "${elapsed}" -lt 90 ]]; do
      h="$(probe_health)"
      if [[ "${h}" == *'"status": "ready"'* || "${h}" == *'"status":"ready"'* ]]; then
        echo "[warp61-tts] ready (${h})"
        return 0
      fi
      if [[ "${h}" == *'"status": "error"'* || "${h}" == *'"status":"error"'* ]]; then
        echo "[warp61-tts] ERROR: failed to load (${h})" >&2
        return 1
      fi
      if ! kill -0 "${pid}" 2>/dev/null; then
        echo "[warp61-tts] ERROR: daemon exited early; see ${LOG_FILE}" >&2
        return 1
      fi
      sleep 1
      elapsed=$((elapsed + 1))
    done
    echo "[warp61-tts] WARNING: still loading after 90s (${h:-no response})" >&2
    return 1
  fi
  return 0
}

cmd_stop() {
  curl -sf --max-time 2 -X POST "http://127.0.0.1:${PORT}/shutdown" >/dev/null 2>&1 || true
  if [[ -f "${PID_FILE}" ]]; then
    local pid
    pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
    if [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
      sleep 1
    fi
    rm -f "${PID_FILE}"
  fi
  echo "[warp61-tts] stopped"
}

cmd_status() {
  local h
  h="$(probe_health)"
  if [[ -n "${h}" ]]; then
    echo "status: running (${h})"
    return 0
  fi
  echo "status: stopped"
  return 1
}

cmd_check() {
  local h
  h="$(probe_health)"
  if [[ "${h}" == *'"status": "ready"'* || "${h}" == *'"status":"ready"'* ]]; then
    echo "[warp61-tts] OK (${h})"
    return 0
  fi
  echo "[warp61-tts] NOT READY (${h:-offline})" >&2
  return 1
}

cmd_logs() {
  local n="${1:-40}"
  [[ -f "${LOG_FILE}" ]] && tail -n "${n}" "${LOG_FILE}" || echo "[warp61-tts] no log file at ${LOG_FILE}"
}

ACTION="${1:-status}"
shift || true
case "${ACTION}" in
  start|ensure) cmd_start 0 ;;
  start-wait)   cmd_start 1 ;;
  stop)         cmd_stop ;;
  restart)      cmd_stop; cmd_start 0 ;;
  status)       cmd_status ;;
  check)        cmd_check ;;
  logs)         cmd_logs "${1:-40}" ;;
  *)
    echo "Usage: $(basename "$0") {start|ensure|start-wait|stop|restart|status|check|logs [N]}" >&2
    exit 2
    ;;
esac

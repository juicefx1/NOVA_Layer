#!/usr/bin/env bash
# NOVA Layer macOS development launcher.
# Runs the current checkout's .venv console script (not a standalone release).
set -euo pipefail

LOG_DIR="${HOME}/Library/Logs/NOVA Layer"
LOG_FILE="${LOG_DIR}/nova-layer-launcher.log"
NO_UI="${NOVA_LAYER_DEV_LAUNCHER_NO_UI:-}"
DRY_RUN="${NOVA_LAYER_DEV_LAUNCHER_DRY_RUN:-}"

mkdir -p "${LOG_DIR}"

log() {
  local timestamp
  timestamp="$(/bin/date -u +"%Y-%m-%dT%H:%M:%SZ")"
  printf '%s %s\n' "${timestamp}" "$*" >> "${LOG_FILE}"
}

show_dialog() {
  local message="$1"
  if [[ "${NO_UI}" == "1" ]]; then
    return 0
  fi
  /usr/bin/osascript -e "display dialog \"${message}\" with title \"NOVA Layer\" buttons {\"OK\"} default button \"OK\"" >/dev/null 2>&1 || true
}

fail() {
  local detail="$1"
  log "ERROR: ${detail}"
  show_dialog "NOVA Layer development environment was not found. See ~/Library/Logs/NOVA Layer/nova-layer-launcher.log"
  exit 1
}

resolve_checkout_root() {
  if [[ -n "${NOVA_LAYER_CHECKOUT_ROOT:-}" ]]; then
    printf '%s\n' "${NOVA_LAYER_CHECKOUT_ROOT}"
    return 0
  fi

  local here resources_file
  here="$(cd "$(/usr/bin/dirname "$0")" && pwd)"
  resources_file="${here}/../Resources/checkout-root"
  if [[ -f "${resources_file}" ]]; then
    /usr/bin/head -n 1 "${resources_file}"
    return 0
  fi

  local candidate
  candidate="${here}"
  local i
  for i in 1 2 3 4 5 6 7 8; do
    if [[ -f "${candidate}/02_Source/pyproject.toml" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
    candidate="$(cd "${candidate}/.." && pwd)"
  done
  return 1
}

log "launcher start"

CHECKOUT_ROOT="$(resolve_checkout_root)" || fail "Could not resolve repository checkout root."
CHECKOUT_ROOT="$(cd "${CHECKOUT_ROOT}" && pwd)"
SOURCE_DIR="${CHECKOUT_ROOT}/02_Source"
VENV_DIR="${SOURCE_DIR}/.venv"
EXECUTABLE="${VENV_DIR}/bin/nova-layer"

log "checkout_root=${CHECKOUT_ROOT}"
log "source_dir=${SOURCE_DIR}"
log "executable=${EXECUTABLE}"

if [[ ! -d "${SOURCE_DIR}" ]]; then
  fail "Missing source directory: ${SOURCE_DIR}"
fi
if [[ ! -f "${SOURCE_DIR}/pyproject.toml" ]]; then
  fail "Missing pyproject.toml in source directory: ${SOURCE_DIR}"
fi
if [[ ! -d "${VENV_DIR}" ]]; then
  fail "Missing virtualenv: ${VENV_DIR}"
fi
if [[ ! -x "${EXECUTABLE}" ]]; then
  fail "Missing nova-layer executable: ${EXECUTABLE}"
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  log "dry-run ok"
  exit 0
fi

cd "${SOURCE_DIR}"
log "exec ${EXECUTABLE}"
exec "${EXECUTABLE}"

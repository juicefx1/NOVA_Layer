#!/usr/bin/env bash
# Create a Finder-launchable development .app for the current NOVA Layer checkout.
# This is not a PyInstaller / signed / notarized release package.
set -euo pipefail

SCRIPT_DIR="$(cd "$(/usr/bin/dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SOURCE_DIR="${REPO_ROOT}/02_Source"
PYPROJECT="${SOURCE_DIR}/pyproject.toml"
LAUNCHER_SRC="${SCRIPT_DIR}/launch_nova_layer.sh"
PLIST_TEMPLATE="${SCRIPT_DIR}/Info.plist.template"

DESTINATION="${1:-${HOME}/Desktop}"

usage() {
  cat <<'EOF'
Create a macOS development launcher for the current NOVA Layer checkout.

Usage:
  ./tools/macos/create_dev_app.sh [DESTINATION]

Examples:
  ./tools/macos/create_dev_app.sh
  ./tools/macos/create_dev_app.sh ~/Desktop
  ./tools/macos/create_dev_app.sh /Applications

Default destination: ~/Desktop

The generated "NOVA Layer.app" runs:
  <checkout>/02_Source/.venv/bin/nova-layer

It is not a standalone release. Recreate the app if this repository is moved.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ ! -f "${PYPROJECT}" ]]; then
  echo "error: expected source tree at ${SOURCE_DIR}" >&2
  exit 1
fi
if [[ ! -f "${LAUNCHER_SRC}" ]]; then
  echo "error: missing launcher script ${LAUNCHER_SRC}" >&2
  exit 1
fi
if [[ ! -f "${PLIST_TEMPLATE}" ]]; then
  echo "error: missing Info.plist template ${PLIST_TEMPLATE}" >&2
  exit 1
fi

VERSION="$(/usr/bin/awk -F'"' '/^version = / {print $2; exit}' "${PYPROJECT}")"
if [[ -z "${VERSION}" ]]; then
  VERSION="0.0.0-dev"
fi

mkdir -p "${DESTINATION}"
DESTINATION="$(cd "${DESTINATION}" && pwd)"
APP_DIR="${DESTINATION}/NOVA Layer.app"
CONTENTS="${APP_DIR}/Contents"
MACOS="${CONTENTS}/MacOS"
RESOURCES="${CONTENTS}/Resources"

rm -rf "${APP_DIR}"
mkdir -p "${MACOS}" "${RESOURCES}"

/bin/cp "${LAUNCHER_SRC}" "${MACOS}/nova-layer-launcher"
/bin/chmod 755 "${MACOS}/nova-layer-launcher"

/usr/bin/sed "s/__VERSION__/${VERSION}/g" "${PLIST_TEMPLATE}" > "${CONTENTS}/Info.plist"

printf '%s\n' "${REPO_ROOT}" > "${RESOURCES}/checkout-root"

cat > "${RESOURCES}/README.txt" <<EOF
NOVA Layer development launcher

This .app runs the checkout recorded in checkout-root:
  ${REPO_ROOT}

Executable:
  ${SOURCE_DIR}/.venv/bin/nova-layer

Not a standalone release. Recreate with:
  ${SCRIPT_DIR}/create_dev_app.sh
EOF

echo "Created ${APP_DIR}"
echo "Checkout: ${REPO_ROOT}"
echo "Version: ${VERSION}"
echo "Launch: open \"${APP_DIR}\""

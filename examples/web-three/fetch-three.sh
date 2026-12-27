#!/usr/bin/env bash
set -euo pipefail

# Optional helper to vendor pinned Three.js ES modules locally into gitignored
# `examples/web-three/vendor/` for fully offline / airgapped browser sessions.
# Core Scrim crates have ZERO JavaScript or Node.js dependencies.
#
# Three.js v0.174.0 (MIT License, https://github.com/mrdoob/three.js):
# `three.module.min.js` imports sibling `./three.core.min.js`, so both files
# are vendored alongside `OrbitControls.js` and `THREE_LICENSE`.

VERSION="0.174.0"
BASE_URL="https://cdn.jsdelivr.net/npm/three@${VERSION}"
DIR="$(cd "$(dirname "$0")" && pwd)/vendor"
mkdir -p "$DIR"
TMP="$(mktemp -d "${DIR}/.tmp.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

curl -fsSL --proto '=https' --tlsv1.2 \
  "${BASE_URL}/build/three.module.min.js" \
  -o "${TMP}/three.module.min.js"
curl -fsSL --proto '=https' --tlsv1.2 \
  "${BASE_URL}/build/three.core.min.js" \
  -o "${TMP}/three.core.min.js"
curl -fsSL --proto '=https' --tlsv1.2 \
  "${BASE_URL}/examples/jsm/controls/OrbitControls.js" \
  -o "${TMP}/OrbitControls.js"
curl -fsSL --proto '=https' --tlsv1.2 \
  "${BASE_URL}/LICENSE" \
  -o "${TMP}/THREE_LICENSE"

(
  cd "$TMP"
  if command -v sha256sum >/dev/null 2>&1; then
    HASH_CMD="sha256sum -c"
  elif command -v shasum >/dev/null 2>&1; then
    HASH_CMD="shasum -a 256 -c"
  else
    echo "ERROR: neither sha256sum nor shasum found to verify downloads" >&2
    exit 1
  fi
  $HASH_CMD <<'EOF'
55a51b908c29dfe6b9589d4556dba6fb870a14a118646f155b96b0d33e3e2bea  three.module.min.js
5b48b9aeb135d530189b434a983ddf1d9483f67cf52f26adda8622a7bdd30708  three.core.min.js
64088a1d7b040c980f61de9a5de74daa21b282eaabb853ed1d52dafa62ec0418  OrbitControls.js
bfe119ea4fd413f5f7ca3fcd63adb0c4a073ed39daa2fe7d3e6b769e21272601  THREE_LICENSE
EOF
)

mkdir -p "$DIR"
mv -f \
  "${TMP}/three.module.min.js" \
  "${TMP}/three.core.min.js" \
  "${TMP}/OrbitControls.js" \
  "${TMP}/THREE_LICENSE" \
  "${DIR}/"

echo "Vendored & SHA-256 verified Three.js v${VERSION} into ${DIR}"
echo "Update the importmap in index.html to point to ./vendor/three.module.min.js and ./vendor/OrbitControls.js."

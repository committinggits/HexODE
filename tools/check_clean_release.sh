#!/usr/bin/env bash
# Publication-grade zero-PII, relocatability, terminology, and SHA-256 release audit.
# Checks all text files, sources, docs, build scripts, manifests, AND strings inside
# binary weight/dataset headers for hardcoded paths, credentials, emails, cloud URIs,
# IPv4 addresses, stray VCS dirs, and SHA-256 integrity.
# Optional: pass EXTRA_DENY_REGEX="..." in the environment for additional checks.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Assemble generic hygiene patterns without triggering false positives on this file.
P_HOME="[/]ho""me/"
P_MAC="[/]Use""rs/"
P_WIN="C:\\\\Use""rs\\\\|C:/Use""rs/"
P_CLOUD="gs""://|s3""://|az""://"
P_KEY="AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{36}|BEGIN (RSA|OPENSSH|EC) PRI""VATE KEY"
P_ALLOW="allow""list"

GENERIC_EMAIL_PATTERN='[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'
GENERIC_IPV4_PATTERN='(^|[^0-9.])([0-9]{1,3}\.){3}[0-9]{1,3}([^0-9.]|$)'
P_TMP="[/]t""mp/"

PATTERN="${P_HOME}|${P_MAC}|${P_WIN}|${P_CLOUD}|${P_KEY}|${P_ALLOW}"

hits=0

echo "=== [1/5] Scanning text files, sources, docs, tools, and manifests ==="
while IFS= read -r -d '' f; do
    if grep -niE "$PATTERN" "$f"; then
        echo "  [FAIL] Forbidden pattern hit in: $f"
        hits=$((hits + 1))
    fi
    if grep -nE "$GENERIC_EMAIL_PATTERN" "$f"; then
        echo "  [FAIL] Email address hit in: $f"
        hits=$((hits + 1))
    fi
    if grep -nE "$GENERIC_IPV4_PATTERN" "$f"; then
        echo "  [FAIL] IPv4-like address hit in: $f"
        hits=$((hits + 1))
    fi
    if grep -nE "(^| |\"|'|=)${P_TMP}" "$f"; then
        echo "  [FAIL] Hardcoded temp path hit in: $f"
        hits=$((hits + 1))
    fi
    if [ -n "${EXTRA_DENY_REGEX:-}" ]; then
        if grep -niE "$EXTRA_DENY_REGEX" "$f"; then
            echo "  [FAIL] EXTRA_DENY_REGEX hit in: $f"
            hits=$((hits + 1))
        fi
    fi
done < <(find -L . -maxdepth 6 -type f \
    ! -path './.git/*' \
    ! -path './build/*' \
    ! -name '*.bin' \
    ! -name '*.s6dt' \
    ! -name '*.s7ck' \
    ! -name '*.s8ck' \
    ! -name '*.pdf' \
    ! -name '*.png' \
    ! -name '*.o' \
    ! -name '*.a' \
    ! -name '*.so' \
    ! -name '*.pyc' \
    ! -name 'hexode_cpu' \
    ! -name 'hexode_gpu' \
    ! -name 'hexode_train' \
    ! -name 'hexode_selfplay' \
    -print0)

echo "=== [2/5] Scanning binary weights (*.bin) and dataset headers (*.s6dt, *.bin) ==="
BIN_PATTERN="${P_HOME}|${P_MAC}|${P_WIN}|${P_CLOUD}|${P_KEY}|${GENERIC_EMAIL_PATTERN}"
if [ -n "${EXTRA_DENY_REGEX:-}" ]; then
    BIN_PATTERN="${BIN_PATTERN}|${EXTRA_DENY_REGEX}"
fi

for wf in weights/*.bin; do
    [ -e "$wf" ] || continue
    if strings -n 4 "$wf" | grep -niE "$BIN_PATTERN"; then
        echo "  [FAIL] Forbidden string in weight file: $wf"
        hits=$((hits + 1))
    fi
done

for df in data/*.s6dt data/*.bin; do
    [ -e "$df" ] || continue
    if { head -c 4096 "$df"; tail -c 4096 "$df"; } | strings -n 4 | grep -niE "$BIN_PATTERN"; then
        echo "  [FAIL] Forbidden string in dataset header/tail: $df"
        hits=$((hits + 1))
    fi
done

echo "=== [3/5] Checking for stray VCS metadata or Python bytecode ==="
if [ -d .git ]; then
    echo "  [WARN] .git directory present (omit .git when packaging a release tarball)"
fi
if find . -maxdepth 6 ! -path './.git/*' ! -path './build/*' -name '*.pyc' | grep -q .; then
    echo "  [FAIL] Stray .pyc bytecode files found (embed local paths)"
    hits=$((hits + 1))
fi

echo "=== [4/5] Verifying weights SHA-256 manifest (relative paths) ==="
if [ -f weights/SHA256SUMS.txt ]; then
    if grep -qE '^[^ ]+  /' weights/SHA256SUMS.txt; then
        echo "  [FAIL] Absolute path in weights/SHA256SUMS.txt"
        hits=$((hits + 1))
    fi
    if ! (cd weights && sha256sum -c SHA256SUMS.txt); then
        echo "  [FAIL] SHA-256 mismatch in weights/SHA256SUMS.txt"
        hits=$((hits + 1))
    fi
else
    echo "  [FAIL] Missing weights/SHA256SUMS.txt"
    hits=$((hits + 1))
fi

echo "=== [5/5] Verifying dataset, game archive & paper SHA-256 manifests (relative paths) ==="
if [ -f data/SHA256SUMS.txt ]; then
    if grep -qE '^[^ ]+  /' data/SHA256SUMS.txt; then
        echo "  [FAIL] Absolute path in data/SHA256SUMS.txt"
        hits=$((hits + 1))
    fi
    if ! (cd data && sha256sum -c SHA256SUMS.txt); then
        echo "  [FAIL] SHA-256 mismatch in data/SHA256SUMS.txt"
        hits=$((hits + 1))
    fi
else
    echo "  [FAIL] Missing data/SHA256SUMS.txt"
    hits=$((hits + 1))
fi
if [ -f data/games/SHA256SUMS.txt ]; then
    if grep -qE '^[^ ]+  /' data/games/SHA256SUMS.txt; then
        echo "  [FAIL] Absolute path in data/games/SHA256SUMS.txt"
        hits=$((hits + 1))
    fi
    if (cd data/games && sha256sum -c --quiet SHA256SUMS.txt); then
        echo "  data/games/SHA256SUMS.txt: OK ($(wc -l < data/games/SHA256SUMS.txt) files)"
    else
        echo "  [FAIL] SHA-256 mismatch in data/games/SHA256SUMS.txt"
        hits=$((hits + 1))
    fi
else
    echo "  [FAIL] Missing data/games/SHA256SUMS.txt"
    hits=$((hits + 1))
fi
if [ -f paper/SHA256SUMS.txt ]; then
    if grep -qE '^[^ ]+  /' paper/SHA256SUMS.txt; then
        echo "  [FAIL] Absolute path in paper/SHA256SUMS.txt"
        hits=$((hits + 1))
    fi
    if ! (cd paper && sha256sum -c SHA256SUMS.txt); then
        echo "  [FAIL] SHA-256 mismatch in paper/SHA256SUMS.txt"
        hits=$((hits + 1))
    fi
else
    echo "  [FAIL] Missing paper/SHA256SUMS.txt"
    hits=$((hits + 1))
fi

if [ "$hits" -ne 0 ]; then
    echo "[CHECK-CLEAN FAIL] Found $hits violation(s)."
    exit 1
fi

echo "[CHECK-CLEAN PASS] 0 PII hits, 0 forbidden tokens, 0 hardcoded paths, whitelist terminology clean, SHA-256 verified."

#!/usr/bin/env bash
set -euo pipefail

LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$PWD/libero/.libero}"
export LIBERO_CONFIG_PATH

config_file="$LIBERO_CONFIG_PATH/config.yaml"
if [[ -f "$config_file" ]]; then
    return 0 2>/dev/null || exit 0
fi

mkdir -p "$LIBERO_CONFIG_PATH"

benchmark_root="$(
    uv run python - <<'PY'
from pathlib import Path
import site
import sys

roots = [Path(p) for p in sys.path if p]
roots.extend(Path(p) for p in site.getsitepackages())

for root in roots:
    candidate = root / "libero" / "libero"
    if (candidate / "bddl_files").exists() and (candidate / "init_files").exists():
        print(candidate.resolve())
        break
else:
    raise SystemExit("Could not locate hf-libero package files.")
PY
)"

cat >"$config_file" <<EOF
assets: $benchmark_root/assets
bddl_files: $benchmark_root/bddl_files
benchmark_root: $benchmark_root
datasets: $benchmark_root/../datasets
init_states: $benchmark_root/init_files
EOF

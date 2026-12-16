#!/bin/bash
# Build the environment of the large-game experiments (Linux x86_64, NVIDIA GPU recommended).
#
#   bash direction2/setup_env.sh [PARENT_DIR]        (default: external/ in this repository)
#
# IIG-RL-Benchmark carries no licence, so none of its files is redistributed here.  This script
# clones it at the commit used in the paper, copies direction2/ into the checkout and installs
# the pinned environment.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT="${1:-$HERE/../external}"
COMMIT="$(tr -d '[:space:]' < "$HERE/UPSTREAM_COMMIT")"
EAS_COMMIT=2d83a358f716ee8512c4cd55ca609f794b08f1a2
WHEEL=https://github.com/nathanlct/open_spiel/releases/download/v1.pttt/open_spiel-1.5-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl

mkdir -p "$PARENT"
cd "$PARENT"
[ -d IIG-RL-Benchmark ] || git clone https://github.com/nathanlct/IIG-RL-Benchmark.git
cd IIG-RL-Benchmark
git checkout --quiet "$COMMIT"
git submodule update --init --recursive
[ "$(git -C eas rev-parse HEAD)" = "$EAS_COMMIT" ] || { echo "unexpected eas commit"; exit 1; }

mkdir -p direction2
cp -r "$HERE"/. direction2/
cp direction2/pixi.lock pixi.lock
# eas uses cmake.verbose, which scikit-build-core >= 0.10 rejects
grep -q 'scikit-build-core = ">=0.3.3,<0.10"' pixi.toml || \
  sed -i 's/^scikit-build-core = ">=0.3.3"/scikit-build-core = ">=0.3.3,<0.10"/' pixi.toml
grep -q 'scikit-build-core = ">=0.3.3,<0.10"' pixi.toml || { echo "pixi.toml was not patched"; exit 1; }

export PATH="$HOME/.pixi/bin:$PATH"
command -v pixi >/dev/null || curl -fsSL https://pixi.sh/install.sh | bash
pixi install --locked
pixi run python -m pip uninstall -y open_spiel || true
pixi run python -m pip install "$WHEEL"
pixi run python -m pip install -r requirements.txt pytest psutil pyyaml scipy
pixi run python -c "import torch, pyspiel, eas; print(torch.__version__, 'cuda', torch.cuda.is_available())"
echo "Ready: cd $PWD && pixi run python -m pytest -q direction2/tests"

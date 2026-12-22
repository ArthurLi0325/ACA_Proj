#!/usr/bin/env bash
# Gets CV-Wally at the tested commit, applies the Xqmac patch and generates the derived configurations.
# usage: rtl/setup.sh [DIR]   (default DIR = ~/cvw)
set -euo pipefail
DIR=${1:-$HOME/cvw}
PATCH=$(cd "$(dirname "$0")" && pwd)/cvw-x1-x3.patch
git clone https://github.com/openhwgroup/cvw "$DIR"
cd "$DIR"
git checkout 4a741a101ad5f04d494d7c2a8c1e17d099ad463e
git submodule update --init --recursive
git apply "$PATCH"
WALLY=$PWD PATH=$PWD/bin:$PATH perl bin/derivgen.pl
echo "CV-Wally with Xqmac is in $DIR. Set WALLY=$DIR before you use rtl/run.sh or rtl/synth.sh."

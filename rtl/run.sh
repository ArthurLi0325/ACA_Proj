#!/usr/bin/env bash
# Builds one test for the CV-Wally RTL (-DWALLY) and simulates it with Verilator.
# usage: WALLY=~/cvw rtl/run.sh TEST CONFIG [CFLAGS...]
#   rtl/run.sh fc_x1 rv64imc_xqmac -DUSE_RQ                  QKV FC, qmac8 + rq
#   rtl/run.sh fc_x1 rv64imc_xqmac -DUSE_RQ -DUSE_DOT8       QKV FC, dot8 + rq
#   rtl/run.sh fc_b1 rv64imc                                 QKV FC, B1 (base core)
#   rtl/run.sh xqmac_test rv64imc_xqmac -DNRAND=2000         instruction test
#   rtl/run.sh model rv64imc_xqmac                           whole model, X1 (about 30 minutes)
#   VEC=1 rtl/run.sh fc_x3 rv64imc_xqv -DQDOT8               QKV FC, X3 vqdot8.vx (vector unit)
set -euo pipefail
: "${WALLY:?set WALLY to the CV-Wally directory from rtl/setup.sh}"
TEST=$1; CONFIG=$2; shift 2
cd "$(dirname "$0")/.."
make -B TEST="$TEST" OPT="-O2 -DWALLY $*" ${VEC:+VEC=1}
mkdir -p build/rtl
ELF=build/rtl/$TEST.elf
cp "build/$TEST.elf" "$ELF"
PATH=$WALLY/bin:$PATH wsim "$CONFIG" "$PWD/$ELF" --sim verilator

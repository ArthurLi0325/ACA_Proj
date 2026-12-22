#!/usr/bin/env bash
# Synthesizes the RV64IMC CV-Wally core without Xqmac, with Xqmac, and with Xqmac + the X3 vector unit
# (Design Compiler topographical mode, SAED32 RVT, TT 1.05 V 25 C, TLU+ parasitics). The default configurations
# have the smallest memories that keep the cycles within 1 %, in SAED32 SRAM macros.
# CONFIGS="syn_sram_rv64imc syn_sram_rv64imc_xqmac syn_sram_rv64imc_xqv" gives the memories of the simulation cores
# (16 KB 4-way caches, 1024-entry gshare and BTB) in SAED32 SRAM macros.
# CONFIGS="syn_rv64imc syn_rv64imc_xqmac syn_rv64imc_xqv" gives the cores with 512-byte flip-flop caches (core logic only).
# All runs keep the hierarchy, so the area of each unit is in reports/area.rep.
# usage: WALLY=~/cvw SAED32=/path/to/SAED32_EDK rtl/synth.sh [FREQ_MHz]
set -euo pipefail
: "${WALLY:?set WALLY to the CV-Wally directory from rtl/setup.sh}"
: "${SAED32:?set SAED32 to the SAED32_EDK directory}"
for f in lib/stdcell_rvt/db_nldm/saed32rvt_tt1p05v25c.db lib/stdcell_rvt/milkyway/saed32nm_rvt_1p9m \
         lib/sram/db_nldm/saed32sram_tt1p05v25c.db lib/sram/milkyway/SRAM32NM tech/milkyway/saed32nm_1p9m_mw.tf tech/star_rcxt/saed32nm_1p9m_Cmax.tluplus \
         tech/star_rcxt/saed32nm_1p9m_Cmin.tluplus tech/star_rcxt/saed32nm_tf_itf_tluplus.map; do
  test -e "$SAED32/$f" || { echo "missing $SAED32/$f"; exit 1; }
done
FREQ=${1:-250}
cd "$WALLY/synthDC"
for cfg in ${CONFIGS:-syn_sram_rv64imc_min syn_sram_rv64imc_xqmac_min syn_sram_rv64imc_xqv_min}; do
  make synth DESIGN=wallypipelinedcore CONFIG=$cfg TECH=saed32psyn FREQ="$FREQ" AUTOUNGROUP=0 MAXCORES=2 TITLE=aca &
  sleep 70   # a different run directory name for each configuration
done
wait
for d in runs/*saed32psyn*; do echo "== $d"; cat "$d/reports/fmax.rep"; grep "Total cell area\|Macro/Black Box area" "$d/reports/area.rep"; done

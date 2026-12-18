#!/bin/bash
# Copy every fold's frozen test states of one image experiment into the live
# experiment, once, before its symbolic cell arrays start (the cell tasks of a
# fold run together and must not copy the shared folder themselves).
#
#   scripts/cluster_image/copy_frozen_test_states.sh <domain> <experiment> [frozen root]
set -euo pipefail
DOMAIN="${1:?usage: copy_frozen_test_states.sh <domain> <experiment> [frozen root]}"
EXPERIMENT="${2:?usage: copy_frozen_test_states.sh <domain> <experiment> [frozen root]}"
FROZEN_EXP="${3:-benchmark/running_results_image_src}/${DOMAIN}/${EXPERIMENT}"
LIVE_EXP="benchmark/running_results/${DOMAIN}/${EXPERIMENT}"
mkdir -p "${LIVE_EXP}/testing"
COPIED=0
for SHARED in "${FROZEN_EXP}"/testing/fold*_gtrate*_shared; do
    [ -d "$SHARED" ] || continue
    if [ ! -e "${LIVE_EXP}/testing/$(basename "$SHARED")" ]; then
        cp -r "$SHARED" "${LIVE_EXP}/testing/"
        COPIED=$((COPIED + 1))
    fi
done
echo "${DOMAIN}: ${COPIED} shared test-state folders copied into ${LIVE_EXP}/testing"
[ "$(ls -d "${LIVE_EXP}"/testing/fold*_shared 2>/dev/null | wc -l)" -gt 0 ]

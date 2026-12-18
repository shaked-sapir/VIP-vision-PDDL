#!/bin/bash
# Pull the scored ROSAME-I 26 rows of the large image corpora from the cluster
# into benchmark/running_results_large_pixel26_<domain>_<arm>/ (rows, models,
# hardware records; no training work files), then merge them:
#   scripts/cluster_image/pull_large_pixel.sh && \
#   python -m benchmark.merge_result_roots --config benchmark/image_result_sources_large_qwen_pixel.yaml
set -euo pipefail
REMOTE="${1:-bgu:projects/VIP-large-pixel-ck}"

mkdir -p benchmark/running_results_large_pixel26_blocksworld_rosame_i_26
rsync -az --exclude "seed_*/" --exclude "grounding/" --exclude "pending_rows.json" --exclude "tmp/" "$REMOTE/benchmark/running_results_large_pixel26_blocksworld_rosame_i_26/" benchmark/running_results_large_pixel26_blocksworld_rosame_i_26/ 2>/dev/null || echo "not there yet: benchmark/running_results_large_pixel26_blocksworld_rosame_i_26"
echo "blocksworld rosame_i_26: $(ls benchmark/running_results_large_pixel26_blocksworld_rosame_i_26/*/*/testing/*/fold_result.json 2>/dev/null | wc -l | tr -d " ") scored cells"
mkdir -p benchmark/running_results_large_pixel26_blocksworld_rosame_i_milp_26
rsync -az --exclude "seed_*/" --exclude "grounding/" --exclude "pending_rows.json" --exclude "tmp/" "$REMOTE/benchmark/running_results_large_pixel26_blocksworld_rosame_i_milp_26/" benchmark/running_results_large_pixel26_blocksworld_rosame_i_milp_26/ 2>/dev/null || echo "not there yet: benchmark/running_results_large_pixel26_blocksworld_rosame_i_milp_26"
echo "blocksworld rosame_i_milp_26: $(ls benchmark/running_results_large_pixel26_blocksworld_rosame_i_milp_26/*/*/testing/*/fold_result.json 2>/dev/null | wc -l | tr -d " ") scored cells"
mkdir -p benchmark/running_results_large_pixel26_depot_rosame_i_26
rsync -az --exclude "seed_*/" --exclude "grounding/" --exclude "pending_rows.json" --exclude "tmp/" "$REMOTE/benchmark/running_results_large_pixel26_depot_rosame_i_26/" benchmark/running_results_large_pixel26_depot_rosame_i_26/ 2>/dev/null || echo "not there yet: benchmark/running_results_large_pixel26_depot_rosame_i_26"
echo "depot rosame_i_26: $(ls benchmark/running_results_large_pixel26_depot_rosame_i_26/*/*/testing/*/fold_result.json 2>/dev/null | wc -l | tr -d " ") scored cells"
mkdir -p benchmark/running_results_large_pixel26_depot_rosame_i_milp_26
rsync -az --exclude "seed_*/" --exclude "grounding/" --exclude "pending_rows.json" --exclude "tmp/" "$REMOTE/benchmark/running_results_large_pixel26_depot_rosame_i_milp_26/" benchmark/running_results_large_pixel26_depot_rosame_i_milp_26/ 2>/dev/null || echo "not there yet: benchmark/running_results_large_pixel26_depot_rosame_i_milp_26"
echo "depot rosame_i_milp_26: $(ls benchmark/running_results_large_pixel26_depot_rosame_i_milp_26/*/*/testing/*/fold_result.json 2>/dev/null | wc -l | tr -d " ") scored cells"
mkdir -p benchmark/running_results_large_pixel26_gripper_rosame_i_26
rsync -az --exclude "seed_*/" --exclude "grounding/" --exclude "pending_rows.json" --exclude "tmp/" "$REMOTE/benchmark/running_results_large_pixel26_gripper_rosame_i_26/" benchmark/running_results_large_pixel26_gripper_rosame_i_26/ 2>/dev/null || echo "not there yet: benchmark/running_results_large_pixel26_gripper_rosame_i_26"
echo "gripper rosame_i_26: $(ls benchmark/running_results_large_pixel26_gripper_rosame_i_26/*/*/testing/*/fold_result.json 2>/dev/null | wc -l | tr -d " ") scored cells"
mkdir -p benchmark/running_results_large_pixel26_gripper_rosame_i_milp_26
rsync -az --exclude "seed_*/" --exclude "grounding/" --exclude "pending_rows.json" --exclude "tmp/" "$REMOTE/benchmark/running_results_large_pixel26_gripper_rosame_i_milp_26/" benchmark/running_results_large_pixel26_gripper_rosame_i_milp_26/ 2>/dev/null || echo "not there yet: benchmark/running_results_large_pixel26_gripper_rosame_i_milp_26"
echo "gripper rosame_i_milp_26: $(ls benchmark/running_results_large_pixel26_gripper_rosame_i_milp_26/*/*/testing/*/fold_result.json 2>/dev/null | wc -l | tr -d " ") scored cells"
mkdir -p benchmark/running_results_large_pixel26_hanoi_rosame_i_26
rsync -az --exclude "seed_*/" --exclude "grounding/" --exclude "pending_rows.json" --exclude "tmp/" "$REMOTE/benchmark/running_results_large_pixel26_hanoi_rosame_i_26/" benchmark/running_results_large_pixel26_hanoi_rosame_i_26/ 2>/dev/null || echo "not there yet: benchmark/running_results_large_pixel26_hanoi_rosame_i_26"
echo "hanoi rosame_i_26: $(ls benchmark/running_results_large_pixel26_hanoi_rosame_i_26/*/*/testing/*/fold_result.json 2>/dev/null | wc -l | tr -d " ") scored cells"
mkdir -p benchmark/running_results_large_pixel26_hanoi_rosame_i_milp_26
rsync -az --exclude "seed_*/" --exclude "grounding/" --exclude "pending_rows.json" --exclude "tmp/" "$REMOTE/benchmark/running_results_large_pixel26_hanoi_rosame_i_milp_26/" benchmark/running_results_large_pixel26_hanoi_rosame_i_milp_26/ 2>/dev/null || echo "not there yet: benchmark/running_results_large_pixel26_hanoi_rosame_i_milp_26"
echo "hanoi rosame_i_milp_26: $(ls benchmark/running_results_large_pixel26_hanoi_rosame_i_milp_26/*/*/testing/*/fold_result.json 2>/dev/null | wc -l | tr -d " ") scored cells"
mkdir -p benchmark/running_results_large_pixel26_npuzzle_rosame_i_26
rsync -az --exclude "seed_*/" --exclude "grounding/" --exclude "pending_rows.json" --exclude "tmp/" "$REMOTE/benchmark/running_results_large_pixel26_npuzzle_rosame_i_26/" benchmark/running_results_large_pixel26_npuzzle_rosame_i_26/ 2>/dev/null || echo "not there yet: benchmark/running_results_large_pixel26_npuzzle_rosame_i_26"
echo "npuzzle rosame_i_26: $(ls benchmark/running_results_large_pixel26_npuzzle_rosame_i_26/*/*/testing/*/fold_result.json 2>/dev/null | wc -l | tr -d " ") scored cells"
mkdir -p benchmark/running_results_large_pixel26_npuzzle_rosame_i_milp_26
rsync -az --exclude "seed_*/" --exclude "grounding/" --exclude "pending_rows.json" --exclude "tmp/" "$REMOTE/benchmark/running_results_large_pixel26_npuzzle_rosame_i_milp_26/" benchmark/running_results_large_pixel26_npuzzle_rosame_i_milp_26/ 2>/dev/null || echo "not there yet: benchmark/running_results_large_pixel26_npuzzle_rosame_i_milp_26"
echo "npuzzle rosame_i_milp_26: $(ls benchmark/running_results_large_pixel26_npuzzle_rosame_i_milp_26/*/*/testing/*/fold_result.json 2>/dev/null | wc -l | tr -d " ") scored cells"

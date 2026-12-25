cd /home/zhp/ftp_next

GPU=1
OUT=$(mktemp -d "$PWD/outputs/q21_s42_XXXXXX")

tmux new-session -d -s q21_s42 -c "$PWD" \
  env OUT="$OUT" CUDA_VISIBLE_DEVICES="$GPU" bash -euc '
exec >"$OUT/run.log" 2>&1

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

PYTHON=/home/zhp/.conda/envs/mamba/bin/python
PROBE=tools/probe_disc_boundary_directions.py
STUDY=outputs/disc_alignment_pct10_s42_20261215
SPIDER_DIR=/data/zhp/dataset_spine_for_next/spider

ARGS=(--study "$STUDY" --spider "$SPIDER_DIR" --out "$OUT")

echo "===== Z0 Text ====="
"$PYTHON" -u "$PROBE" text --out "$OUT"

echo "===== Z1 GT ====="
"$PYTHON" -u "$PROBE" gt "${ARGS[@]}" \
  --device cuda:0 --batch 128

echo "===== Z2 Predict ====="
"$PYTHON" -u "$PROBE" predict "${ARGS[@]}" \
  --device cuda:0 --batch 128

echo "===== Check completeness ====="
"$PYTHON" - "$OUT" "$STUDY" <<"PY"
import json, sys
from pathlib import Path
out, study = map(Path, sys.argv[1:])
split = json.loads((study / "pct10/B/split.json").read_text())
for stage, key in [("z1", "labeled_cases"), ("z2", "validation_cases")]:
    cases = json.loads((out / "anchors" / f"anchors_{stage}.json").read_text())["cases"]
    if set(cases) != set(split[key]):
        raise SystemExit(f"{stage} incomplete")
    print(stage, len(cases), "cases OK")
PY

test -s "$OUT/prediction_hashes.json"

echo "===== Score ====="
"$PYTHON" -u "$PROBE" score "${ARGS[@]}"

echo "===== Q21 COMPLETED ====="
'

echo "输出目录：$OUT"
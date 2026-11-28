#!/usr/bin/env bash
# End-to-end, resumable pipeline:
#   data collection -> preprocessing -> profile -> pretraining -> fine-tuning
#   -> model selection -> test evaluation -> ONNX export -> calibration
#   -> anchoring -> tests/build -> browser benchmark
#
#   cd training && PYTHON=.venv/bin/python ./pipeline.sh            # run / resume everything
#   FORCE=pretrain ./pipeline.sh                                    # redo one stage (and keep later stamps)
#
# Every stage writes state/<stage>.done when it finishes; re-running skips
# finished stages. Training stages resume from out/<name>.last.pt.
# Logs: logs/<stage>.log
set -euo pipefail
cd "$(dirname "$0")"
# The whole body is a function so bash parses it fully before running:
# editing this file while a long run is in progress is then safe.
main() {

PY=${PYTHON:-python3}
CHESSCOM_USER=${CHESSCOM_USER:-fearandloathing64}
LICHESS_MONTH=${LICHESS_MONTH:-2026-10}
BAND_LO=${BAND_LO:-1700}
BAND_HI=${BAND_HI:-2000}
LICHESS_GAMES=${LICHESS_GAMES:-100000}
CAL_GAMES=${CAL_GAMES:-160}
JOBS=${JOBS:-4}
ROOT=$(cd .. && pwd)
MODELS=$ROOT/public/models
mkdir -p state logs out reports "$MODELS"

stage() { # stage <name> <command...>
  local name=$1; shift
  if [[ -f state/$name.done && "${FORCE:-}" != "$name" ]]; then
    echo "[skip] $name"; return
  fi
  echo "[run ] $name  ($(date -u +%H:%M:%S))"
  if "$@" > "logs/$name.log" 2>&1; then
    date -u > "state/$name.done"; echo "[done] $name  ($(date -u +%H:%M:%S))"
  else
    echo "[FAIL] $name, see training/logs/$name.log"; tail -20 "logs/$name.log"; exit 1
  fi
}

# ---- 1. data -------------------------------------------------------------
stage fetch_chesscom $PY fetch_chesscom.py --user "$CHESSCOM_USER" --out data/josh/chesscom.pgn
stage fetch_lichess $PY fetch_lichess.py --month "$LICHESS_MONTH" --band "$BAND_LO" "$BAND_HI" \
  --games "$LICHESS_GAMES" --out data/lichess/sample.pgn
stage prep_josh $PY preprocess.py --pgn data/josh/chesscom.pgn --player "$CHESSCOM_USER" \
  --splits 0.8 0.1 0.1 --out data/cache/josh
stage prep_lichess $PY preprocess.py --pgn data/lichess/sample.pgn --rating-band "$BAND_LO" "$BAND_HI" \
  --splits 0.95 0.05 0 --out data/cache/lichess
stage profile $PY build_profile.py --pgn data/josh/chesscom.pgn --player "$CHESSCOM_USER" \
  --display-name Josh --time-class blitz --out "$MODELS/profile.json"

# ---- 2. training ---------------------------------------------------------
# Pretraining architectures (benchmarked against each other after fine-tuning).
stage pretrain_s $PY train.py --data data/cache/lichess --name pre_s --blocks 6 --channels 64 \
  --epochs "${PRE_EPOCHS_S:-2}" --lr 1e-3 --eval-every 1000 --patience 6
stage pretrain_m $PY train.py --data data/cache/lichess --name pre_m --blocks 8 --channels 96 \
  --epochs "${PRE_EPOCHS_M:-1}" --lr 1e-3 --eval-every 1000 --patience 6

# Fine-tuning grid on Josh's own moves (selection on Josh VAL only).
for arch in s m; do
  stage ft_${arch}_lr3e4 $PY train.py --data data/cache/josh --init out/pre_${arch}.best.pt \
    --name ft_${arch}_lr3e4 --epochs 10 --lr 3e-4 --batch-size 256 --patience 3
  stage ft_${arch}_lr1e4 $PY train.py --data data/cache/josh --init out/pre_${arch}.best.pt \
    --name ft_${arch}_lr1e4 --epochs 10 --lr 1e-4 --batch-size 256 --patience 3
  stage ft_${arch}_replay $PY train.py --data data/cache/josh --init out/pre_${arch}.best.pt \
    --name ft_${arch}_replay --replay data/cache/lichess --replay-frac 0.5 \
    --epochs 10 --lr 3e-4 --batch-size 256 --patience 3
done
# Baseline: same small net trained on Josh's games only (no pretraining).
stage scratch_s $PY train.py --data data/cache/josh --name scratch_s --blocks 6 --channels 64 \
  --epochs 20 --lr 1e-3 --batch-size 256 --patience 4

# ---- 3. selection + held-out test ----------------------------------------
stage select $PY select_model.py --out reports/selection.json
stage temperature $PY fit_temperature.py "$(cat reports/best_ckpt.txt)" --out reports/temperature.json
stage export $PY export_onnx.py "$(cat reports/best_ckpt.txt)" "$MODELS/josh-policy.onnx" \
  --optimize --verify data/cache/josh/test.npz --report reports/export.json

# ---- 4. calibration (Node, same code + engine as the browser) -------------
stage strength_classic bash -c "cd '$ROOT' && npx tsx bench/strength.ts --positions 1200 --jobs $JOBS --out training/reports/strength_classic.json"
stage calibrate bash -c "cd '$ROOT' && npm run calibrate -- --games $CAL_GAMES --jobs $JOBS"
stage strength bash -c "cd '$ROOT' && npx tsx bench/strength.ts --positions 1200 --jobs $JOBS --modes josh2,boss"
stage anchor bash -c "cd '$ROOT' && npm run anchor -- --ladder depth1,depth3,depth5,skill0,skill3,1320,1500 --jobs $JOBS"   # classic
stage anchor_josh2 bash -c "cd '$ROOT' && npm run anchor -- --mode josh2 --ladder skill3,1320,1500,1700 --jobs $JOBS"
stage anchor_boss bash -c "cd '$ROOT' && npm run anchor -- --mode boss --ladder 1500,1700,1900,2100,2400 --jobs $JOBS"

# ---- 5. validation --------------------------------------------------------
stage tests bash -c "cd '$ROOT' && npm test && npx tsc --noEmit && $PY training/test_encoding.py && npm run build"
stage browser_bench bash -c "cd '$ROOT' && node scripts/browser-bench.mjs --out training/reports/browser.json"

echo "pipeline complete; reports in training/reports/"
}
main "$@"
exit

# Training Josh's network

## One command

```bash
cd training
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt zstandard onnxruntime
PYTHON=.venv/bin/python ./pipeline.sh            # logs: training/logs/, reports: training/reports/
```

`pipeline.sh` runs every stage below and is resumable:

- **Stages:** download, preprocess, profile, 2 pretraining runs, 6 fine-tunes plus a Josh-only baseline, selection, temperature fit, export, strength matching, calibration, anchors, tests, browser benchmark.
- **Resuming:** each finished stage leaves `state/<stage>.done`. Training resumes from `out/<name>.last.pt`.
- **Redoing a stage:** `FORCE=<stage>`.
- **Settings:** `CHESSCOM_USER`, `LICHESS_MONTH`, `BAND_LO`/`BAND_HI`, `LICHESS_GAMES`, `CAL_GAMES`, `JOBS`.
- **Network access:** needs `api.chess.com` and `database.lichess.org`.
- **Hardware:** CUDA or Apple Metal is used automatically when present; otherwise CPU (a full CPU run took ~8 h on 4 cores).

The manual steps below are what the pipeline runs.

Produces the three files the app loads from `public/models/`:

| File | From | Used for |
| --- | --- | --- |
| `profile.json` | `build_profile.py` | opening repertoire, rating estimate, style stats |
| `josh-policy.onnx` | `train.py` → `export_onnx.py` | "what would Josh play here?" |
| `calibration.json` | `npm run calibrate` | measured mode settings |

## Setup

```bash
cd training
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## 1. Get the games

Export **all** of Josh's games as PGN, with clock comments if possible:

- lichess: `https://lichess.org/api/games/user/<name>?clocks=true` (or Profile → Export games)
- chess.com: Archive → Download, per month

Put them in `training/data/josh/` (git-ignored). List **every** username Josh
uses under `--player`.

## 2. Profile

```bash
python fetch_chesscom.py --user fearandloathing64 --out data/josh/chesscom.pgn
python build_profile.py --pgn data/josh/chesscom.pgn --player fearandloathing64 \
    --display-name Josh --time-class blitz --out ../public/models/profile.json
```

## 3. Network

A few thousand games is too little to learn chess from scratch, so use the
Maia recipe: pretrain on human games **near Josh's rating**, then fine-tune on
Josh's own moves.

```bash
python fetch_lichess.py --month 2026-10 --band 1700 2000 --games 100000 --out data/lichess/sample.pgn
python preprocess.py --pgn data/josh/chesscom.pgn --player fearandloathing64 --splits 0.8 0.1 0.1 --out data/cache/josh
python preprocess.py --pgn data/lichess/sample.pgn --rating-band 1700 2000 --splits 0.95 0.05 0 --out data/cache/lichess

python train.py --data data/cache/lichess --name pre_s --epochs 2 --eval-every 1000 --patience 6
python train.py --data data/cache/josh --init out/pre_s.best.pt --name ft_s_lr1e4 --epochs 10 --lr 1e-4 --batch-size 256

python select_model.py                      # 1-SE rule on Josh val; reports test once
python fit_temperature.py $(cat reports/best_ckpt.txt)
python export_onnx.py $(cat reports/best_ckpt.txt) ../public/models/josh-policy.onnx \
    --optimize --verify data/cache/josh/test.npz --report reports/export.json
```

`train.py` prints **val_top1** after each epoch: how often the net's first
choice is exactly the move Josh played in games it never saw. That is the
faithfulness metric for Classic Josh. Maia-style models get roughly 50% on
humans; expect lower if you have few games. Compare it with the base model
(fine-tuning should raise it).

Moves played with under 10 s on the clock are skipped (`--min-clock`), since
time-scramble moves aren't his real style.

## 4. Strength match, calibrate, anchor

```bash
cd ..
npm run strength -- --out training/reports/strength_classic.json   # Classic temperature from Josh's real move quality
npm run calibrate -- --games 160 --jobs 4
npm run anchor                                                      # Classic vs Stockfish UCI_Elo ladder
```

## Encoding contract

`encoding.py` must stay identical to `src/core/encoding.ts`. After changing
either, run:

```bash
npx vitest run tests/encoding.test.ts   # regenerates tests/fixtures/encoding.json
python training/test_encoding.py
```

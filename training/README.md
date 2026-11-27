# Training Josh's network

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
python build_profile.py --pgn data/josh/*.pgn --player josh_lichess JoshOnChessCom \
    --display-name Josh --out ../public/models/profile.json
```

## 3. Network

A few thousand games is too little to learn chess from scratch, so use the
Maia recipe: pretrain on human games **near Josh's rating**, then fine-tune on
Josh's own moves.

```bash
# a) general human play at Josh's level (a lichess monthly dump, decompressed;
#    a few million positions is plenty)
python train.py --pgn data/lichess_db_standard_rated_2025-01.pgn \
    --rating-band 1350 1650 --max-positions 4000000 --epochs 2 --out out/base.pt

# b) Josh himself; the most recent 10% of his games are held out
python train.py --pgn data/josh/*.pgn --player josh_lichess JoshOnChessCom \
    --init out/base.pt --epochs 8 --lr 3e-4 --out out/josh.pt

python export_onnx.py out/josh.pt ../public/models/josh-policy.onnx
```

`train.py` prints **val_top1** after each epoch: how often the net's first
choice is exactly the move Josh played in games it never saw. That is the
faithfulness metric for Classic Josh. Maia-style models get roughly 50% on
humans; expect lower if you have few games. Compare it with the base model
(fine-tuning should raise it).

Moves played with under 10 s on the clock are skipped (`--min-clock`), since
time-scramble moves aren't his real style.

## 4. Calibrate

```bash
cd .. && npm run calibrate -- --games 160 --jobs 4
npm run anchor -- --mode classic          # optional absolute sanity check
```

## Encoding contract

`encoding.py` must stay identical to `src/core/encoding.ts`. After changing
either, run:

```bash
npx vitest run tests/encoding.test.ts   # regenerates tests/fixtures/encoding.json
python training/test_encoding.py
```

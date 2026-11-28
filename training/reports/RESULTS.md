# Pipeline results (2026-11-28)

Run with `training/pipeline.sh` on a 4-core Xeon VM, CPU only (no CUDA or
Metal available). Raw numbers are in the JSON files in this folder.

## Data

| Dataset | Source | Games | Positions (train / val / test) |
|---|---|---|---|
| Josh | chess.com API, user `fearandloathing64`, Apr–Nov 2026 (1,227 blitz, 415 bullet; 5 games under 2 moves dropped; no duplicates or variants) | 1,642 | 42,490 / 5,402 / 5,757 |
| Pretraining | lichess DB 2026-10, rated, 60–300 s, at least one player rated 1700–2000, clocks present (100,000 kept of 398,184 scanned) | 100,000 | 5,335,804 / 281,433 / – |

- **Splits** are chronological and by whole game. Josh's test set is his most recent week (2026-11-20 to 11-27), and validation is the week before it.
- **Clock filter:** moves played with under 10 s on the clock are dropped, both in training and in strength matching.
- **No Lichess account:** `fearandloathing64` doesn't exist on Lichess and none is configured, so only Chess.com data is used.
- **Rating band:** Josh is ~1580 in Chess.com blitz. The Lichess band of 1700–2000 is a rule-of-thumb conversion, not a measured one.

## Model (Josh's held-out TEST week; no test data was used for selection)

| Model | Params | top-1 | top-3 | top-5 | loss |
|---|---|---|---|---|---|
| random legal move | – | 6.8% | 16.8% | 24.6% | 3.210 |
| Josh-only, no pretraining (6×64) | 459k | 41.5% | 66.1% | 76.3% | 2.045 |
| Lichess pretrained only, small (6×64) | 459k | 49.7% | 79.0% | 87.7% | 1.549 |
| Lichess pretrained only, medium (8×96) | 1.35M | 50.2% | 78.2% | 87.7% | 1.556 |
| fine-tuned medium, lr 1e-4 | 1.35M | 57.1% | 80.7% | 88.9% | 1.390 |
| **fine-tuned small, lr 1e-4 (shipped)** | **459k** | **56.4%** | **81.3%** | **89.5%** | **1.383** |

Six fine-tuning configurations were tried: 2 sizes × {lr 3e-4, lr 1e-4, 50% Lichess replay}.

- **Selection:** the one-standard-error rule on Josh's *validation* loss. The medium model had the lowest loss, but the small model was within one paired SE, so the smaller, faster model won.
- **Gain from fine-tuning:** +6.7 points top-1 and −0.166 loss over the pretrained-only small model.

## Faithful ability: per-move quality on Josh's own positions

Setup: 1,200 positions sampled from Josh's test games, all scored by the same Stockfish at depth 10. "Loss" means win probability lost compared with the best move.

| | Avg loss / move | Blunders (>15%) |
|---|---|---|
| Josh's real moves | 3.88% (SE 0.22) | 5.5% |
| Classic Josh at T=1.12 (NLL-optimal temperature) | 5.64% | 9.9% |
| **Classic Josh at T=0.2 (shipped)** | **4.04%** | **5.9%** |
| Josh 2.0 | 2.74% | 1.8% |
| Final Boss | 1.13% | 0.08% |

The temperature that best fits Josh's move *distribution* (1.12) gives roughly 1.7× his real blunder rate, because random sampling deviates from the top move where Josh would have calculated. So Classic samples at T=0.2: the highest temperature whose loss is within one SE of Josh's.

The trade-off is variety. Classic plays the network's #1 move about 90% of the time. Josh himself plays it 56% of the time, though his deviations aren't random.

## Relative strength (bot vs bot, 0.7× mobile time budget, paired openings)

| | Gap | 95% CI | Games |
|---|---|---|---|
| Josh 2.0 vs Classic | **+216** | +178 … +261 | 320 (search run + independent confirmation) |
| Final Boss vs Josh 2.0 | **+500** | +431 … +608 | 160 |
| Final Boss vs Classic (derived) | ≈ +717 | +619 … +815 | sum of the two above |

**Josh 2.0's dial.** Josh 2.0 runs the engine check on 67.5% of moves (`assistRate` 0.675) and plays the rest on intuition. The first two calibration attempts are kept in this folder:

1. Tuning filter *strictness* gave +690 to +760 even at lenient settings, because removing blunders alone dominates. The strictness dial couldn't get down into the target band.
2. `assistRate` at Classic T=1.12 gave +273. That attempt was superseded when Classic's temperature was corrected.

**Style retention.** Share of decided (non-book) moves that were the network's #1 / top-3 choice: Classic 90.6% / 99.4%, Josh 2.0 86.2% / 99.5%, Final Boss 67.7% / 93.5%.

## Absolute anchors (Stockfish 18 lite `UCI_Elo`, 100 ms/move, 40 games per rung)

| Mode | W-D-L per rung | Performance |
|---|---|---|
| Classic | 1320: 19-1-20 · 1500: 15-2-23 · 1700: 8-3-29 · 1900: 5-3-32 | ~1439 (rungs range 1311–1615) |
| Josh 2.0 | 1320: 35-0-5 · 1500: 26-4-10 · 1700: 22-3-15 · 1900: 15-4-21 · 2100: 11-0-29 | ~1781 (rungs 1647–1932) |
| Final Boss | 1700: 39-1-0 · 1900–2400: 120-0-0 · 2700: 35-5-0 | ≥ 2400; one-rung estimate ~3170 |

How to read these:

- **They are not Chess.com or Lichess ratings.** Stockfish's limited levels were calibrated against engines at longer time controls, and the per-rung performance numbers aren't consistent with one another. They only place the modes in order on one engine scale. On that scale Josh 2.0 sits about +340 above Classic, larger than the head-to-head +216; the head-to-head figure has 8× as many games per comparison.
- **Classic's link to Josh's real ability is the per-move quality match above**, not these anchors.
- **An earlier anchor run was invalid** and is kept as `*_INVALID_*`. A bug made the strength-limited Stockfish play its strongest move instead of its chosen, weakened move. It's fixed in `UciEngine.bestMove()` and covered by a test.

## Browser deployment

Measured with Chromium only: desktop (1366×900) and Pixel 7 emulation with 4× CPU throttling. WebKit/iOS Safari couldn't be tested in this environment.

| | Desktop | Mobile (emulated) |
|---|---|---|
| Time to ready | 0.52 s | 0.92 s |
| Network inference (median) | 3–5 ms | 5–7 ms |
| Classic move (median) | 6 ms | 20 ms |
| Josh 2.0 move (median) | 337 ms | 346 ms |
| Final Boss move (median) | 983 ms | 989 ms |
| Renderer memory (whole page incl. workers, minus a blank-page baseline of ~80 MB) | +239 MB | +238 MB |
| Page errors | none | none |

Engine time is a fixed budget, so latency barely changes with CPU speed. Throttling in Chromium mainly slows the main thread, so real low-end phones may need longer to load.

**Download size** (gzip −9; ~21.4 MB raw):

| Asset | gzip |
|---|---|
| Stockfish WASM | 5.61 MB |
| ONNX Runtime WASM | 3.10 MB |
| Personal model | 1.70 MB |
| JS + CSS + profile | ~0.1 MB |
| **Total** | **10.5 MB** |

**Model export.**

- Shipped: optimized fp32 ONNX, 1.84 MB. It matches PyTorch's top move on 100% of 4,000 test positions and runs in 0.65 ms per position on one CPU thread.
- Rejected: int8 (0.49 MB). It matched PyTorch's top move on only 97.2% of positions (the bar is 99%) and ran slower on CPU.

**Tests.** 19 TypeScript tests, typecheck, Python/TS encoding parity and the production build all pass.

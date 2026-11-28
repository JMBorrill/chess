# Play Josh

A browser chess opponent that plays like Josh: his openings, his habits, his
kind of mistakes. Three difficulty modes, everything runs on the device in
Web Workers.

| Mode | What it is |
| --- | --- |
| **Classic Josh** | Josh's personal network on its own: his repertoire, then moves sampled from his predicted move distribution. No engine help, so it makes his real mistakes too. |
| **Josh 2.0** (default) | Josh's network proposes and Stockfish checks, on 67.5% of moves; the rest are played on intuition. Blunders and needless material losses are filtered out, and his style picks among what's left. Target +200–300 Elo over Classic, **measured +216 (95% CI +178…+261)**. |
| **Final Boss** | Engine top moves are always candidates, the filters are strict and the search is deeper. Style only breaks ties between strong moves. |

## Current model and results

These come from an automated run on Josh's 1,642 Chess.com games (`fearandloathing64`), pretrained on 100,000 rating-matched Lichess games. Full details: [training/reports/RESULTS.md](training/reports/RESULTS.md).

- **Personal network.** It predicts Josh's exact move 56.4% of the time (top-5: 89.5%) on his most recent, held-out week of games. That's up from 49.7% for the generic rating-matched model. Size: 1.84 MB ONNX, ~5 ms per position in the browser.
- **Classic Josh matches Josh's real move quality** on his own positions: 4.04% vs 3.88% average win probability lost per move, and 5.9% vs 5.5% blunders.
- **Relative strength from benchmark games.**

  | Matchup | Gap | 95% CI |
  |---|---|---|
  | Josh 2.0 vs Classic | +216 Elo | +178…+261 |
  | Final Boss vs Josh 2.0 | +500 Elo | +431…+608 |

  These are bot-vs-bot gaps measured against the model of Josh, not Chess.com or Lichess ratings.

## Quick start

```bash
npm install        # also copies the Stockfish WASM into public/engine/
npm run dev        # http://localhost:5173
npm test
npm run build      # static site in dist/, host it anywhere
```

The trained model, profile and calibration are committed in `public/models/`.
Without them, the app falls back to a generic style prior and the badge says
**"no personal model"**. To rebuild everything from scratch, run
`training/pipeline.sh` (see [training/README.md](training/README.md)). To ship
the site, see [DEPLOY.md](DEPLOY.md) (`npm run package`).

## How a move is chosen

`src/ai/hybrid.ts`, `decideMove()`:

1. **Repertoire.** In the opening, Josh's own book moves (built from his
   games) are sampled by how often he played them. In Josh 2.0 and Final Boss
   the engine vetoes a book move that is refuted in this exact position.
2. **Candidates.** The personal network ranks every legal move. The top moves
   covering ~90% of the probability mass (capped) become candidates. Final
   Boss also adds the engine's top 3.
3. **Evaluation.** Stockfish runs a short unrestricted "scout" search,
   overlapped with network inference. Then it runs **one** restricted MultiPV
   search (`searchmoves`) over all candidates, so every score comes from the
   same depth.
4. **Filters.** Loss is measured in win probability, not centipawns, so −2
   in a level position counts as a blunder but −2 at +9 doesn't.
   - over `slipLoss` → *blunder*, always rejected
   - over `maxLoss` → rejected unless this move rolled a **slip** (`slipRate`), which keeps it believably human
   - more than `materialGuardCp` behind the best move while win% barely moves → *needless material loss*, rejected
5. **Style choice.** Survivors are scored `styleWeight·ln p(Josh) − accuracyWeight·loss%`
   and sampled with a softmax at `choiceTemperature`. When several moves are
   strong, the one Josh is likelier to play usually wins.
6. **Fallback.** If every move Josh would consider is bad, play the engine
   top move he finds most natural.

Open **"Why did Josh play that?"** under the board to see the candidates,
Josh's probability for each, the win% lost, and why moves were rejected.

## Calibration, not assumptions

The mode settings in `src/ai/modes.ts` are starting points. The real Elo gap
depends on the trained model, so it is measured:

```bash
npm run calibrate -- --games 160 --jobs 4
```

This plays paired-opening benchmark games, Josh 2.0 vs Classic Josh, using the
same Stockfish build, the same code and the mobile time scale (0.7). It
bisects Josh 2.0's `assistRate` (the fraction of moves that get the engine
check) until the measured gap lands in 200–300, then confirms the result with
an independent match. Next it measures Final Boss against Josh 2.0 and
escalates Boss's level if Boss isn't clearly stronger. Before any of this,
`npm run strength` sets Classic's sampling temperature so its per-move quality
matches Josh's real moves. The results go to `public/models/calibration.json`,
which the app loads and shows on the mode buttons.

Other tools:

```bash
npm run bench  -- --a boss --b josh2 --games 100 --jobs 4 --pgn scratch/games.pgn
npm run anchor -- --mode classic --ladder 1320,1500,1700   # Classic vs strength-limited Stockfish
```

`anchor` checks the "faithful ability" side: Classic Josh's performance
against a Stockfish ladder should land near the rating in `profile.json`.
Stockfish's `UCI_Elo` scale is not a lichess or chess.com scale and starts at
1320, so treat it as a sanity check, not a rating.

Note that the Elo gap is measured against Classic Josh, a model of Josh, not
against Josh himself. Self-play between related players can over- or
under-state a gap against real humans, so the CI should be read as "this
config is about this much stronger than the model of you".

## Performance on phones

- **Stockfish 18 lite, single-threaded WASM** (~7 MB, cached after the first
  load). It runs in its own Worker and needs no COOP/COEP headers, so it works on
  iOS Safari and plain static hosting.
- **Personal network**: about 0.5M parameters, 1.8 MB ONNX, a few ms per position
  in ONNX Runtime Web (WASM, single thread, in its own Worker). The ORT runtime
  is only downloaded when a model exists.
- Network inference overlaps the engine's scout search.
- Engine budgets are scaled per device (`src/ai/device.ts`: 0.5×–1×), and
  calibration runs at the phone scale by default. Typical replies: Classic
  ≈ instant, Josh 2.0 ≈ 0.3–0.5 s, Final Boss ≈ 1–1.4 s.

## Layout

```
src/core/encoding.ts   board/move tensor layout (mirrored in training/encoding.py)
src/ai/hybrid.ts       the decision system
src/ai/modes.ts        mode definitions + calibration overrides
src/ai/profile.ts      repertoire + style profile
src/engine/            UCI driver + Stockfish worker
src/policy/            ONNX policy worker + heuristic fallback
bench/                 Node benchmark, calibration and anchoring
training/              PGN → profile.json + josh-policy.onnx
public/models/         where the trained model, profile and calibration go
```

## Licence

GPL-3.0-or-later (Stockfish and chessground are GPL-3.0).

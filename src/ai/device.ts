/**
 * Scales engine time budgets to the device so a move arrives in well under
 * a second on mid-range phones. Stockfish's strength drops only slowly with
 * time, and calibration (bench/) is run at the same scaled budgets.
 */
export function deviceTimeScale(): number {
  const nav = navigator as Navigator & { deviceMemory?: number };
  const cores = nav.hardwareConcurrency ?? 4;
  const mem = nav.deviceMemory ?? 8;
  const mobile = /Android|iPhone|iPad|iPod|Mobile/i.test(nav.userAgent);
  if (cores <= 2 || mem <= 2) return 0.5;
  if (mobile || cores <= 4 || mem <= 4) return 0.7;
  return 1;
}

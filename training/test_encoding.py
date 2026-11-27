"""Checks the Python encoder against the TS-generated fixture.

    npx vitest run tests/encoding.test.ts   # (re)writes tests/fixtures/encoding.json
    python training/test_encoding.py
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from encoding import encode_fen, move_index  # noqa: E402

fixture = pathlib.Path(__file__).parent.parent / "tests" / "fixtures" / "encoding.json"
cases = json.loads(fixture.read_text())
for c in cases:
    planes = encode_fen(c["fen"]).reshape(-1)
    hot = np.nonzero(planes)[0].tolist()
    assert hot == c["hot"], f"plane mismatch for {c['fen']}"
    white = c["fen"].split()[1] == "w"
    for uci, idx in c["moves"].items():
        assert move_index(uci, white) == idx, f"move index mismatch {uci} in {c['fen']}"
print(f"ok: {len(cases)} positions match the TypeScript encoder")

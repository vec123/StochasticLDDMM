"""Record the regression goldens from the CURRENT code.

Run from the repository root:

    python -m tests.regression.capture_golden

Only re-run this deliberately, on a commit whose behaviour is the reference --
the goldens are what later refactors are held to.
"""

import os
import tempfile

import torch

from tests.regression.scenarios import run_all

GOLDEN_DIR = os.path.join(os.path.dirname(__file__), "golden")


def main():
    os.makedirs(GOLDEN_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        results = run_all(tmp)
    for name, result in results.items():
        torch.save(result, os.path.join(GOLDEN_DIR, f"{name}.pt"))
        print(f"[golden] {name}: {len(result['records'])} steps, "
              f"final loss {result['records'][-1]['loss']:.6g}")


if __name__ == "__main__":
    main()

"""Build the Task 1 c7 file and check by SHA-256 that it is the same file we built during the challenge.

Run from the repository root:
    VEC_DATA_DIR=/path/to/data OMP_NUM_THREADS=1 uv run python scripts/build_c7.py --out out/T1_c7.h5ad
"""
import argparse, hashlib, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vec_t1 import dataio
from vec_t1.pipeline import BOARD, build_c7

EXPECTED = "865885f594b4"   # first 12 hex digits of the SHA-256 of our original T1_test__claude_c7_core100_fblend075_rn.h5ad

p = argparse.ArgumentParser()
p.add_argument("--out", default="out/T1_test__claude_c7_core100_fblend075_rn.h5ad")
p.add_argument("--alpha", type=float, default=0.75)
args = p.parse_args()
X, genes = build_c7(args.alpha)
out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
dataio.write(out, X, genes, BOARD)
sha = hashlib.sha256(out.read_bytes()).hexdigest()
print(f"wrote {out} | cells {X.shape[0]}, genes {X.shape[1]} | sha256 {sha[:12]}")
if args.alpha == 0.75:
    print("same as our original c7 file" if sha.startswith(EXPECTED) else f"DIFFERENT from our original c7 file ({EXPECTED})")

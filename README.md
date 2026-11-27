# Shift the mean without breaking the cells

A small, tested function for single-cell forecasting, a check of it on public cells with the official
Virtual Embryo Challenge scorer, and the Task 1 pipeline it came from (TeamDino, Human track).

## The finding

Most Task 1 baselines predict a future stage in two steps: estimate how the average expression changes,
then write that change into a set of cells. The usual way to write it is to add the per-gene shift to
every cell (the "pseudobulk shift").

Adding is the wrong way to write it. On the public sample cells, with the official scorer and a shift
that points the right way, adding **lowers the distribution scores below doing nothing at all**. Real
cells are about 88% zeros. Adding a number to every cell turns those zeros into small positive values, so
the result has the right average and the wrong shape.

`retarget_mean` moves the same average by switching genes on in silent cells and off in expressing
cells. The change-of-expression scores stay the same, and the distribution scores improve.

![MMD and variogram error for the two ways of applying a shift](results/public_sample_check.png)

Ten random splits, mean (sd). The left axis of the figure starts at 0.09.

| method | shift applied | de_score ↑ | de_direction ↑ | mmd_u ↓ | variogram ↓ | zero fraction |
|---|---|---|---|---|---|---|
| no shift (copy_last) | 0 | 0 | 0 | 0.1135 (0.0029) | 0.0025 (0.0001) | 0.878 |
| add | 0.5 | 0.493 (0.083) | 0.356 (0.021) | 0.1154 (0.0032) | 0.0043 (0.0003) | 0.665 |
| **switch** | 0.5 | 0.479 (0.092) | 0.358 (0.017) | **0.1020** (0.0032) | **0.0019** (0.0002) | 0.877 |
| add | 1.0 | 0.493 (0.083) | 0.360 (0.019) | 0.1185 (0.0035) | 0.0077 (0.0005) | 0.665 |
| **switch** | 1.0 | 0.486 (0.084) | 0.358 (0.017) | **0.1010** (0.0047) | 0.0029 (0.0002) | 0.878 |

The real target cells have a zero fraction of 0.875.

- `mmd_u` and `variogram`: switching beats adding in 10 of 10 splits at every shift size.
- `de_score`: adding is slightly ahead (by 0.005 to 0.014, inside the spread between splits).
  `de_direction` is a tie. Switching does not buy change-of-expression points; it stops you paying for
  them in distribution points.
- Task 1 is scored as 0.25 DES + 0.25 DCS + 0.30 MMD + 0.20 Var, so half of the score is on the side that
  adding damages.

Raw numbers: [`results/public_sample_check.json`](results/public_sample_check.json),
[`results/public_sample_check.txt`](results/public_sample_check.txt).

### What this check does and does not show

- **Data.** The two 150-cell Task 1 samples that ship with [veckit](https://github.com/aristoteleo/veckit)
  (`sample_8.5.h5ad` as source, `sample_9.5.h5ad` as target). Nothing from the registered challenge
  download is used.
- **Design.** The target cells are split in half. One half supplies the direction (its mean minus the
  source mean). The other half is the held-out truth. Both methods receive the same target mean, so the
  only difference is how the shift is written into the cells.
- **It is not a forecast.** The direction comes from real later-stage cells. The check isolates the last
  step of a pipeline and says nothing about how to find the direction.
- **It is small.** 150 cells per stage. Read the spread over splits, not a single run.

## Reproduce it

Two minutes on a laptop, no challenge account needed.

```bash
git clone https://github.com/aristoteleo/veckit
```

```bash
uv sync
```

```bash
uv run --with veckit python demo/public_sample_check.py --samples veckit/data --splits 10 --alpha 0.25 0.5 1.0
```

Tests (synthetic data, a few seconds):

```bash
uv run --with pytest python -m pytest -q
```

Without `uv`: Python 3.12, `pip install numpy scipy pandas anndata scikit-learn veckit`, then run the
same script with `python`.

## Use it in your own pipeline

```python
from vec_t1.realize import retarget_mean

# X: cells x genes, log1p CP10K (dense float32).  shift: one value per gene.
target = (X.mean(0) + shift).clip(min=0)
X_new = retarget_mean(X, target, seed=0, cap=True)
```

Then renormalise each cell back to 10,000 counts (`vec_t1.step4_normalize.renorm`). The function is one
file, [`src/vec_t1/realize.py`](src/vec_t1/realize.py), and needs only numpy and scikit-learn.

How it works, per gene:

1. **Mean must go down.** Among the cells that express the gene, switch off the ones whose neighbours
   express it least, until enough expression has been removed.
2. **Mean must go up.** Among the silent cells, switch on the ones whose neighbours express it most. Each
   new value is drawn from values that real cells already have for that gene.
3. "Neighbours" means a 15-nearest-neighbour average in a 30-component PCA, so a gene turns on in cells
   that already look like expressing cells.

Apply it per cell type when you have labels. Our pipeline shifts each fine cell type separately.

### Pitfall: targets a population cannot reach

If the target mean is higher than the population can supply after every cell is switched on, the
original code put the whole remainder on the cells that expressed the gene to begin with. With five such
cells, those five get values no real cell has. In our own Task 1 build this produced a single cell with
`Ckm` at 9.21 on the log scale, and 58 genes were affected. `cap=True` limits each value to the largest
one already seen for that gene; the mean then stops short of the target instead of inventing cells.
`tests/test_realize.py::test_cap_stops_values_no_real_cell_has` reproduces the failure in a few lines.

`cap` defaults to `False` only so the c7 file below is reproduced bit for bit. Use `cap=True`.

## Check a prediction for impossible values

The pitfall above is easy to miss: the file is valid, the mean is right, and one cell holds a value no real
cell has. `scripts/check_values.py` looks for this before you upload. It needs only your prediction and a file
of real cells with the same normalisation (the stage you predict from). No target data is used.

```bash
uv run python scripts/check_values.py --pred my_prediction.h5ad --ref released_stage.h5ad
```

The verdict rests on two limits taken from the reference cells themselves:

- **ceiling**: a value above the largest value of any gene in the reference, plus 0.5 on the log scale;
- **top share**: one gene takes more than twice the largest share of a cell's total seen in any reference cell.

The exit code is 1 when either is broken, so the script can gate a pipeline. It also lists genes that sit far
above their own reference maximum. That list is for reading, not a verdict, and the demo shows why:

```bash
uv run python demo/value_check_demo.py --samples veckit/data
```

```
reference: the 8.5 sample. limits: value 6.26, single-gene share 0.063
cells            alpha max value  top share  cells>ceiling  cells>share    gene list   verdict
real 9.5 cells              5.97      0.039              0            0           28   pass
add                  1      5.68      0.029              0            0            0   pass
switch, no cap       1      5.75      0.031              0            0            0   pass
switch, cap          1      5.75      0.031              0            0            0   pass
add                  4      5.90      0.036              0            0            4   pass
switch, no cap       4      6.99      0.109             11            7          117   FAIL
switch, cap          4      5.63      0.028              0            0            0   pass
```

(alpha 2 rows are in `results/value_check_demo.txt`; all pass.)

- Real 9.5 cells pass, although 28 of their values are far above the 8.5 maximum of that gene. These are
  mostly haemoglobin genes (`Hbb-y`, `Hba-x`) that really do switch on between the two stages. A check that
  compared gene by gene would wrongly reject real biology, which is why that list is not part of the verdict.
- At the shift the data supports (alpha 1 and 2) every method passes. The check is not a reason to distrust a
  moderate shift.
- When the target overshoots (alpha 4), the uncapped switch fails: 11 cells go above the ceiling and the
  largest single-gene share triples. `cap=True` stays inside the limits at every alpha.

Limits of the check: it finds extreme single values, not wrong biology in general. A prediction can pass and
still be a poor forecast. The limits come from 150 reference cells here; with more reference cells they
become tighter.

## Where it came from: our Task 1 pipeline

Task 1 gives single-cell RNA at E8.5, E9.5 and E10.5 and asks for the cell population at a hidden E12.5.
Our pipeline has no trained network. It picks real E10.5 cells and moves each cell type towards "a bit
more mature".

```
E10.5 real cells (24,979 x 32,285)
   |
1  maturity score per cell      external maturity axis 80% + E9.5->E10.5 progress 20%, standardised per lineage
2  pick 4,200 cells             lineage proportions -> per-cell probability -> sampling without replacement
3  shift towards maturity       per fine cell type: mean -> mean + 0.75 x direction, written with retarget_mean
4  renormalise                  every cell sums to 10,000 (log1p CP10K)
```

The whole flow is one function, `build_c7()` in [`src/vec_t1/pipeline.py`](src/vec_t1/pipeline.py).

| file | step | what it does |
|---|---|---|
| [`pipeline.py`](src/vec_t1/pipeline.py) | all | calls the steps in order |
| [`step1_maturity.py`](src/vec_t1/step1_maturity.py), [`external_directions.py`](src/vec_t1/external_directions.py) | 1 | maturity axis from public later-stage heart data, per-cell score |
| [`step2_composition.py`](src/vec_t1/step2_composition.py), [`step2_sampling.py`](src/vec_t1/step2_sampling.py) | 2 | target lineage proportions, sampling |
| [`step3_shift.py`](src/vec_t1/step3_shift.py), [`realize.py`](src/vec_t1/realize.py) | 3 | shift direction and the on/off realisation |
| [`step4_normalize.py`](src/vec_t1/step4_normalize.py) | 4 | renormalisation |

Step 3 uses two clues for the direction, because each is unreliable alone: the within-type slope (how
expression changes as the maturity score rises among cells of one type) and an external maturity axis
from later public stages. [`demo/maturity_shift_demo.py`](demo/maturity_shift_demo.py) shows the idea
on made-up data in five seconds. **That demo is an illustration, not evidence**: we
built its world, so it agrees with our assumptions.

### What it scored

| | hidden-test Task 1 score | note |
|---|---|---|
| our first entry | 75.23 | real E10.5 cells, no shift |
| our second entry | 80.96 | maturity shift written with `retarget_mean` (`cap` fix), plus other changes |

80.96 placed 66th of 362 Human teams on the Task 1 board when submissions closed (public leaderboard,
26 November 2026; official results are announced on 12 December). Three honest caveats:

- The second entry differs from the first in more than the shift, so the 5.7 points are not all due to it.
  On our internal practice boards the shift step alone was worth 3.4 to 3.8 points, mostly in MMD and DCS.
- The second entry is a later version of this pipeline (different maturity score and shift directions).
  The code here builds an earlier candidate, c7, which we did not submit.
- Our overall result was mid-table. This repository is offered for the one step that we can show works,
  not as a winning recipe.

### Rebuild c7 (needs the registered challenge data)

```bash
VEC_DATA_DIR=/path/to/data OMP_NUM_THREADS=1 uv run python scripts/build_c7.py
```

About one minute. The script prints the SHA-256 and compares it with the file we built during the challenge (`865885f594b4…`).
Library versions are pinned in `pyproject.toml`; other versions can change the hash. Expected layout
under `VEC_DATA_DIR`:

```
panels/T1__test.genes.txt, panels/index.json
T1/E8.5_RNA.h5ad, T1/E9.5_RNA.h5ad
val/T1/E10.5_RNA.h5ad
external/qiu_exp/qiu_exp_allowed.parquet        Qiu 2024 mean table, rows E9.75-E13.5 removed
external/qiu_cm/qiu2024_cm_allowed.h5ad         Qiu 2024 cardiomyocytes, cells E9.75-E13.5 removed
external/feng2022/feng2022_allowed.h5ad         Feng 2022 heart, cells E10.5-E13.5 removed
external/feulner2026/feulner2026.h5ad           Feulner 2026, E14.5-P7
```

Challenge data and prediction files are not in this repository. The external files are public datasets
with the stages the rules forbid for Task 1 (after E9.5, up to and including E13.5) removed before use.

## Licence

MIT. `step1_maturity.py`, `external_directions.py` and `step2_*.py` were moved function by function from
our research code and keep their original comments.

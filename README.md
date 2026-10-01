# plantseg-xfer

Cross-crop generalisation of deep segmentation models for plant-disease
localisation and severity proxying.

This repository is the *artefact* of the thesis. The dataset lives **read-only**
in `plantseg/` and is never modified or committed.

## Layout

```
configs/             the base config + generated/ (one YAML per experiment)
src/plantseg_xfer/   the package (all logic, incl. experiments.py = the matrix)
scripts/             thin CLIs over the package
scripts/cloud/       GPU-pod bootstrap, matrix runner, dataset packing
tests/               fast correctness tests (the error-prevention net)
artifacts/           generated, small, COMMITTED: class_map.json, manifest.csv,
                     splits/, preregistration.json, experiments/plan.json
                     (this is the pre-registration)
runs/                training outputs (gitignored)
docs/                the printable reference (PDF + Typst source) and cloud.md
```

## Quick start

```bash
make venv          # python 3.11 + dev + torch deps
make test          # fast correctness tests
make manifest      # build artifacts/manifest.csv, class_map.json, dedup clusters
make splits        # build standard / LOCO-14 / leave-disease-out / oracle splits
make preregister   # freeze + hash the splits
make verify        # confirm the frozen inputs are unchanged
```

## Running the experiments

The matrix is **generated from code**, never hand-written:
`src/plantseg_xfer/experiments.py` defines every run, its tier and its cost.

```bash
make configs       # configs/generated/*.yaml + artifacts/experiments/plan.json
make plan          # print the compute budget (writes nothing)

# one run (smoke first, to a scratch directory so real runs/ stays clean)
uv run python scripts/05_train.py configs/smoke.yaml
uv run python scripts/05_train.py configs/generated/E4_dlv3r50_loco-Apple_A2_T1_s0.yaml \
    --max-iters 4 --out-dir /tmp/scratch

make report        # status board over runs/*/status.json
make measure       # benchmark the REAL cost on this machine (do this on the pod
                   # before renting for a whole tier: hours, cost, FLOPs, loading)
make eval          # score every finished run on its held-out test set
                   # -> runs/eval_summary_test.json (mean ± SD per experiment)
```

| tier | runs | T4-hours | ≈ USD |
|---|---|---|---|
| core | 50 | 269 | 94 |
| recommended | 68 | 338 | 118 |
| full | 177 | 853 | 297 |

Training happens on a rented GPU pod; inference, evaluation and export stay on
the Mac. See **[docs/cloud.md](docs/cloud.md)** for the step-by-step RunPod
workflow, cost table and troubleshooting.

```bash
make pack-data                 # tar the dataset for upload
make cloud-bootstrap           # on the pod: venv + CUDA/dataset/hash checks + tests
make cloud-run TIER=core       # skip finished runs, resume interrupted ones
```

Runs are interruption-safe: `status.json` marks finished runs, `ckpt_last.pt` is
written every 2,000 iterations, and `--resume` continues from it. Re-running
`cloud-run` after a pod restart is the entire recovery procedure.

## Data

Point `PLANTSEG_ROOT` at the dataset root if it is not `./plantseg`:

```bash
export PLANTSEG_ROOT=/path/to/plantseg
```

Expected layout: `images/{train,val,test}/<name>.jpg` and
`annotations/{train,val,test}/<label>.png` plus `Metadata.csv`.

## Conventions (enforced by tests)

- Mask labels: `0` = background, disease `i` = `Index + 1` (1..115).
- Selected classes are remapped to `1..K`; everything else becomes the
  ignore sentinel `255` (never a real class id).
- GT severity = fraction of nonzero mask pixels; asserted against `Mask.csv`.
- Grouped runs (LOCO / leave-disease-out / oracle) select checkpoints on the
  training-domain validation set only.
- The LR schedule ends at `optim.max_iters`; there is no separate `sched.end`.
- `make configs` must be re-run after editing the matrix (a test enforces this).

## The reference document

`docs/PlantSeg_Reference.pdf` (built from `docs/reference.typ` with
`./build.sh`) is the single point of reference: methodology, the frozen
criteria, the experiment matrix and budget, a glossary and a full parameter
reference explaining every config key.

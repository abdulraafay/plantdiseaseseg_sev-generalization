# Cloud execution (RunPod and similar GPU rentals)

The thesis splits work by hardware:

| where | what | why |
|---|---|---|
| **GPU pod** (RunPod, Lambda, Vast, a lab box) | training the matrix | CUDA, AMP, tens of GPU-hours |
| **MacBook** | local inference, evaluation, ONNX/CoreML export | MPS is fine for forward passes; no CUDA needed |

Nothing about the *science* is cloud-specific. The same code, the same configs
and the same frozen artefacts run in both places; only the torch wheel differs.
A run started on a pod can be resumed on another pod, and the finished
checkpoint can be evaluated on the Mac.

---

## 1. What has to be on the pod

| item | size | notes |
|---|---|---|
| dataset (`plantseg/`) | ~1.1 GB | images 994 MB + annotations 50 MB + `Metadata.csv` |
| repo (with `artifacts/`) | ~30 MB | `artifacts/` carries the frozen manifest, class map and 89 splits |
| a run directory | ~0.4 GB | **measured**: best 102 MB (weights only) + last 306 MB (with optimiser state), DeepLabV3+ |

A **network volume** is worth it: the dataset uploads once, survives pod
restarts, and holds the weight cache and the finished runs. From the measured
checkpoint sizes: Core ≈ 27 GB, Recommended ≈ 32 GB, Full ≈ 76 GB of
checkpoints (the ConvNeXt-B arm is the bulky one: 358 MB best + 1.07 GB last per
run) — a **100 GB** volume is comfortable for everything (about USD 7/month on
RunPod).

---

## 2. Cost of the matrix

`make plan` prints this; the numbers below are from the generated plan.

| tier | runs | ready | T4-hours | ≈ H100-hours | ≈ USD |
|---|---|---|---|---|---|
| core | 50 | 48 | 269 | 34 | 94 |
| recommended | 68 | 60 | 338 | 42 | 118 |
| full | 177 | 168 | 853 | 107 | 297 |

A "T4-hour" is a hardware-independent compute unit (one run at
`max_iters=20000`, 512², batch 8, AMP). USD is estimated at
`8 T4-hours = 1 H100-hour` and USD 2.79 per H100-hour — **override it**:
`uv run python scripts/06_make_configs.py --plan-only --usd-per-h100 1.99`.

> **These are planning priors, not measurements.** What is measured: the exact
> FLOPs per architecture (counted by torch — SegFormer is actually the
> *cheapest* in raw compute, so its larger constant is the least trustworthy
> number in the model), the checkpoint sizes above, and the data-loading rate
> (3.7 ms/image with 8 workers — not the bottleneck). What is not: anything
> about CUDA speed. Measure it on the pod before renting (next section).

Rough wall-clock on common pod GPUs (approximate; measure on your own pod):

| GPU | ≈ speed vs T4 | Core tier wall-clock | RunPod on-demand (Sept 2026) |
|---|---|---|---|
| T4 (16 GB) | 1x | ~270 h | rarely offered; A5000 $0.27/hr is the closest |
| RTX 4090 (24 GB) | 4–6x | ~45–67 h | $0.34–0.74/hr — usually the best value |
| A40 / L40S (48 GB) | 4–6x | ~45–67 h | A40 $0.49/hr, L40S $0.79–1.09/hr |
| H100 PCIe (80 GB) | 8x | ~34 h | $1.99–2.89/hr |
| H100 SXM (80 GB) | 8x+ | ~34 h | $3.49/hr |

> **Keep `batch_size: 8` and 512².** The whole matrix is compute-matched on
> those settings; changing them for one run breaks the comparison. If memory is
> short, rent a bigger card rather than shrinking the batch. Batch 8 at 512²
> with AMP fits comfortably in 24 GB and is tight in 16 GB.

---

## 3. Step by step (RunPod)

### On the Mac

```bash
make pack-data                 # -> plantseg_dataset.tar (~1.1 GB)
runpodctl send plantseg_dataset.tar      # prints a one-time code
```

Alternatively push the repo to GitHub (recommended) and use `rclone` for the
dataset. **Do not** commit the dataset — it is CC BY-NC and gitignored.

### Create the pod

1. **Storage → Network Volume**: create one in the region where you will rent
   the GPU (e.g. 50 GB), and mount it at `/workspace`.
2. **Pods → Deploy**: pick a GPU (RTX 4090 / L40S / A40 / H100), a PyTorch
   template (any with Python 3.11 + CUDA 12), container disk ~30 GB, and attach
   the network volume. No ports are needed; use the web terminal or SSH.

### On the pod

```bash
cd /workspace

# --- get the dataset there (runpodctl, or scp over a direct TCP port) ---
sha256sum plantseg_dataset.tar          # must match the hash pack_dataset.sh printed
tar -xf plantseg_dataset.tar            # -> /workspace/plantseg
find plantseg -name '._*' -delete       # macOS sidecars, if the tar predates the fix

# --- get the repo there (git clone, or a tarball) ---
cd plantseg-xfer

export PLANTSEG_ROOT=/workspace/plantseg
export VENV_DIR=/root/plantseg-venv     # the venv must NOT live on the volume
bash scripts/cloud/bootstrap.sh
```

`bootstrap.sh` is idempotent and does eight things: checks the GPU, installs
`uv`, builds `.venv`, **verifies CUDA is visible to torch**, records the resolved
environment, checks the dataset is present and complete, writes `.cloud_env`
(dataset path + a persistent weight cache on the volume), verifies the frozen
pre-registration hashes, and runs the test suite.

### The environment lock

Bootstrap writes `artifacts/environment.lock`: Python, torch, CUDA, GPU, driver
and every pinned dependency. It has two jobs.

**Evidence.** It is what the thesis appendix reports — the exact stack behind the
numbers. Each run also records the essentials in `runs/<id>/env.json`.

**Stability.** On a later bootstrap, if the lock exists *and* was generated on the
same OS, dependencies are installed from it as a pip constraints file. That stops
a pod restarted halfway through the matrix from silently resolving a newer torch
and making runs 1–20 incomparable with runs 21–48. A lock generated on the Linux
pod is deliberately *not* applied on macOS (it pins CUDA wheels), and vice versa.

To re-resolve deliberately — after changing `pyproject.toml`, or to pick up
newer versions — use:

```bash
REFRESH_LOCK=1 bash scripts/cloud/bootstrap.sh
```

`make freeze` regenerates the lock for the machine you are on.

### Measure the real cost (~3 minutes) — before renting for a whole tier

```bash
uv run python scripts/08_measure.py --usd-per-hour 0.34    # use your GPU's rate
```

This times the trainer's **own** step function (same autocast, same AMP scaler,
same gradient clipping), so it measures what training actually costs on *this*
GPU, then projects each tier's hours and cost. It also counts FLOPs exactly and
measures the data-loading rate. Compare its tier projection with the T4-hour
table above; trust this one.

Every finished run also records its actual `seconds`, so `make report` shows
estimate versus reality as the tier progresses.

### Run the tier

```bash
tmux new -s train            # so a disconnect does not kill the job
bash scripts/cloud/run_matrix.sh core
# detach with Ctrl-b d, reattach with: tmux attach -t train
```

Watch progress from another shell:

```bash
uv run python scripts/07_report_runs.py
uv run python scripts/07_report_runs.py --tier core --json > progress.json
```

Dry-run first if you want to see the list without spending anything:

```bash
bash scripts/cloud/run_matrix.sh core --dry-run
```

#### Run it in phases (recommended)

`--exp` restricts a run to specific experiment ids, and accepts a comma-separated
list. Matching is **exact**, so `--exp E1` will not sweep in E12/E13. Because the
runner also skips any run whose `status.json` says `done`, the phases compose
without redoing work — phase 2 picks up exactly where phase 1 stopped.

```bash
# phase 1: the three in-domain baselines (~14 T4-h; the RQ1 answer)
bash scripts/cloud/run_matrix.sh core --exp E1,E2,E3

# ... review eval_summary_test.json (see the evaluation section below) ...

# phase 2: everything else in the tier; phase 1 is skipped automatically
bash scripts/cloud/run_matrix.sh core
```

There is no separate "resume the tier" command: re-running `run_matrix.sh core`
*is* the resume, and it is safe to run at any time, from any phase, after any
crash.

---

## 4. Interruption, spot instances and resume

This is the part that matters for rented GPUs, where pods stop, get preempted or
simply disconnect. Three mechanisms make it boring:

1. **`status.json`** is rewritten after every evaluation, so the runner knows
   what is done. `state: "done"` means the run finished and is skipped.
2. **`ckpt_last.pt`** is written every `optim.checkpoint_every` iterations
   (2,000 by default).
3. **`--resume`** (which `run_matrix.sh` always passes) loads `ckpt_last.pt`,
   restores the model, optimiser and AMP scaler, and continues from the saved
   iteration. Because the learning-rate schedule is a pure function of the
   iteration number, the LR is correct immediately after a resume — there is no
   "schedule drifted" failure mode.

So the recovery procedure is literally: **start a new pod and run the same
command.** Finished runs are skipped; interrupted ones continue.

`history.jsonl` is appended to rather than rewritten, so the full training curve
survives any number of restarts.

---

### Evaluate on the held-out test set

Training selects its checkpoint on the **training-domain validation** set, so the
held-out crop is never touched until evaluation. `run_matrix.sh` scores each run
on its test set immediately after it finishes (pass `--no-eval` to skip), and you
can re-run it at any time:

```bash
uv run python scripts/09_evaluate.py --all --which test     # -> runs/eval_summary_test.json
uv run python scripts/09_evaluate.py --all --which val      # sanity: reproduces training's number
```

That writes `eval_test.json` per run (metrics + per-image severity pairs, with
bootstrap confidence intervals) and pools them into a per-experiment table:
**mean ± SD across folds, plus the worst fold**. These JSONs are small — they are
the thing to pull back to the Mac.

## 5. Getting results back to the Mac

Results are small; checkpoints are not. Pull the JSON first, then only the
checkpoints you actually need for Mac-side inference/export.

```bash
# on the pod: everything needed to build every table
rclone copy /workspace/plantseg-xfer/runs remote:plantseg-xfer/runs \
  --include "*/metrics.json" --include "*/status.json" --include "*/history.jsonl" \
  --include "*/env.json" --include "*/config.resolved.yaml" \
  --include "*/eval_*.json" --include "eval_summary_*.json"

# only the best checkpoints of the runs you will export to CoreML
rclone copy /workspace/plantseg-xfer/runs remote:plantseg-xfer/ckpt \
  --include "E2_*/ckpt_best.pt" --include "E4_dlv3r50_loco-Tomato*/ckpt_best.pt"

# the environment record the thesis appendix reports (small, always pull it)
rclone copy /workspace/plantseg-xfer/artifacts remote:plantseg-xfer/artifacts \
  --include "environment.lock"
```

On the Mac, drop them into `runs/<same run id>/` and everything downstream
(`07_report_runs.py`, the aggregation step, export) works unchanged, because the
run directory is the interface.

### Where things live on the pod

The network volume is **fuseblk**, so it persists across pod restarts but rejects
`chmod`/`chown`. That single fact dictates the layout:

| Path | Filesystem | Holds | Why there |
|---|---|---|---|
| `/workspace/plantseg` | volume | the dataset | must survive a restart |
| `/workspace/plantseg-xfer` | volume | repo + `runs/` | results must survive a restart |
| `/root/plantseg-venv` | container | the venv | **needs `chmod`, which the volume refuses** |
| `/root/.cache/huggingface` | container | HF weight cache | **same: `huggingface_hub` chmods files when finalising a download** |

**The rule:** anything that calls `chmod` must live on the container disk. The
network volume is fuseblk and returns `EPERM` for `chmod`/`chown`/`utime`. Three
separate things broke on this: the venv (`uv` preserves file metadata), the HF
weight cache (a download wedges *silently* and forever), and pytest's cache
(harmless warning only). The dataset, repo and results are unaffected because
they only ever need plain reads and writes.

The cost of putting caches on the container disk is a re-download when the pod is
recreated — a couple of minutes, against hours for a wedged run.

`bootstrap.sh` accepts `VENV_DIR` for exactly this reason and symlinks it back to
`<repo>/.venv` so `uv run` finds it without any other change. On the container
disk the venv is lost when the pod is recreated — bootstrap rebuilds it, and the
uv cache at `/root/.cache/uv` makes that fast rather than an 11-minute download.

### Then stop the pod

A **stopped** pod still bills for its volume and container disk. Delete the pod
when a tier is finished; keep the network volume. That is the whole reason the
dataset and the weight cache live on the volume rather than in the container.

---

## 6. Troubleshooting

| symptom | cause and fix |
|---|---|
| `no CUDA device visible` | Wrong pod image or a driver mismatch. Re-deploy with a CUDA 12 template. |
| CUDA out of memory | Rent a larger-memory GPU. Do **not** change `batch_size`/`image_size` for recorded runs — it breaks compute-matching. |
| `FAIL: dataset not found` | `PLANTSEG_ROOT` unset or the upload was truncated. `bash scripts/cloud/bootstrap.sh` re-checks and counts images. |
| `FAIL: N changed ... frozen` | The frozen inputs differ from the pre-registration. Investigate before training — this is the check working. |
| Runs are slow, GPU idle | Raise `data.num_workers` (8 is set in generated configs) or lower it if the pod has few vCPUs. |
| Weights re-download on every pod | `HF_HOME`/`TORCH_HOME` are not on the volume. Source `.cloud_env` (bootstrap writes it) or set `CACHE_HOME=/workspace/.cache`. |
| Pod killed mid-run | Restart and re-run `run_matrix.sh`; `--resume` continues. |
| Volume full | Checkpoints accumulate. Pull and delete old runs, or prune `ckpt_last.pt` for finished runs. |
| `Operation not permitted` during `uv pip install` | The venv is on the network volume. Runpod volumes are **fuseblk**, which rejects `chmod`/`chown`, and uv preserves file metadata as it copies. Put the venv on the container disk: `VENV_DIR=/root/plantseg-venv bash scripts/cloud/bootstrap.sh` (bootstrap symlinks it back as `.venv`). |
| A run hangs with no output for many minutes; process asleep at ~5% CPU | The pretrained-weight download is wedged. `huggingface_hub` chmods files when finalising, fuseblk refuses, and it retries forever without failing. Point `HF_HOME` at the container disk (`/root/.cache/huggingface`) and delete the half-written cache on the volume. |
| `scp` / `rsync` / `sftp` fail; `subsystem request failed` | The `ssh.runpod.io` proxy carries an interactive shell only. Expose a TCP port on the pod and connect to it directly: `scp -P <port> -i <key> <file> root@<host>:/workspace/`. |
| SSH connects but your command is ignored | Same proxy: it needs a PTY and drops the command argument. Use a direct TCP port, or pipe commands into the shell on stdin. |
| Thousands of `._*` files; `tar: Cannot change mode/ownership` | macOS tar emitted AppleDouble sidecars and tar cannot apply metadata to a FUSE volume. `pack_dataset.sh` now sets `COPYFILE_DISABLE=1`. Clean up with `find <root> -name '._*' -delete`; the `tar:` warnings themselves are harmless. |

---

## 7. Pre-flight checklist

- [ ] `make plan` budget reviewed and a tier chosen
- [ ] `make test` green locally
- [ ] dataset uploaded, **sha256 verified**, and counted (7,774 images / 7,774 annotations)
- [ ] `VENV_DIR` points off the volume (e.g. `/root/plantseg-venv`)
- [ ] `scripts/04_preregister.py --verify` passes **on the pod**
- [ ] `scripts/08_measure.py` run **on the pod** — hours and cost for your tier re-projected from measurements
- [ ] `run_matrix.sh <tier> --dry-run` lists exactly the runs you expect
- [ ] job started under `tmux`
- [ ] volume mounted at `/workspace` so runs survive a restart
- [ ] plan to pull `metrics.json`/`status.json` before deleting the pod

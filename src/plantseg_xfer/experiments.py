"""The experiment matrix: one declarative description of every training run.

This module is the *single source of truth* for the study. It contains no
training code; it only says which runs exist, which tier they belong to, and
what each one is expected to cost. Three consumers read it:

* ``scripts/06_make_configs.py`` materialises one YAML per run under
  ``configs/generated/`` and writes the machine-readable plan;
* ``scripts/cloud/run_matrix.sh`` executes a tier, skipping finished runs;
* ``tests/test_experiments.py`` checks the matrix is internally consistent.

Design rules encoded here:

- **One factor at a time.** Every run inherits ``configs/_base.yaml`` (loss,
  optimiser, lr, batch, ``max_iters``) and overrides only the factor under
  test -- architecture, split, augmentation rung or transfer rung.
- **Compute-matched.** ``max_iters`` is identical across conditions, so a
  comparison is never confounded by a longer schedule.
- **Nothing silently missing.** Conditions that are not implemented yet (A5
  generative augmentation, T2 in-domain pretraining, SAM+LoRA, the shuffled
  control split) are present as ``status="pending"`` with a reason, so the gap
  is visible rather than forgotten.
- **The cost model is explicit** so the budget can be checked before renting a
  GPU, and so a cut can be made deliberately.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Union

from .data.splits import slug

# ---------------------------------------------------------------------------
# architectures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Arch:
    key: str
    arch: str
    encoder: str
    tag: str            # short, filesystem-safe name used in run ids
    t4_hours: float     # one full run at max_iters=20000, 512^2, batch 8, AMP


ARCHS: dict[str, Arch] = {
    "unet": Arch("unet", "unet", "resnet34", "unetr34", 2.2),
    "dlv3": Arch("dlv3", "deeplabv3plus", "resnet50", "dlv3r50", 4.4),
    "segb2": Arch("segb2", "segformer", "mit_b2", "segb2", 7.2),
    # The PlantSeg paper's strongest architecture family (ConvNeXt-B: 89M params,
    # 40.69% mIoU, vs 25.08% for the DeepLabV3+ we benchmark). The head is kept
    # identical to the primary arm so the *backbone* is the only variable.
    # Cost anchored on measured FLOPs: 208.9 vs DeepLabV3+'s 73.6 = 2.84x -> 12.5.
    # (The UPerNet head would be 267.9 = 16.0 T4-h, and cannot run on Apple MPS
    # at all: "adaptive pool MPS: input sizes must be divisible by output sizes".)
    "cnxt": Arch("cnxt", "deeplabv3plus", "tu-convnext_base", "cnxtb", 12.5),
    # not implemented in models/factory.py yet -- listed so the gap is explicit
    "samb": Arch("samb", "sam", "vit_b", "samb", 8.3),
    # EMSAM (Li et al. 2025, "Enhanced Multi-Scale SAM"): SAM ViT-B + MAA
    # adapters + LFEM/FFM fusion, with the paper's prompt-based binary decoder
    # replaced by a dense multi-class head so it fits this study's contract
    # (see models/emsam.py). Cost anchored on torch-counted FLOPs: 224.8 vs
    # SAM-B's 207.4 = +8% -> 9.0 T4-h.
    "emsam": Arch("emsam", "emsam", "vit_b", "emsam", 9.0),
    # E13c capacity variant: wider adapters (reduction 4, four per block) and a
    # multi-scale U-Net decoder. Cost anchored on measured FLOPs: 282.4 vs
    # emsam's 224.8 = 1.26x -> 11.3 T4-h. Trainable params 33.2M vs 8.1M.
    "emsam2": Arch("emsam2", "emsam2", "vit_b", "emsam2", 11.3),
}

BASE_ITERS = 20_000

# ---------------------------------------------------------------------------
# folds
# ---------------------------------------------------------------------------

# the 14 crops with >= 2 qualifying diseases (the frozen LOCO scope)
LOCO_FOLDS: list[str] = [
    "Apple", "Banana", "Citrus", "Coffee", "Corn", "Cucumber", "Garlic",
    "Grape", "Peach", "Potato", "Soybean", "Tomato", "Wheat", "Zucchini",
]

# 6 folds spanning small-to-large held-out test sets; used by the ladders
# (augmentation, seeds, transformer) to keep those blocks affordable
LOCO_SUBSET: list[str] = ["Apple", "Corn", "Grape", "Potato", "Soybean", "Tomato"]

# E6 extension (added 2026-10-02, after the interim Grape result). LOCO_SUBSET
# happens to contain only one of the four folds whose severity R² was NEGATIVE
# on the primary backbone, so it cannot tell whether ConvNeXt *rescues* failures
# or merely lifts folds that already worked. These three folds are the remaining
# negative-R² folds. Same experiment, same recipe; only the held-out crop differs.
E6_EXTRA: list[str] = ["Wheat", "Zucchini", "Garlic"]

# 3 folds for the in-domain oracle control
ORACLE_SUBSET: list[str] = ["Apple", "Tomato", "Wheat"]

# leave-disease-out: isolates the *disease* effect inside a crop (crop stays in
# training), which is the clean test the confounded leave-crop-out cannot make.
# Names are the canonical ``crop::disease`` strings recorded in the split files.
LDO_CORE: list[str] = [
    "Apple::apple black rot",
    "Corn::corn rust",
    "Grape::grape black rot",
    "Potato::potato late blight",
    "Soybean::soybean rust",
    "Tomato::tomato late blight",
]
LDO_EXTRA: list[str] = [
    "Apple::apple scab",
    "Corn::corn gray leaf spot",
    "Grape::grape leaf spot",
    "Potato::potato early blight",
    "Soybean::soybean frog eye leaf spot",
    "Tomato::tomato early blight",
]

# LDO stratified pilot (pre-registered 2026-10-07). LDO_CORE/LDO_EXTRA above were
# the original crop-matched selection (the 6 LOCO-subset crops x 2 diseases);
# they are kept for the record but superseded by this rule.
#
# Rule: rank the 58 disease classes by training-set size (n_train), then take the
# 7 lowest, the 7 closest to the median, and the 7 highest. Three bands make the
# severity cost of an unseen disease readable as a *trend* against how much data
# the disease had, instead of one number from an arbitrary subset. n_train is a
# property of the dataset fixed before any model was trained, so it cannot leak
# test information into the selection (unlike selecting on in-domain R2, which
# shares images with the LDO test set).
LDO_STRATIFIED: list[str] = [
    # rarest 7  (n_train 34-39)
    "Ginger::ginger sheath blight",
    "Lettuce::lettuce downy mildew",
    "Rice::rice blast",
    "Zucchini::zucchini bacterial wilt",
    "Peach::peach scab",
    "Maple::maple tar spot",
    "Zucchini::zucchini yellow mosaic virus",
    # median 7  (n_train 55-63; median is 59)
    "Cabbage::cabbage black rot",
    "Grape::grape black rot",
    "Garlic::garlic leaf blight",
    "Soybean::soybean mosaic",
    "Tomato::tomato septoria leaf spot",
    "Wheat::wheat stem rust",
    "Peach::peach brown rot",
    # highest 7 (n_train 104-224)
    "Cucumber::cucumber powdery mildew",
    "Apple::apple scab",
    "Wheat::wheat powdery mildew",
    "Grape::grape downy mildew",
    "Wheat::wheat head scab",
    "Wheat::wheat stripe rust",
    "Citrus::citrus canker",
]

# the key A0-vs-A2 comparison is repeated over 3 seeds on these folds
SEED_FOLDS: list[str] = ["Apple", "Tomato"]
SEEDS: list[int] = [0, 1, 2]


def ldo_folds(split_dir=None) -> list[str]:
    """All leave-disease-out folds, read from the *frozen* split files.

    Reading the artifact rather than hard-coding 58 names means the plan can
    never drift from the pre-registered splits.
    """
    from pathlib import Path
    d = Path(split_dir) if split_dir else (
        Path(__file__).resolve().parents[2] / "artifacts" / "splits" / "leave_disease_out")
    files = sorted(d.glob("fold_*.json"))
    if not files:
        raise FileNotFoundError(
            f"no leave-disease-out splits under {d}; run `make splits` first")
    import json
    return [json.loads(p.read_text(encoding="utf-8"))["fold"] for p in files]

# ---------------------------------------------------------------------------
# cost model
# ---------------------------------------------------------------------------

# A T4-hour is a *hardware-independent* compute unit so the budget does not
# move when GPU prices change. 8 T4-hours ~ 1 H100-hour for this workload
# (small batches, so well below the 15x theoretical FLOPS ratio).
T4_PER_H100 = 8.0
USD_PER_H100_HOUR = 2.79        # RunPod on-demand H100, Sept 2026; override with --usd-per-h100

RUN_TIERS = ("core", "recommended", "full")
TIER_ORDER = {"core": 0, "recommended": 1, "full": 2}


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    exp: str                    # E1..E17, E2a/E2b, E9a, E13a/E13b
    tier: str                   # the tier at which this run *enters*
    arch_key: str
    split_name: str             # standard | loco | leave_disease_out | oracle | shuffled
    fold: Optional[str]
    aug: str                    # A0..A5
    transfer: str               # T0 | T1 | T2
    seed: int
    max_iters: int
    adapter_lr_mult: float = 1.0   # extra LR multiplier for the adapter (MAA) group
    status: str = "ready"       # ready | pending
    reason: str = ""
    note: str = ""

    @property
    def arch(self) -> Arch:
        return ARCHS[self.arch_key]

    @property
    def t4_hours(self) -> float:
        return self.arch.t4_hours * self.max_iters / BASE_ITERS

    @property
    def encoder_weights(self) -> Optional[str]:
        return None if self.transfer == "T0" else "imagenet"

    def as_dict(self) -> dict:
        return {
            "run_id": self.run_id, "exp": self.exp, "tier": self.tier,
            "arch": self.arch.arch, "encoder": self.arch.encoder,
            "split_name": self.split_name, "fold": self.fold,
            "aug": self.aug, "transfer": self.transfer, "seed": self.seed,
            "max_iters": self.max_iters, "status": self.status,
            "t4_hours": round(self.t4_hours, 2),
            "config": f"configs/generated/{self.run_id}.yaml",
            "reason": self.reason, "note": self.note,
        }


def make_id(exp: str, arch_key: str, split_name: str, fold: Optional[str],
            aug: str, transfer: str, seed: int) -> str:
    """Filesystem-safe, sortable run id, e.g. ``E5_dlv3r50_loco-Apple_A2_T1_s0``."""
    tag = ARCHS[arch_key].tag
    if split_name == "standard":
        split_tag = "std"
    elif split_name in ("loco", "oracle"):
        split_tag = f"{split_name}-{slug(fold)}"
    elif split_name == "leave_disease_out":
        split_tag = f"ldo-{slug(fold)}"
    else:
        split_tag = split_name
    return f"{exp}_{tag}_{split_tag}_{aug}_{transfer}_s{seed}"


# ---------------------------------------------------------------------------
# the matrix
# ---------------------------------------------------------------------------

def plan() -> list[RunSpec]:
    """Every run in the study, in execution order, tagged with its tier."""
    runs: list[RunSpec] = []

    def add(exp: str, tier: str, arch_key: str, split_name: str, fold: Optional[str],
            aug: str, transfer: str, seed: int = 0, max_iters: int = BASE_ITERS,
            status: str = "ready", reason: str = "", note: str = "",
            adapter_lr_mult: float = 1.0) -> None:
        runs.append(RunSpec(
            run_id=make_id(exp, arch_key, split_name, fold, aug, transfer, seed),
            exp=exp, tier=tier, arch_key=arch_key, split_name=split_name, fold=fold,
            aug=aug, transfer=transfer, seed=seed, max_iters=max_iters,
            adapter_lr_mult=adapter_lr_mult,
            status=status, reason=reason, note=note))

    # ---- E1-E3: closed-set benchmark on the official split (RQ1, RQ2) -----
    add("E1", "core", "unet", "standard", None, "A2", "T1", note="cheap CNN baseline")
    add("E2", "core", "dlv3", "standard", None, "A2", "T1", note="reference CNN")
    add("E3", "core", "segb2", "standard", None, "A2", "T1", note="transformer arm")

    # ---- E5: leave-one-crop-out, the primary domain-shift protocol (RQ3) --
    # runs before E4/E6 on purpose: this is the headline result, and a tier
    # should deliver it early rather than after the expensive ConvNeXt arm
    for crop in LOCO_FOLDS:
        add("E5", "core", "dlv3", "loco", crop, "A2", "T1",
            note="held-out crop; checkpoint chosen on training-domain val only")

    # ---- E4/E6: the paper's best architecture family -----------------------
    # Added after the proposal/paper alignment review. The PlantSeg paper's own
    # best model is ConvNeXt-B at 40.69% mIoU; benchmarking generalisation only on
    # its 25.08% DeepLabV3+ would invite the question of whether the conclusion is
    # architecture-specific. Head held identical to the primary arm.
    add("E4", "core", "cnxt", "standard", None, "A2", "T1",
        note="paper's best family, controlled head: the backbone is the only variable")
    for crop in LOCO_SUBSET:
        add("E6", "core", "cnxt", "loco", crop, "A2", "T1",
            note="does the paper's best architecture also generalise best?")
    # extension: the folds that failed on the primary backbone (see E6_EXTRA)
    for crop in E6_EXTRA:
        add("E6", "core", "cnxt", "loco", crop, "A2", "T1",
            note="extension: does ConvNeXt rescue a negative-R2 fold?")

    # ---- E7: controls --------------------------------------------------
    # The oracle control is *evaluation-only*. The `oracle` split trains on every
    # crop, so its train/val are identical to the `standard` split's -- an oracle
    # training run would merely reproduce the in-domain baseline. The control is
    # produced instead by re-scoring the in-domain checkpoint on each crop's
    # oracle test set (scripts/12_oracle.py, all 14 crops). These entries are
    # marked pending so run_matrix.sh never trains them; they stay in the plan so
    # the control is visible rather than silently dropped.
    for crop in ORACLE_SUBSET:
        add("E7", "core", "dlv3", "oracle", crop, "A2", "T1",
            status="pending",
            reason="evaluation-only: re-score the in-domain checkpoint "
                   "(scripts/12_oracle.py); oracle train/val == standard",
            note="in-domain upper bound, no training needed")
    add("E7", "core", "dlv3", "shuffled", None, "A2", "T1",
        status="pending",
        reason="requires a shuffled random split (needs a pre-registration amendment)",
        note="control: a random split inflates scores; quantifies the gap to LOCO")

    # ---- E9/E14: augmentation ladder on the LOCO subset (RQ3) --------------
    for crop in LOCO_SUBSET:
        add("E9", "core", "dlv3", "loco", crop, "A0", "T1", note="no augmentation")
    for crop in LOCO_SUBSET:
        add("E14", "recommended", "dlv3", "loco", crop, "A5", "T1",
            status="pending", reason="A5 generative augmentation is not implemented")

    # ---- augmentation ablation, in-domain (E2 is the A2 baseline) ----------
    # E9 (A0) vs E5 (A2) was measured cross-crop only. These two runs ask the
    # complementary question on the standard split: does augmentation help when
    # there is no domain shift? Same primary arm, same 20k-iteration schedule.
    add("E2a", "recommended", "dlv3", "standard", None, "A0", "T1",
        note="in-domain, no augmentation (E2 is A2): does aug help in-domain?")
    add("E2b", "recommended", "dlv3", "standard", None, "A1", "T1",
        note="in-domain, geometric-only (E2 is A2)")

    # ---- E9a: the A1 rung on the same six folds ---------------------------
    # A1 = geometric only; A2 adds photometric (brightness/contrast/gamma/
    # colour jitter/blur/noise). Comparing A1 against A0 (E9) and A2 (E5) on
    # identical folds isolates whether it is the photometric half that hurts.
    for crop in LOCO_SUBSET:
        add("E9a", "recommended", "dlv3", "loco", crop, "A1", "T1",
            note="geometric-only augmentation; A0=E9, A2=E5 on the same folds")

    # ---- E17: seed replication of the key A0-vs-A2 comparison -------------
    # DEFERRED: kept in the plan so the gap is visible, but not runnable. Until
    # these run, every A0-vs-A2 claim is "six folds, one seed" -- suggestive,
    # not variance-backed.
    for crop in SEED_FOLDS:
        for aug in ("A0", "A2"):
            for seed in SEEDS[1:]:
                add("E17", "core", "dlv3", "loco", crop, aug, "T1", seed=seed,
                    status="pending", reason="seed replicates deferred for now",
                    note="replicate of the A0/A2 pair (seed 0 comes from E5/E9)")
    for crop in [c for c in LOCO_FOLDS if c not in SEED_FOLDS]:
        for aug in ("A0", "A2"):
            for seed in SEEDS[1:]:
                add("E17", "full", "dlv3", "loco", crop, aug, "T1", seed=seed,
                    status="pending", reason="seed replicates deferred for now",
                    note="replicate on the remaining folds: tightens the variance estimate")

    # ---- E10/E11: transfer ladder (RQ3) -----------------------------------
    add("E10", "core", "dlv3", "standard", None, "A2", "T0",
        note="random init: how much does ImageNet pretraining buy?")
    # E10 cross-crop (added 2026-10-06, supervisor review). The in-domain run
    # answers "does pretraining help at all?", but the review question is whether
    # pretraining contributes to the *generalisation* behaviour -- the cross-crop
    # severity collapse. Answering that needs a from-scratch model on the same
    # held-out crops as the pretrained arm, so both see identical shift. A2/T0 on
    # the six LOCO_SUBSET folds pairs one-to-one with E5's A2/T1 runs.
    for crop in LOCO_SUBSET:
        add("E10", "recommended", "dlv3", "loco", crop, "A2", "T0",
            note="from-scratch on the held-out crop: does the collapse need ImageNet?")
    add("E11", "full", "dlv3", "standard", None, "A2", "T2",
        status="pending", reason="needs a PlantVillage/PlantDoc pretraining stage")

    # ---- E12: uncertainty / referral (RQ4) --------------------------------
    # Evaluation-only: MC-dropout and ensemble scoring run on the E5 checkpoints,
    # so this block adds *zero* training cost. Recorded in the plan notes.

    # ---- E15: transformer on the LOCO subset ------------------------------
    # Parked 2026-10-06 (supervisor review): a third cross-crop backbone is an
    # addition to scope, not a completion of it. Two cross-crop arms (E5
    # DeepLabV3+, E6 ConvNeXt) already carry the architecture-consistency claim.
    # Kept in the plan, marked pending, so the gap is visible and reversible.
    _parked = dict(
        status="pending",
        reason="parked 2026-10-06: cut for now in the supervisor-aligned scope "
               "review; full drop decision deferred (nothing removed)")
    for crop in LOCO_SUBSET:
        add("E15", "recommended", "segb2", "loco", crop, "A2", "T1",
            note="does a transformer generalise better across crops?", **_parked)
    for crop in [c for c in LOCO_FOLDS if c not in LOCO_SUBSET]:
        add("E15", "full", "segb2", "loco", crop, "A2", "T1",
            note="transformer on the remaining folds", **_parked)
    for crop in LOCO_SUBSET:
        add("E15", "full", "segb2", "loco", crop, "A0", "T1",
            note="transformer without augmentation", **_parked)

    # ---- E16: SAM-B + LoRA ------------------------------------------------
    # Committed, not optional: the proposal's Objective 3 names "a SAM-based
    # model" alongside U-Net / DeepLabV3+ / SegFormer, and this arm carries the
    # RQ4 uncertainty/referral story. It is cheap to *run* (~8 T4-h); the gating
    # item is implementing it (smp has no SAM), which is why it sits in
    # `recommended` rather than `core` -- core stays achievable if SAM slips.
    add("E16", "recommended", "samb", "standard", None, "A2", "T1",
        status="pending", reason="SAM + LoRA is not implemented in models/factory.py",
        note="committed (proposal Objective 3); largest remaining implementation job")

    # ---- E13a/E13b: EMSAM (Enhanced Multi-Scale SAM) ----------------------
    # A second SAM-based arm, following the paper most directly on this exact
    # problem (Li et al. 2025, leaf-disease segmentation). In-domain standard
    # split first: confirm it trains and lands in a sane range before spending
    # LOCO folds on it. See models/emsam.py for what is kept from the paper
    # (MAA / LFEM / FFM) and what is adapted (dense multi-class head).
    add("E13a", "recommended", "emsam", "standard", None, "A2", "T1",
        note="EMSAM: SAM-B + MAA adapters + LFEM/FFM fusion (Li et al. 2025)")

    # E13b: the same arm with a 10x learning rate on the MAA adapters only.
    # E13a used the base lr (6e-5) tuned for a fully pretrained model; the
    # adapters are zero-initialised and were still near identity, so the arm
    # under-segmented the *class* structure (in-domain mIoU 0.229 vs 0.405 for
    # DeepLabV3+). The paper trains its adapters at 5e-4 (~8x). Only the adapter
    # group is raised; the head keeps the base lr, since the other arms'
    # randomly-initialised decoders already train fine at 6e-5. Measured effect
    # on the held-out test set: fg Dice 0.749 -> 0.777, mIoU 0.229 -> 0.369,
    # R2 0.484 -> 0.624.
    add("E13b", "recommended", "emsam", "standard", None, "A2", "T1",
        adapter_lr_mult=10.0,
        note="EMSAM + 10x adapter LR: isolates the zero-init MAA adapter lr")

    # ---- E13c: EMSAM capacity variant -------------------------------------
    # E13b closed most of the foreground-Dice gap to DeepLabV3+ but not the
    # mIoU gap (0.369 vs 0.405). The cause is structural: SAM's ViT is
    # single-scale and the head was two 3x3 convs + bilinear upsample, whereas
    # every baseline has a multi-scale decoder. E13c adds (1) a U-Net-style
    # decoder over the LFEM's 1/8, 1/4 and 1/2 stages and (2) 4x wider adapters
    # (reduction 4, four per block). Same recipe otherwise, adapter LR 10x.
    add("E13c", "recommended", "emsam2", "standard", None, "A2", "T1",
        adapter_lr_mult=10.0,
        status="pending",
        reason="parked 2026-10-06: EMSAM/SAM arm is out of the supervisor-aligned "
               "critical path; take/drop decision deferred (nothing removed)",
        note="EMSAM capacity variant: multi-scale decoder + wider MAA adapters")

    # ---- E8: leave-disease-out, the unconfounded disease-shift test ------
    # Selected set: the stratified pilot (LDO_STRATIFIED). The remaining folds
    # stay in the plan but are marked pending, so the sweep can be extended once
    # the trend has been reviewed. Folds already trained remain complete --
    # run_matrix.sh skips by runs/<id>/status.json, not by this flag.
    for fold in LDO_STRATIFIED:
        add("E8", "core", "dlv3", "leave_disease_out", fold, "A2", "T1",
            note="stratified LDO pilot (training-size band)")
    for fold in [f for f in ldo_folds() if f not in set(LDO_STRATIFIED)]:
        add("E8", "full", "dlv3", "leave_disease_out", fold, "A2", "T1",
            status="pending",
            reason="deferred 2026-10-07: outside the stratified pilot; extend "
                   "after the trend is reviewed",
            note="remaining leave-disease-out folds")

    return runs


def parse_exps(exp: Optional[Union[str, Iterable[str]]]) -> Optional[set[str]]:
    """Normalise an experiment filter to a set of exact ids.

    Accepts a single id, a comma-separated string ("E1,E2,E3") or any iterable.
    Matching is always *exact*, so "E1" never picks up E10 or E15.
    """
    if exp is None:
        return None
    if isinstance(exp, str):
        ids = [part.strip() for part in exp.split(",")]
    else:
        ids = [str(part).strip() for part in exp]
    ids = [i for i in ids if i]
    return set(ids) or None


def select(runs: list[RunSpec], tier: Optional[str] = None,
           exp: Optional[Union[str, Iterable[str]]] = None,
           status: Optional[str] = None) -> list[RunSpec]:
    """Filter by tier (cumulative), experiment id(s) and/or status.

    ``exp`` may be one id or several (``"E1,E2,E3"`` or ``["E1", "E2"]``).
    """
    out = list(runs)
    if tier:
        if tier not in TIER_ORDER:
            raise ValueError(f"tier must be one of {RUN_TIERS}, got {tier!r}")
        limit = TIER_ORDER[tier]
        out = [r for r in out if TIER_ORDER[r.tier] <= limit]
    exps = parse_exps(exp)
    if exps:
        out = [r for r in out if r.exp in exps]
    if status:
        out = [r for r in out if r.status == status]
    return out


def budget(runs: Optional[list[RunSpec]] = None,
           usd_per_h100: float = USD_PER_H100_HOUR) -> dict:
    """Per-tier run counts and cost, plus the cumulative totals."""
    runs = plan() if runs is None else runs
    per_tier: dict[str, dict] = {}
    for tier in RUN_TIERS:
        sel = select(runs, tier=tier)
        ready = [r for r in sel if r.status == "ready"]
        t4 = sum(r.t4_hours for r in ready)
        per_tier[tier] = {
            "runs": len(sel),
            "ready": len(ready),
            "pending": len(sel) - len(ready),
            "t4_hours": round(t4, 1),
            "h100_hours": round(t4 / T4_PER_H100, 1),
            "usd": round(t4 / T4_PER_H100 * usd_per_h100, 2),
        }
    return {
        "assumptions": {
            "unit": "T4-GPU-hours at max_iters=20000, 512^2, batch 8, AMP",
            "t4_per_h100": T4_PER_H100,
            "usd_per_h100_hour": usd_per_h100,
        },
        "per_tier": per_tier,
        "pending": [{"run_id": r.run_id, "exp": r.exp, "reason": r.reason}
                    for r in runs if r.status == "pending"],
    }


def config_dict(spec: RunSpec, base: str = "../_base.yaml") -> dict:
    """The YAML body for one run: inherits everything except the factor under test."""
    optim = {"max_iters": spec.max_iters}
    if spec.adapter_lr_mult != 1.0:
        optim["adapter_lr_mult"] = spec.adapter_lr_mult
    return {
        "extends": base,
        "run": {
            "id": spec.run_id,
            "seed": spec.seed,
            "device": "auto",
            "tags": [spec.exp, spec.tier, spec.aug, spec.transfer, spec.split_name],
        },
        "data": {
            "split": {"name": spec.split_name, "fold": spec.fold},
            "num_workers": 8,           # cloud pods have plenty of CPU
        },
        "model": {
            "arch": spec.arch.arch,
            "encoder": spec.arch.encoder,
            "encoder_weights": spec.encoder_weights,
            "classes": "auto",
        },
        "aug": {"rung": spec.aug},
        "optim": optim,
    }

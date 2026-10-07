"""The experiment matrix must be internally consistent and fully loadable."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest
import yaml

from plantseg_xfer.config import load_config
from plantseg_xfer.engine.train import split_file
from plantseg_xfer.experiments import (ARCHS, LOCO_FOLDS, SEEDS, budget, config_dict,
                                       make_id, plan, select)
from plantseg_xfer.paths import PROJECT_ROOT

BASE = PROJECT_ROOT / "configs" / "_base.yaml"
SPLITS = PROJECT_ROOT / "artifacts" / "splits"
GENERATED = PROJECT_ROOT / "configs" / "generated"
PLAN_JSON = PROJECT_ROOT / "artifacts" / "experiments" / "plan.json"


def load_spec(spec, tmp_path):
    body = yaml.safe_dump(config_dict(spec, base=str(BASE)), sort_keys=False)
    path = tmp_path / f"{spec.run_id}.yaml"
    path.write_text(body, encoding="utf-8")
    return load_config(path)


def test_run_ids_are_unique():
    ids = [r.run_id for r in plan()]
    assert len(ids) == len(set(ids))


def test_all_ready_configs_load_and_validate(tmp_path):
    ready = select(plan(), status="ready")
    assert ready, "the matrix should contain runnable runs"
    for spec in ready:
        cfg = load_spec(spec, tmp_path)
        assert cfg.run.id == spec.run_id
        assert cfg.model.arch == spec.arch.arch
        assert cfg.model.encoder == spec.arch.encoder
        assert cfg.model.encoder_weights == spec.encoder_weights
        assert cfg.data.split.name == spec.split_name
        assert cfg.data.split.fold == spec.fold
        assert cfg.aug.rung == spec.aug
        assert cfg.optim.max_iters == spec.max_iters


def test_every_ready_run_has_its_split_file():
    for spec in select(plan(), status="ready"):
        path = split_file(SPLITS, spec.split_name, spec.fold)
        assert path.exists(), f"{spec.run_id}: missing {path}"
        recorded = json.loads(path.read_text(encoding="utf-8"))["fold"]
        assert recorded == spec.fold, (
            f"{spec.run_id}: plan fold {spec.fold!r} != split file fold {recorded!r}")


def test_oracle_split_is_configurable(tmp_path):
    """Regression: oracle splits existed on disk but the validator rejected them."""
    spec = next(r for r in plan() if r.split_name == "oracle")
    cfg = load_spec(spec, tmp_path)
    assert cfg.data.split.name == "oracle"
    assert cfg.eval.selection == "training_domain_val"


def test_ldo_fold_names_are_slugged_correctly():
    """``Apple::apple black rot`` must resolve to ``fold_Apple_apple_black_rot.json``."""
    spec = next(r for r in plan() if r.split_name == "leave_disease_out")
    path = split_file(SPLITS, spec.split_name, spec.fold)
    assert path.exists()
    assert path.name == f"fold_{spec.fold.replace('::', '_').replace(' ', '_')}.json"
    assert "::" not in path.name and " " not in path.name


def test_leave_crop_out_covers_all_folds():
    loco = {r.fold for r in select(plan(), exp="E5") if r.split_name == "loco"}
    assert loco == set(LOCO_FOLDS)
    assert len(LOCO_FOLDS) == 14


def test_exp_filter_is_exact_and_accepts_several_ids():
    # exact matching: "E1" must never pull in E10..E17
    only_e1 = select(plan(), exp="E1")
    assert only_e1 and {r.exp for r in only_e1} == {"E1"}
    # a comma-separated list selects exactly those experiments
    three = select(plan(), exp="E1,E2,E3")
    assert {r.exp for r in three} == {"E1", "E2", "E3"}
    # an iterable works too, and whitespace is tolerated
    assert {r.exp for r in select(plan(), exp=["E2", " E3 "])} == {"E2", "E3"}
    # and the phase-1 subset really is the three cheap in-domain baselines
    assert {r.arch_key for r in three} == {"unet", "dlv3", "segb2"}
    assert all(r.split_name == "standard" for r in three)
    assert len(three) == 3


def test_key_comparison_has_all_three_seeds():
    runs = [r for r in plan() if r.split_name == "loco" and r.fold in ("Apple", "Tomato")]
    for fold in ("Apple", "Tomato"):
        for aug in ("A0", "A2"):
            seeds = {r.seed for r in runs if r.fold == fold and r.aug == aug}
            assert set(SEEDS) <= seeds, f"{fold}/{aug} is missing seeds: {seeds}"


def test_pending_runs_explain_themselves():
    pending = select(plan(), status="pending")
    assert pending
    for spec in pending:
        assert spec.reason, f"{spec.run_id} must explain why it is pending"


def test_cost_model_scales_linearly_with_iterations():
    spec = plan()[0]
    assert spec.t4_hours == pytest.approx(ARCHS[spec.arch_key].t4_hours)
    half = replace(spec, max_iters=spec.max_iters // 2)
    assert half.t4_hours == pytest.approx(spec.t4_hours / 2)


def test_tiers_are_cumulative_and_ordered():
    doc = budget()["per_tier"]
    # tiers are cumulative: each includes everything below it
    assert doc["core"]["runs"] < doc["recommended"]["runs"] < doc["full"]["runs"]
    # cost never decreases as the tier widens. It may *tie* between two tiers when
    # the wider tier's contents are all deferred (pending) -- e.g. after the E8
    # sweep is deferred behind the stratified pilot, "full" adds no runnable work
    # beyond "recommended". Strict increase is not guaranteed by design.
    assert doc["core"]["t4_hours"] <= doc["recommended"]["t4_hours"] <= doc["full"]["t4_hours"]
    assert doc["core"]["ready"] >= 40


def test_make_id_is_stable_and_filesystem_safe():
    rid = make_id("E8", "dlv3", "leave_disease_out", "Apple::apple black rot", "A2", "T1", 0)
    assert rid == "E8_dlv3r50_ldo-Apple_apple_black_rot_A2_T1_s0"
    assert "::" not in rid and " " not in rid


def test_generated_configs_match_the_plan():
    """``make configs`` must be re-run after editing the matrix."""
    on_disk = {p.stem for p in GENERATED.glob("*.yaml")}
    expected = {r.run_id for r in select(plan(), status="ready")}
    assert on_disk == expected, "configs/generated is stale; run `make configs`"


def test_plan_artifact_matches_the_code():
    doc = json.loads(PLAN_JSON.read_text(encoding="utf-8"))
    assert [r["run_id"] for r in doc["runs"]] == [r.run_id for r in plan()]
    assert doc["budget"]["per_tier"]["core"]["ready"] >= 40

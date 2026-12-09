.PHONY: help venv test manifest duplicates splits preregister verify \
        configs plan report measure eval eval-run freeze torch-cuda \
        cloud-bootstrap cloud-run pack-data thesis clean

PY := uv run python
TIER ?= core

help:
	@echo "setup"
	@echo "  make venv           create .venv (python 3.11) and install dev + torch deps"
	@echo "  make test           run the test suite"
	@echo "  make torch-cuda     install CUDA torch wheels (run on a Linux GPU box)"
	@echo "study inputs (local, once)"
	@echo "  make manifest       build artifacts/manifest.csv (+ class_map.json, dedup clusters)"
	@echo "  make duplicates     duplicate report + contact sheets"
	@echo "  make splits         build the standard / LOCO / leave-disease-out / oracle splits"
	@echo "  make preregister    freeze and hash all splits -> artifacts/preregistration.json"
	@echo "  make verify         check the frozen inputs are byte-identical to the record"
	@echo "experiments"
	@echo "  make configs        materialise configs/generated/*.yaml + plan.json + budget"
	@echo "  make plan           print the compute budget only (writes nothing)"
	@echo "  make report         status board over runs/*/status.json"
	@echo "  make measure        benchmark real cost on THIS machine (before renting a GPU)"
	@echo "  make eval           score every finished run on its held-out test set"
	@echo "  make eval-run RUN=runs/<id>"
	@echo "  make freeze         record the resolved environment -> artifacts/environment.lock"
	@echo "cloud (run these ON the pod -- see docs/cloud.md)"
	@echo "  make pack-data      tar the dataset for upload"
	@echo "  make cloud-bootstrap"
	@echo "  make cloud-run TIER=core|recommended|full"
	@echo "writing"
	@echo "  make thesis         build both thesis docx profiles (full + supervisor)"

venv:
	uv venv --python 3.11 .venv
	uv pip install -e ".[dev,torch]"

test:
	uv run pytest

manifest:
	$(PY) scripts/01_build_manifest.py

duplicates:
	$(PY) scripts/02_report_duplicates.py

splits:
	$(PY) scripts/03_build_splits.py

preregister:
	$(PY) scripts/04_preregister.py

verify:
	$(PY) scripts/04_preregister.py --verify

configs:
	$(PY) scripts/06_make_configs.py

plan:
	$(PY) scripts/06_make_configs.py --plan-only

report:
	$(PY) scripts/07_report_runs.py

measure:
	uv run python scripts/08_measure.py

eval:
	$(PY) scripts/09_evaluate.py --all --which test

eval-run:
	$(PY) scripts/09_evaluate.py --run-dir $(RUN) --which test

freeze:
	$(PY) scripts/10_freeze_env.py

torch-cuda:
	uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

pack-data:
	bash scripts/cloud/pack_dataset.sh

cloud-bootstrap:
	bash scripts/cloud/bootstrap.sh

cloud-run:
	bash scripts/cloud/run_matrix.sh $(TIER)

thesis:
	uv run --with python-docx python scripts/15_build_thesis_docx.py --profile full
	uv run --with python-docx python scripts/15_build_thesis_docx.py --profile supervisor

clean:
	rm -rf .pytest_cache

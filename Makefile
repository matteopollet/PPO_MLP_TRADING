# Raccourcis de reproductibilité (Python 3.12). `make install` crée .venv depuis requirements.lock.
PY ?= .venv/bin/python
TORCH := $(shell grep '^torch==' requirements.lock)

.PHONY: install test smoke reports final paper

install:
	python3.12 -m venv .venv
	$(PY) -m pip install "$(TORCH)" --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -r requirements.lock

test:
	$(PY) -m pytest -q tests

# non-régression PPO (déterminisme + référence), quelques secondes
smoke:
	$(PY) -m pytest -q tests/test_regression.py

# régénère tableaux et figures depuis les CSV sauvés dans experiments/results/ (sans réentraîner, < 30 s).
# Dissection, diagnostics et figures de poids du test final rechargent les checkpoints (non versionnés) : exclus.
reports:
	for e in exp6c_news exp7_seeds exp8_hpo exp9_bptt exp10_meta exp11_synthetic_ic exp12_ic_breadth exp13_factors; do \
		$(PY) -m experiments.$$e --report-only || exit 1; done

# RÉENTRAÎNE l'évaluation finale (BASE, 5 seeds x 200k pas, val + test) et écrase experiments/results/final/
# et checkpoints/final/ : ~35 s sur un Mac 12 cœurs. Les expériences 30 seeds se relancent une à une
# (python -m experiments.<exp>), plusieurs heures chacune sur le serveur de l'école.
final:
	$(PY) -m experiments.final_test

# paper trading : un pas quotidien (télécharge Yahoo + FRED) ; registre et tableau de bord dans paper/ (non versionnés)
paper:
	$(PY) -m experiments.paper_trading --backfill 2026-01-01

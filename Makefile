.PHONY: test reproduce studies holdout figures
PY ?= python

test:
	$(PY) -m pytest -q

reproduce:
	$(PY) scripts/reproduce.py

studies:
	$(PY) scripts/ablation.py
	$(PY) scripts/tuning.py
	$(PY) scripts/positive_control.py
	$(PY) scripts/random_universes.py

holdout:  ## needs ELASSO_PANEL set to the rebuilt panel
	$(PY) scripts/holdout.py

figures:
	$(PY) scripts/figures.py

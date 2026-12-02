PYTHON ?= python3

.PHONY: lint
lint:
	ruff check --exit-zero .

.PHONY: format
format:
	ruff check --fix .
	ruff format .

.PHONY: growth
growth:
	$(PYTHON) scripts/03_growth_curves.py

.PHONY: figures
figures:
	$(PYTHON) scripts/03_growth_curves.py
	$(PYTHON) scripts/18_plot_streamlined_addendum.py

.PHONY: heatmap
heatmap:
	$(PYTHON) scripts/15_drug_feature_heatmap.py

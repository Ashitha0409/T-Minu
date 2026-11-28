.PHONY: audit data train eval report test dashboard api

PYTHON ?= python

audit:
	$(PYTHON) scripts/day1_audit.py

data:
	$(PYTHON) -m aegis.ingest

train:
	$(PYTHON) -m aegis.models

eval:
	$(PYTHON) -m eval.metrics

report:
	$(PYTHON) -m eval.report

test:
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) -m pytest -p no:cacheprovider -v

dashboard:
	$(PYTHON) -m streamlit run app/dashboard.py

api:
	$(PYTHON) -m uvicorn serve.api:app --reload --port 8000

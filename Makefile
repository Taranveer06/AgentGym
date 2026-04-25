PYTHON ?= python3

.PHONY: setup setup-train test validate serve baseline corpus train trl-train eval verify demo plots all

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

setup-train:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev,train]"

test:
	PYTHONPATH=. $(PYTHON) -m pytest -q

validate:
	openenv validate --verbose .

serve:
	$(PYTHON) -m uvicorn server.app:app --host 0.0.0.0 --port 7860

baseline:
	PYTHONPATH=. $(PYTHON) scripts/offline_baseline.py

corpus:
	PYTHONPATH=. $(PYTHON) scripts/generate_offline_corpus.py

train:
	PYTHONPATH=. $(PYTHON) train_adversarial.py

trl-train:
	PYTHONPATH=. $(PYTHON) scripts/train_trl_sft.py

eval:
	PYTHONPATH=. $(PYTHON) scripts/eval_before_after.py

verify:
	PYTHONPATH=. $(PYTHON) scripts/verify_calculations.py

demo:
	PYTHONPATH=. $(PYTHON) scripts/run_demo.py

plots:
	PYTHONPATH=. $(PYTHON) scripts/generate_submission_plots.py

all: baseline corpus trl-train train eval verify demo plots

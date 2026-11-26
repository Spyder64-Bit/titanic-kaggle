VENV := .venv
PY   := $(VENV)/bin/python

.PHONY: setup data train test lint notebooks submit kaggle-push clean

setup:
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install -r requirements.txt

data:
	$(VENV)/bin/kaggle competitions download -c titanic -p data/raw
	cd data/raw && unzip -o titanic.zip && rm titanic.zip

train:
	$(PY) -m titanic.train

test:
	$(VENV)/bin/pytest -q

lint:
	$(VENV)/bin/ruff check src tests
	$(VENV)/bin/ruff format --check src tests

notebooks:
	$(VENV)/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

# Usage: make submit FILE=submissions/submission_woman_child_group_rule.csv MSG="..."
submit:
	$(VENV)/bin/kaggle competitions submit -c titanic -f $(FILE) -m "$(MSG)"

# Upload/update the self-contained notebook in kaggle/ to Kaggle
kaggle-push:
	$(VENV)/bin/kaggle kernels push -p kaggle

clean:
	rm -rf data/processed/* submissions/*.csv
	find . -name __pycache__ -prune -exec rm -rf {} +

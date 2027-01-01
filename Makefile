.PHONY: setup clean jupyter test lint

PYTHON = python3
VENV_DIR = venv
PIP = $(VENV_DIR)/bin/pip

setup:
	$(PYTHON) -m venv $(VENV_DIR)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e . --no-deps
	@echo "Setup complete. Run 'source $(VENV_DIR)/bin/activate' to activate the environment."

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf $(VENV_DIR)
	rm -rf .pytest_cache

jupyter:
	$(VENV_DIR)/bin/jupyter lab

test:
	@if [ -x $(VENV_DIR)/bin/pytest ]; then \
		$(VENV_DIR)/bin/pytest tests/; \
	else \
		$(PYTHON) -m unittest discover -s tests -v; \
	fi

lint:
	ruff check src tests data
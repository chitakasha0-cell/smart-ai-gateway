PYTHON ?= python3
PYTHONPATH := src

.PHONY: test lint demo

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

lint:
	ruff check src tests

demo:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m smart_gateway.cli --demo

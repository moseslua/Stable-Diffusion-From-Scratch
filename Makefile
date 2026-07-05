.PHONY: install install-dev install-cuda install-mlx test test-unit test-integration test-smoke test-math format lint type-check clean train-smoke sample-smoke help

help:
	@echo "Generative Models from First Principles - Makefile"
	@echo ""
	@echo "Available targets:"
	@echo "  install       - Install base dependencies"
	@echo "  install-dev   - Install development dependencies"
	@echo "  install-cuda  - Install CUDA dependencies"
	@echo "  install-mlx   - Install MLX dependencies for Apple Silicon"
	@echo "  test          - Run all tests"
	@echo "  test-unit     - Run unit tests only"
	@echo "  test-integration - Run integration tests only"
	@echo "  test-smoke    - Run smoke tests only"
	@echo "  format        - Format code with black"
	@echo "  lint          - Lint code with ruff"
	@echo "  type-check    - Type check with mypy"
	@echo "  clean         - Remove generated files"
	@echo "  train-smoke   - Run smoke training test"
	@echo "  sample-smoke  - Run smoke sampling test"

install:
	pip install -e .

install-dev:
	pip install -e . -r requirements/dev.txt

install-cuda:
	pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
	pip install -e .

install-mlx:
	pip install -e . -r requirements/mlx.txt

test:
	pytest tests -v

test-unit:
	pytest tests/unit -v

test-integration:
	pytest tests/integration -v

test-smoke:
	pytest tests/smoke -v -m smoke

test-math:
	pytest tests/unit/test_diffusion_math.py tests/unit/test_vae_kl.py -v

format:
	black src tests scripts
	ruff format src tests scripts

lint:
	ruff check src tests scripts

type-check:
	mypy src scripts

train-smoke:
	python scripts/train.py model=ae dataset=toy2d model.architecture=mlp trainer=smoke trainer.max_steps=2 runtime.device=cpu

sample-smoke:
	pytest tests/smoke/test_smoke.py -v -m smoke -k sample_script_writes_image_grid

clean:
	rm -rf build dist *.egg-info
	rm -rf .pytest_cache .coverage htmlcov
	rm -rf .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

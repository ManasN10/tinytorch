.PHONY: help setup build lint test-cpp test-py verify demo sanitize test-full mnist chars bench \
        release-check clean-data

PY      := .venv/bin/python
CMAKE   := .venv/bin/cmake
BIN     := $(CURDIR)/.venv/bin
JOBS    ?= 4
# Plain `make setup` works everywhere. On Linux without a GPU, this saves a 3 GB download:
#   make setup TORCH_INDEX=https://download.pytorch.org/whl/cpu
TORCH_INDEX ?=
# Shown in the report, for example: make bench NOTE="a shared cloud machine"
NOTE    ?=
# Long jobs take turns with other projects on this computer, if the helper is installed.
HEAVY   := $(if $(wildcard $(HOME)/.project-kits/heavy),$(HOME)/.project-kits/heavy,)
CPP     := $(shell find include src python tests/cpp bench -name '*.h' -o -name '*.cpp' 2>/dev/null)
CONFIG  := -G Ninja -DCMAKE_MAKE_PROGRAM=$(BIN)/ninja -DPython_EXECUTABLE=$(CURDIR)/$(PY)

export PYTHONPATH := $(CURDIR)/python

help:  ## List the commands
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*## /\t/' | expand -t 16

setup:  ## Create the virtual environment and build
	@command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
	@test -x $(PY) || uv venv -q --python 3.13 .venv
	$(if $(TORCH_INDEX),uv pip install -q -p .venv --index-url $(TORCH_INDEX) $$(grep '^torch==' requirements-dev.txt))
	uv pip install -q -p .venv -r requirements-dev.txt
	@$(MAKE) --no-print-directory build

build:  ## Compile the library and the C++ tests
	@$(CMAKE) -S . -B build $(CONFIG) -DTT_TESTS=ON -DTT_WERROR=ON > build.log 2>&1 || { cat build.log; exit 1; }
	@$(CMAKE) --build build

lint:  ## Formatting, lint and types
	$(BIN)/clang-format --dry-run --Werror $(CPP)
	$(BIN)/ruff format --check .
	$(BIN)/ruff check .
	$(BIN)/mypy python/tinytorch

test-cpp: build
	build/test_core --gtest_brief=1

test-py: build
	$(PY) -m pytest -q -n $(JOBS)

verify: build lint test-cpp test-py  ## Everything that must pass before a commit

demo: build  ## Train on 500 images for a few seconds and plot the loss
	$(PY) examples/mnist_mlp.py --fixture

sanitize:  ## C++ and Python tests with memory, undefined-behavior and thread checks (Linux)
	JOBS=$(JOBS) scripts/sanitize.sh

test-full: build  ## 500 random cases per operation, then the sanitizers
	rm -f results/grad_check.json results/loss_curve.json results/memory.json
	TT_CASES=500 TT_REPORT_DIR=results $(HEAVY) $(PY) -m pytest -q -n $(JOBS)
	$(HEAVY) $(MAKE) --no-print-directory sanitize

mnist: build  ## Train on all of MNIST with three seeds
	$(HEAVY) $(PY) examples/mnist_mlp.py --seeds 0 1 2

chars: build  ## Train the character model and compare it with a bigram baseline
	$(HEAVY) $(PY) examples/char_transformer.py

bench: build  ## Time every matmul stage and PyTorch, then rewrite docs/PERFORMANCE.md
	@$(CMAKE) -S . -B build $(CONFIG) -DTT_BENCH=ON > /dev/null
	@$(CMAKE) --build build
	$(HEAVY) build/bench_matmul --benchmark_repetitions=10 --benchmark_min_time=0.05s \
	  --benchmark_enable_random_interleaving=true --benchmark_out_format=json \
	  --benchmark_out=results/matmul_stages.json > /dev/null
	$(HEAVY) $(PY) bench/compare_torch.py
	$(PY) bench/context.py $(if $(NOTE),"$(NOTE)")
	$(PY) scripts/performance_report.py

release-check:  ## Fresh clone, full verify, README against result files, secrets scan
	scripts/release_check.sh

clean-data:  ## Show downloaded files and delete them
	@du -sh data 2>/dev/null || echo "nothing downloaded"
	rm -rf data

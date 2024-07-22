## Summary of available make targets:
##
## make help         -- Display this message
## make -B venv      -- (Re)install all requisite Python packages
## make format       -- Run code formatter
## make lint         -- Run linter and type checker
## make tests        -- Run tests
## make licenses     -- Summarize licenses used by packages in your venv
##
## See also 'make -C requirements help' for information about the
## requirements files.
##
## This Makefile needs to be run inside a virtual environment.

ifndef VIRTUAL_ENV
ifdef CONDA_PREFIX
$(warning "For better compatibility, consider using a plain Python venv instead of Conda")
VIRTUAL_ENV := $(CONDA_PREFIX)
else
$(error "This Makefile needs to be run inside a virtual environment")
endif
endif

# The list of requirements/*.txt files to install in the venv. If you
# have a requirements/extra.txt, it is always installed.
REQUIREMENTS ?= base ci dev

# Select a CUDA version. This influences the package index used to
# fetch binary wheels for PyTorch and related packages. When updating
# those packages, you may need to adjust this line.
CUDA_VERSION := $(if $(shell nvidia-smi --list-gpus 2> /dev/null),cu121,cpu)

# Choose the right PyTorch version. Generally, you need to pick a
# PyTorch version compatible with the CUDA version available in your
# system. On a CPU-only machine, installing the CPU version of PyTorch
# saves saves some bandwidth and disk space. If you need additional
# GPU-enabled packages which provide their own repository of
# precompiled wheels, you will need to extend the line below
# accordingly.
export PIP_EXTRA_INDEX_URL += https://download.pytorch.org/whl/$(CUDA_VERSION)

help:
	@sed -nE 's/^## ?//p' $(MAKEFILE_LIST)

venv: $(VIRTUAL_ENV)/timestamp

$(VIRTUAL_ENV)/timestamp: requirements/$(CUDA_VERSION)/*.txt
	pip install -q pip==24.0 pip-tools==7.4.0
	pip-sync $(foreach f,$(REQUIREMENTS),requirements/$(CUDA_VERSION)/$f.txt)
ifneq ($(wildcard requirements/extra.txt),)
	pip install -r requirements/extra.txt
endif
	pip install -e .
	@touch $(VIRTUAL_ENV)/timestamp

format: venv
	isort g4k tests notebooks
	black g4k tests notebooks

lint: venv
	ruff check g4k tests notebooks
	# we don't check the typing in the notebooks
	mypy g4k tests

tests: venv
	pytest -m '$(MARK)'

licenses: venv
	pip-licenses --from=mixed --order=license --summary

.PHONY: help venv format lint tests licenses

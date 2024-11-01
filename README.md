# Installation

To start working on this project, clone the repository and make sure
you have a virtual environment with the correct Python version (currently
requires >= 3.12.4) set up,
for instance:

```bash
git clone git@git.dida.do:dida/genial4kmu.git
cd genial4kmu
(
    WARNING: the Python 3.12 on NAS has some issues. Left here as long term solution.
    Quick fix: install your own Python 3.12 and use this to replace the next line:
    ~/your_own/bin/python3.12 -m venv --prompt g4k .venv
)
/media/NAS/applications/bin/python3.12 -m venv --prompt g4k .venv
source .venv/bin/activate
```

Once you activated your python environment, you can install all
necessary dependencies with

```bash
make sync-all
```

## Docker setup

To use the docker setup, you need to have docker installed on your machine. You can find the installation instructions [here](https://docs.docker.com/get-docker/).
All docker container are defined in the docker folder as docker-compose files.
Each folder is named after the main service it provides. The main services are:

- `ollama-dc`: Provides the OLLAMA and Ollama WebUI services
- `qdrant`: Provides the Qdrant service and a embedding service (also available as cpu version)

To start a service, you can use the following command:

```bash
docker-compose --env-file .env -f docker/<service>/compose.yaml up
```

### Environment variables

The docker-compose files use environment variables to configure the services. You can find the environment variables in the `.env` file in the root of the repository. You can change the values of the environment variables in the `.env` file to configure the services.

Example of the `.env` file:

```bash
OLLAMA_VOLUME_PATH="./ollama_data"
QDRANT_VOLUME_PATH="./qdrant_store"
TEXT_EMBEDDING_VOLUME_PATH="./models"
```

## Adding or updating requirements

If you need to add a requirement, add it to the corresponding section in
`pyprojects.toml`.

To install it locally, it is enough to run

```bash
make sync-all
```

Before commiting, you should update the lockfiles by running

```bash
make lock
```

If you need any additional tools for local development, such as a
language server, you list those in the section `[project.optional-dependencies]` in
`pyproject.toml`. They will be also be installed with the previous command.

Make sure to commit the `uv.lock` file.

TODO: the following feature doesn't exist any more.

To update all requirements to the newest compatible versions (except
those which have a pinned package version in `pyproject.toml`), use the
following command:

```bash
make -B requirements-update
```

## Development

You can format and lint and your code and run tests with

```bash
make format lint tests
```

Please run these commands before opening a merge request.

You can check the licenses of the packages installed in your virtual environment with

```bash
make licenses
```

### Pre-commit hooks

For using pre-commit hooks, you need to install the pre-commit package first (should be already installed in the virtual environment).:

```bash
uv pip install pre-commit
```

When you have pre-commit installed, you can install the hooks with:

```bash
pre-commit install
```

This will install the pre-commit hooks for this repository. The hooks will run before every commit. If you want to run the hooks manually, you can do so with:

```bash
pre-commit run --all-files
```

### Using Jupytext

Version controlling jupyter `.ipynb` files is not very ergonomic.
Diffs can look very cluttered and accidentally committing notebooks including cell
output can blow up the repository size. To remedy this, we use the jupyter extension
`jupytext`. It can convert jupyter notebooks to text formats and vice versa.
Jupytext is already configured to create a "paired" python script for every notebook
created in this repository. This means that for every `.ipynb` file in this repo,
a corresponding `.py` file is created, whenever you save the `.ipynb`. Please only
commit the `.py` file to git and not `.ipynb` (`.ipynb` files are already gitignored).
You can change the jupytext configuration in this projects `pyproject.toml`, see also
the [documentation](https://jupytext.readthedocs.io/en/latest/index.html) for
further information.

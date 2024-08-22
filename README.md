## Installation

To start working on this project, clone the repository and make sure
you have a virtual environment with the correct Python version set up,
for instance:

```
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

```
pip install --upgrade pip
make -B venv
```

### Adding or updating requirements
If you need to add a requirement, add it to the corresponding section in 
`pyprojects.toml`.

To install it locally, it is enough to run
```
make -B venv
```
 
Before commiting, you should update the lockfiles by running
```
make -B requirements 
```

If you need any additional tools for local development, such as a
language server, you list those in the section `[project.optional-dependencies]` in
`pyproject.toml`. They will be also be installed with the previous command.

Make sure to commit all of the `.lock` files in the `requirements` directory.

To update all requirements to the newest compatible versions (except
those which have a pinned package version in `pyproject.toml`), use the
following command:

```
make -B requirements-update
```

## Development

You can format and lint and your code and run tests with

```
make format lint tests
```

Please run these commands before opening a merge request.

You can check the licenses of the packages installed in your virtual environment with
```
make licenses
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

## Deployment as a container

The `build-container.sh` script provides a sensible starting point to create a
container image for your project, including steps needed to push it to an
artifact repository.  Look into the "Project settings" section of that file and
edit it accordingly.

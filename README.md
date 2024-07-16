# New project blueprint

## Initialisation

This project is a blueprint for starting new projects. Follow these
steps to get stared:

1. Create a new directory and git repo for you project, e.g.
   ```
   git init g4k
   cd g4k
   ```
2. Copy all files of this repository to the new project
   directory. Make sure not to overwrite your freshly created `.git`
   directory in the process. (It's not necessary to preserve the Git
   history of the blueprint repository.)
3. Set the project name. The name "g4k" is used as a
   placeholder. You can run `./set_package_name.sh newname` to perform
   all necessary substitutions automatically.
4. Add your project dependencies to the `requiments/*.in` files as
   follows:
   - `base.in` is for the base dependencies needed everywhere,
     including in the deployed product.
   - `ci.in` is for dependencies needed in the CI, such as code
     linting and test tools.  These packages are also installed in the
     development environment.
   - `dev.in` is for packages needed locally during development (but
     not in the CI).  For instance, Jupyter and TensorBoard belong
     here.
   Typically, you should _not_ pin package versions in the `.in`
   files. Exceptions to this rule are packages which need manual work
   to update such as PyTorch.
5. Run `make -C requirements all` to generate "frozen" package lists
   from your `.in` files (this can be quite slow). Stage and commit
   the resulting `.txt` files.
6. Make sure to replace this README with a description of your
   project. This subsection can be erased as it's not relevant
   anymore, but you should keep (and possibly extend) the two
   subsections below which give instructions to the user.

**Note:** This project is set to use Python 3.11. If you want to
change this or update the Python version in the future, please adjust
the files `.gitlab-ci.yml` and `pyproject.toml`.

After this step you can proceed with the following steps.

## Installation

To start working on this project, clone the repository and make sure
you have a virtual environment with the correct Python version set up,
for instance:

```
git clone git@git.dida.do:dida/g4k.git
cd g4k
python3.10 -m venv --prompt g4k .venv
source .venv/bin/activate
```

Once you activated your python environment, you can install all
necessary dependencies with

```
make -B venv
```

### Adding or updating requirements
If you need to add a requirement, change the corresponding file in
`requirements/*.in` and then run:

```
make -C requirements all
```

If you need any additional tools for local development, such as a
language server, you list those in `requirements/extra.txt`. They will
be also be installed with the previous command.

Make sure to commit all of the `.in` _and_ `.txt` files (except
`extras.txt`, if you have one) in the `requirements` directory.

To update all requirements to the newest compatible versions (except
those which have a pinned package version in the `.in` files), use the
following command:

```
make -C requirements update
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

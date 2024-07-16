#!/usr/bin/env python
import argparse
import json
import subprocess
import sys
from tempfile import NamedTemporaryFile


def call_pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", *args], stdout=sys.stderr)


cli = argparse.ArgumentParser(description="Freeze Python requirements.")
cli.add_argument(
    "--hashes",
    action="store_true",
    help="include package hashes in the output",
)
cli.add_argument(
    "-c",
    "--constraint",
    action="append",
    help="like the corresponding pip option",
    default=[],
)
cli.add_argument(
    "--extra-index-url",
    action="append",
    help="like the corresponding pip option",
    default=[],
)
cli.add_argument(
    "--find-links",
    action="append",
    help="like the corresponding pip option",
    default=[],
)
cli.add_argument(
    "requirement",
    nargs="*",
    help="package listing in pip's requirements format"
    " (see https://pip.pypa.io/en/stable/user_guide/#requirements-files)",
)
args = cli.parse_args()

with NamedTemporaryFile("r") as f:
    call_pip(
        "install",
        "--dry-run",
        "--ignore-installed",
        "--isolated",
        f"--report={f.name}",
        *(f"--find-links={v}" for v in args.find_links),
        *(f"--extra-index-url={v}" for v in args.extra_index_url),
        *(f"--constraint={v}" for v in args.constraint),
        *(f"--requirement={v}" for v in args.requirement),
    )
    report = json.load(f)

if report["version"] != "1":
    raise RuntimeError(f"Wrong pip report version: expected 1, got {report.version}")

lines = []
for pkg in report["install"]:
    name = pkg["metadata"]["name"]
    version = pkg["metadata"]["version"]
    hash = pkg["download_info"]["archive_info"]["hash"].replace("=", ":", 1)
    lines.append(f"{name}=={version} --hash={hash}" if args.hashes else f"{name}=={version}")

for line in sorted(lines, key=str.lower):
    print(line)

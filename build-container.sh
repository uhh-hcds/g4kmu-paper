#!/bin/bash
#= Build container image, optionally pushing it to the artifact registry.
#=
#= Options:
#=   -f, --force  Build image even if Git worktree is not clean.
#=   -p, --push   Push image to artifact registry after building.
#=   --push-only  Push latest image to artifact registry without building.
#=   -h, --help   Display this message and quit.

### Preamble
# Exit on failure, pipe failure
set -euo pipefail

# Print all lines in this file starting with #=
function print_help { sed -rn 's/^#= ?//;T;p' "$0"; }

# Write log message to stderr
function log { echo >&2 "$@"; }

# Write log message to stderr and exit with error
function die { log "$@"; exit 1; }

### Parse CLI arguments
args=$(getopt -o 'hfp' -l 'help,force,push,push-only' -- "${@}") || exit
eval "set -- ${args}"

build=1
push=''
force=''

while [[ $# -gt 0 ]]; do
    case "$1" in
        -f | --force) force=1; shift 1;;
        -p | --push) push=1; shift 1;;
        --push-only) push=1; build=''; shift 1;;
        -h | --help) print_help; exit 0;;
        --) shift; break;;
        *) die "Invalid argument: $1";;
    esac
done

if [[ -z $force ]] && ! git diff --quiet --exit-code; then
    die 'Git worktree is not clean, aborting (use -f to build anyway)'
fi

### Project settings
artifact_registry='europe-west1-docker.pkg.dev/<PROJECT-ID>/<SUBFOLDER>'
image_tag='<IMAGE-TAG>'

containerfile='
FROM python:3.11-slim as app

WORKDIR /app

COPY requirements/cpu/base.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY g4k g4k
RUN python -m compileall .

RUN useradd appuser
USER appuser

ENTRYPOINT ["python", "-mg4k"]
'

# We ignore all files that are not tracked by Git to eliminate the risk that
# the COPY directive copies spurious content such as temporary files.  You
# should add more "!" lines if you need to copy other directories.
ignorefile="
*
$(git ls-files | sed s/^/!/)
"

### Main build logic

# Use docker when available, fall back to podman
docker=$(which docker || which podman)

# Compute additional build info
dest_image_tag="$artifact_registry/$image_tag:git-$(git rev-parse --short HEAD)"
created="$(date --rfc-3339=seconds)"
revision="$(git rev-parse HEAD)"
built_by="$USER@$HOSTNAME"

# Finally, build and optionally push the image
if [[ -n $build ]]; then
    $docker build . \
            --file <(echo "$containerfile") \
            --ignorefile <(echo "$ignorefile") \
            --tag "$image_tag" \
            --label org.opencontainers.image.created="$created" \
            --label org.opencontainers.image.revision="$revision" \
            --label do.dida.built_by="$built_by"
fi

if [[ -n $push ]]; then
    [[ -z $force ]] || die 'Cannot push with -f build'
    registry_domain="${artifact_registry%%/*}"
    # Log into the Google artifact registry if applicable.
    if [[ $registry_domain == *.pkg.dev ]] \
           && ! $docker login --get-login "$registry_domain" > /dev/null;
    then
        log "Not authenticated, attempting to login using gcloud oauth token"
        gcloud auth print-access-token \
            | $docker login -u oauth2accesstoken --password-stdin "$registry_domain"
    fi
    log "Pushing to $dest_image_tag"
    $docker push "$image_tag" "$dest_image_tag"
fi

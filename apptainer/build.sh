#!/bin/bash
export CURRENT_DIR=$(pwd)
git_cryoluge="${CURRENT_DIR}/../cryoluge"
git_csp2="${CURRENT_DIR}/../csp2"
git_mojit="${CURRENT_DIR}/../mojit"
# TODO: replace these with git URLs

# find the project sources
binds=()

addbind() {
    binds+=(--bind "$1:$2")
}

foundat=
findproject() {
    case "$1" in
        "https://"*)
            foundat="$1"
            ;;
        "http://"*)
            echo "ERROR: always download code with HTTPs, not HTTP  $1"
            exit 1
            ;;
        *)
            if [ -d "$1" ]; then
                addbind "$1" "$2"
                foundat="$2"
            else
                echo "ERROR: no folder found at: $1"
                exit 1
            fi
            ;;
    esac
}

findproject "$git_cryoluge" "/src/cryoluge"
git_cryoluge="$foundat"

findproject "$git_csp2" "/src/csp2"
git_csp2="$foundat"

findproject "$git_mojit" "/src/mojit"
export git_mojit="$foundat"

export APPTAINER_TMPDIR=/scratch/scratch
export TMPDIR=/scratch/tmp

# Classic Intel compiler, used only while the image is built. Set INTEL_ROOT
# to the directory that contains
# compilers_and_libraries/linux/bin/compilervars.sh. The tree is mounted at
# the prefix recorded in that script, which is not kept in the finished image.
intel_vars_rel=compilers_and_libraries/linux/bin/compilervars.sh
if [ -z "${INTEL_ROOT:-}" ]; then
    echo "ERROR: set INTEL_ROOT to the Intel classic compiler install."
    echo "It must contain ${intel_vars_rel}"
    exit 1
fi
intel_root=${INTEL_ROOT%/}
if [ ! -f "${intel_root}/${intel_vars_rel}" ]; then
    echo "ERROR: ${intel_root}/${intel_vars_rel} does not exist."
    exit 1
fi
prod_dir=$(sed -n 's/^PROD_DIR="\([^"]*\)".*/\1/p' "${intel_root}/${intel_vars_rel}")
container_intel=${prod_dir%%/compilers_and_libraries*}
if [ -z "$container_intel" ] || [ "$container_intel" = "$prod_dir" ]; then
    echo "ERROR: could not read the install prefix from ${intel_root}/${intel_vars_rel}"
    exit 1
fi
echo "Using Intel compiler at ${intel_root}"
echo "Mounting it in the container at ${container_intel}"
binds+=(--bind "${intel_root}:${container_intel}:ro")

# build the app container
apptainer build \
    --force \
    "${binds[@]}" \
    --build-arg "intel_prefix=${container_intel}" \
    --build-arg git_cryoluge="$git_cryoluge" \
    --build-arg git_csp2="$git_csp2" \
    --build-arg git_mojit="$git_mojit" \
    -B /scratch:/tmp -B ~/.ssh/:/root \
    pyp.sif \
    apptainer/pyp.def

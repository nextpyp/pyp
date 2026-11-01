#!/bin/bash

git_cryoluge="/scratch/cryoluge"
git_csp2="/scratch/csp2"
git_mojit="/scratch/mojit"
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

# Host Intel classic compiler (Parallel Studio 2020). It is bind-mounted for
# the duration of %post so externals.sh can compile the ALTCPU Relion. The
# scripts inside that tree hardcode this absolute path, so the mount point
# has to be the same path pyp.def creates.
intel_root=/opt/apps/rhel8/intel-2020
intel_vars="${intel_root}/compilers_and_libraries/linux/bin/compilervars.sh"
if [ ! -f "$intel_vars" ]; then
    echo "ERROR: Intel classic compiler not found at ${intel_vars}"
    echo "The CPU-accelerated Relion build needs this tree mounted into the container."
    exit 1
fi
binds+=(--bind "${intel_root}:${intel_root}:ro")

# build the app container
apptainer build \
    --force \
    "${binds[@]}" \
    --build-arg git_cryoluge="$git_cryoluge" \
    --build-arg git_csp2="$git_csp2" \
    --build-arg git_mojit="$git_mojit" \
    -B /scratch:/tmp -B ~/.ssh/:/root \
    pyp.sif \
    apptainer/pyp.def

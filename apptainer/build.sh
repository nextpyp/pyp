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

# WarpTools comes from the prebuilt warp conda package. Compiling it from
# the nextPYP fork of Warp is switched off: set warp_from_source=true to
# turn it back on. That also needs, as when it was in use:
#   - --build-arg warp_src="$warp_src" --build-arg warp_ref="${WARP_REF:-}"
#     in the apptainer build command below
#   - mkdir -p "$APPTAINER_ROOTFS/src/warp" in %setup of pyp.def
#   - export WARP_SRC='{{ warp_src }}' WARP_REF='{{ warp_ref }}' before
#     pixi-envs.sh is sourced in %post of pyp.def
# Options:
#   WARP_SRC  A git URL, a local checkout, or "prebuilt" to install the warp
#             conda package instead of compiling.
#   WARP_REF  Branch or tag to build. The default is main for a URL and the
#             checked-out commit for a local checkout.
# A URL is cloned here, on the host, and the clone is mounted into the build.
# The fork is private and the image has no credentials for it, which is also
# why the default is the SSH address. A local checkout is cloned again inside
# the image, so changes that are not committed are left out.
WARP_SRC=${WARP_SRC:-git@gitlab.cs.duke.edu:nextpyp/warp.git}
warp_src=prebuilt
warp_from_source=false
if [ "$warp_from_source" = true ] && [ "$WARP_SRC" != prebuilt ]; then
    if [ -d "$WARP_SRC" ]; then
        if [ -n "$(git -c safe.directory='*' -C "$WARP_SRC" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
            echo "WARNING: ${WARP_SRC} has uncommitted changes, which will not be built"
        fi
        if [ -n "${WARP_REF:-}" ]; then
            echo "Building WarpTools from ${WARP_SRC} at ${WARP_REF}"
        else
            echo "Building WarpTools from ${WARP_SRC}"
        fi
        findproject "$WARP_SRC" "/src/warp"
    else
        warp_ref=${WARP_REF:-main}
        warp_clone=$(mktemp -d "${TMPDIR}/warp-src.XXXXXX") || exit 1
        trap 'rm -rf "$warp_clone"' EXIT
        # GitLab only takes SSH keys for git@ addresses. When no key is
        # accepted, ssh falls back to a password prompt that can never
        # succeed, so restrict it to keys and fail with a message instead.
        warp_ssh=${GIT_SSH_COMMAND:-ssh -o PreferredAuthentications=publickey}
        # Under sudo, root has neither your key nor your known_hosts, and
        # cannot read them from an NFS home. Clone as the user who ran sudo.
        warp_user=$(id -un)
        warp_git=(env "GIT_SSH_COMMAND=$warp_ssh" git)
        if [ "$(id -u)" = 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
            warp_user=$SUDO_USER
            chown "$warp_user" "$warp_clone"
            warp_git=(sudo -H -u "$warp_user" "${warp_git[@]}")
        fi
        echo "Cloning ${WARP_SRC} at ${warp_ref} as ${warp_user}"
        if ! "${warp_git[@]}" -c advice.detachedHead=false clone --quiet --depth 1 --branch "$warp_ref" "$WARP_SRC" "$warp_clone"; then
            echo "ERROR: could not clone ${WARP_SRC} at ${warp_ref} as ${warp_user} on $(hostname)"
            echo "For an SSH address, this has to work for that user on this machine:"
            echo "    ssh -T git@gitlab.cs.duke.edu"
            echo "If the key is not in that user's ~/.ssh, name it:"
            echo "    GIT_SSH_COMMAND='ssh -i /path/to/key' $0"
            echo "Or build from a checkout you already have:"
            echo "    WARP_SRC=/path/to/warp $0"
            exit 1
        fi
        echo "Building WarpTools from $(git -c safe.directory='*' -C "$warp_clone" log -1 --format='%h %s')"
        # The clone is already at the requested ref.
        WARP_REF=
        findproject "$warp_clone" "/src/warp"
    fi
    warp_src="$foundat"
fi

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

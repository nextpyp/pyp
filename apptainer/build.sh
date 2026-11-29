#!/bin/bash
# Build the pyp container from pyp.def: system packages, compilers, the programs pyp runs,
# their conda and pixi environments, and a copy of pyp's code. Hours.
# A release builds it only when what it is built from changed. pyp's code changes far more
# often and ships beside the image instead (bundle.sh).
#
# Usage: build.sh [--sif FILE]
# Run it from the pyp checkout to build: the definition file copies its files.
#
#   --sif FILE  the image (default $PYP_SIF, else /scratch/pyp.sif)
# The image is written beside its name as FILE.new and renamed when the build
# succeeds, so a failed build leaves the image there was.
#
# Run as root (sudo) or as a user: without root the build runs with --fakeroot. Without
# subordinate ids (/etc/subuid) that means the fakeroot program, under which the pixi
# environments do not build reliably.
#
# Environment:
#   INTEL_ROOT  Intel classic compiler install (required)
#   WARP_SRC, WARP_REF  where WarpTools comes from (see build below)
#   PYP_BUILD_MIN_FREE_GB  free space the build needs in the temporary folder and beside
#                    the image, each. The default is computed from the image there is:
#                    unpacked, it takes about 3 times its size (200 GB without one).
#   PYP_BUILD_CACHE  folder that keeps the pip, conda and pixi downloads between builds
#                    (default /scratch/pyp-build-cache-<account>; set it empty to
#                    download everything again). Deleting it is always safe.
#   PYP_SIF_COMP     compression of the image: gzip (default) or zstd. zstd builds and
#                    starts faster, but needs a kernel or squashfuse that reads it on every
#                    machine that runs the image.
set -o pipefail

usage() {
    sed -n '2,/^set -o pipefail/{/^set /d;s/^# \{0,1\}//;p}' "$0"
}

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
pyp_sif=${PYP_SIF:-/scratch/pyp.sif}
while [ $# -gt 0 ]; do
    case "$1" in
        --sif) pyp_sif=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1"; usage; exit 2 ;;
    esac
done

export CURRENT_DIR=$(pwd)

export APPTAINER_TMPDIR=/scratch/scratch
# /scratch/tmp belongs to root, from builds run with sudo. Without root, use a
# folder of this account, and build with --fakeroot.
fakeroot=()
if [ "$(id -u)" = 0 ]; then
    export TMPDIR=/scratch/tmp
else
    export TMPDIR=/scratch/scratch/tmp
    fakeroot=(--fakeroot)
fi
mkdir -p "$APPTAINER_TMPDIR" "$TMPDIR" || exit 1

# Every line of the build log starts with the time, so the log shows how long each step took.
stamp() {
    while IFS= read -r line; do
        printf '%(%H:%M:%S)T %s\n' -1 "$line"
    done
}

# The build unpacks the whole image in the temporary folder and writes the compressed image
# beside its name: stop before it starts rather than hours in. Unpacked, the image is about
# 3 times its compressed size (168.7 GB for 57.6 GB in November 2026).
check_space() { # image, folder...
    local image=$1 need dir free
    shift
    if [ -n "${PYP_BUILD_MIN_FREE_GB:-}" ]; then
        need=$PYP_BUILD_MIN_FREE_GB
    elif [ -s "$image" ]; then
        need=$(( $(stat -c %s "$image") * 3 / 1073741824 + 10 ))
    else
        need=200
    fi
    for dir in "$@"; do
        free=$(df -P -k "$dir" | awk 'NR == 2 { print int($4 / 1048576) }')
        if [ "$free" -lt "$need" ]; then
            echo "ERROR: ${dir} has ${free} GB free; the build needs about ${need} GB (PYP_BUILD_MIN_FREE_GB)"
            exit 1
        fi
    done
}

foundat=
findproject() { # source, mount point; binds is the array to add the mount to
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
                binds+=(--bind "$1:$2")
                foundat="$2"
            else
                echo "ERROR: no folder found at: $1"
                exit 1
            fi
            ;;
    esac
}

# mksquashfs options for a compression. gzip is apptainer's default, at level 9.
compression() { # gzip|zstd
    case "$1" in
        gzip) ;;
        zstd) printf '%s\n' --mksquashfs-args "-comp zstd -Xcompression-level 3" ;;
        *) echo "ERROR: unknown compression: $1 (gzip or zstd)" >&2; return 1 ;;
    esac
}

# Build one image: definition file, output, then apptainer build options.
build_image() { # def, out, options...
    local def=$1 out=$2 rc
    shift 2
    check_space "$out" "$APPTAINER_TMPDIR" "$(dirname "$out")"
    echo "Building ${out} from ${def}"
    rm -f "${out}.new"
    apptainer build \
        --force \
        "${fakeroot[@]}" \
        "$@" \
        -B /scratch:/tmp -B ~/.ssh/:/root \
        "${out}.new" \
        "$def" 2>&1 | stamp
    rc=$?
    if [ "$rc" != 0 ] || [ ! -s "${out}.new" ]; then
        echo "ERROR: building ${out} failed"
        rm -f "${out}.new"
        exit 1
    fi
    mv -f "${out}.new" "$out" || exit 1
    echo "Built ${out}"
}

build() {
    local binds=() warp_src=prebuilt warp_clone= git_cryoluge git_csp2 git_mojit
    # WarpTools is compiled inside the image from the nextPYP fork of Warp.
    #   WARP_SRC  A git URL, a local checkout, or "prebuilt" to install the warp
    #             conda package instead of compiling.
    #   WARP_REF  Branch or tag to build. The default is main for a URL and the
    #             checked-out commit for a local checkout.
    # A URL is cloned here, on the host, and the clone is mounted into the build.
    # The fork is private and the image has no credentials for it, which is also
    # why the default is the SSH address. A local checkout is cloned again inside
    # the image, so changes that are not committed are left out.
    WARP_SRC=${WARP_SRC:-git@gitlab.cs.duke.edu:nextpyp/warp.git}
    if [ "$WARP_SRC" != prebuilt ]; then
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
            echo "Building WarpTools from $(git -c safe.directory='*' -C "$warp_clone" log -1 --format='%H %s')"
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
    local intel_vars_rel=compilers_and_libraries/linux/bin/compilervars.sh
    if [ -z "${INTEL_ROOT:-}" ]; then
        echo "ERROR: set INTEL_ROOT to the Intel classic compiler install."
        echo "It must contain ${intel_vars_rel}"
        exit 1
    fi
    local intel_root=${INTEL_ROOT%/}
    if [ ! -f "${intel_root}/${intel_vars_rel}" ]; then
        echo "ERROR: ${intel_root}/${intel_vars_rel} does not exist."
        exit 1
    fi
    local prod_dir container_intel
    prod_dir=$(sed -n 's/^PROD_DIR="\([^"]*\)".*/\1/p' "${intel_root}/${intel_vars_rel}")
    container_intel=${prod_dir%%/compilers_and_libraries*}
    if [ -z "$container_intel" ] || [ "$container_intel" = "$prod_dir" ]; then
        echo "ERROR: could not read the install prefix from ${intel_root}/${intel_vars_rel}"
        exit 1
    fi
    echo "Using Intel compiler at ${intel_root}"
    echo "Mounting it in the container at ${container_intel}"
    binds+=(--bind "${intel_root}:${container_intel}:ro")

    # One cache per account: files root writes there could not be replaced by a
    # build without root, and the other way around.
    local cache=${PYP_BUILD_CACHE-/scratch/pyp-build-cache-$(id -un)} build_cache=none
    if [ -n "$cache" ]; then
        mkdir -p "$cache" || exit 1
        binds+=(--bind "${cache}:/var/cache/pyp-build")
        build_cache=/var/cache/pyp-build
        echo "Keeping downloads in ${cache}"
    fi

    # TODO: replace these with git URLs
    findproject "${CURRENT_DIR}/../cryoluge" "/src/cryoluge"
    git_cryoluge="$foundat"
    findproject "${CURRENT_DIR}/../csp2" "/src/csp2"
    git_csp2="$foundat"
    findproject "${CURRENT_DIR}/../mojit" "/src/mojit"
    git_mojit="$foundat"

    local comp
    compression "${PYP_SIF_COMP:-gzip}" > /dev/null || exit 1
    mapfile -t comp < <(compression "${PYP_SIF_COMP:-gzip}")
    build_image "${here}/pyp.def" "$pyp_sif" \
        "${comp[@]}" \
        "${binds[@]}" \
        --build-arg build_cache="$build_cache" \
        --build-arg build_dir="$here" \
        --build-arg intel_prefix="$container_intel" \
        --build-arg warp_src="$warp_src" \
        --build-arg warp_ref="${WARP_REF:-}" \
        --build-arg git_cryoluge="$git_cryoluge" \
        --build-arg git_csp2="$git_csp2" \
        --build-arg git_mojit="$git_mojit"

    if [ -n "$warp_clone" ]; then
        rm -rf "$warp_clone"
        trap - EXIT
    fi
}

build

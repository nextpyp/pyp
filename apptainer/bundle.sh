#!/bin/bash
# Make the code bundle of a release: pyp's own code at one commit, to run in a pyp container
# built earlier. Seconds, and no root.
#
# Usage: bundle.sh --image-sha256 HEX [--commit REV] [--out FILE] [--repo DIR]
#   --image-sha256 HEX  sha256 of the pyp.sif the bundle is made for (required). The
#                       installer refuses the bundle with any other image.
#   --commit REV        the commit to pack (default HEAD)
#   --out FILE          the bundle (default pyp-code.tar.gz in the current folder)
#   --repo DIR          the pyp checkout (default the one this script is in)
#
# Only what git tracks at that commit goes in, so edits that are not committed never ship.
# The bundle unpacks to one folder, pyp-code/:
#   BUNDLE         version, commit and image, one "key = value" per line
#   src/ bin/ config/ nextpyp.toml
# At run time each of those is bound read-only over the same path under /opt/pyp. The
# image's /opt/pyp/external, with the programs and models pyp runs, stays as it is.
#
# The same commit and image always give the same file: the archive has the commit's
# time on every file and gzip stores no name or time.
set -euo pipefail

usage() {
    sed -n '2,/^set -euo pipefail/{/^set /d;s/^# \{0,1\}//;p}' "$0"
}

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/.." && pwd)
commit=HEAD
out=pyp-code.tar.gz
image_sha256=
while [ $# -gt 0 ]; do
    case "$1" in
        --image-sha256) image_sha256=$2; shift 2 ;;
        --commit) commit=$2; shift 2 ;;
        --out) out=$2; shift 2 ;;
        --repo) repo=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if ! [[ "$image_sha256" =~ ^[0-9a-f]{64}$ ]]; then
    echo "ERROR: --image-sha256 needs the 64 hex digits of the image's sha256" >&2
    exit 2
fi

git=(git -c safe.directory='*' -C "$repo")
rev=$("${git[@]}" rev-parse --verify --quiet "${commit}^{commit}") || {
    echo "ERROR: no commit ${commit} in ${repo}" >&2
    exit 1
}

# The parts of pyp that are bound over the image. Each must exist at that commit.
parts=(src bin config nextpyp.toml)
for part in "${parts[@]}"; do
    if ! "${git[@]}" cat-file -e "${rev}:${part}" 2>/dev/null; then
        echo "ERROR: ${part} is not in commit ${rev}" >&2
        exit 1
    fi
done

version=$("${git[@]}" show "${rev}:nextpyp.toml" | sed -n 's/^version *= *"\([^"]*\)".*/\1/p' | head -n 1)
if [ -z "$version" ]; then
    echo "ERROR: no version in nextpyp.toml at ${rev}" >&2
    exit 1
fi
when=$("${git[@]}" log -1 --format=%ct "$rev")

work=$(mktemp -d "${TMPDIR:-/tmp}/pyp-bundle.XXXXXX")
trap 'rm -rf "$work"' EXIT

"${git[@]}" archive --format=tar --prefix=pyp-code/ -o "$work/code.tar" "$rev" "${parts[@]}"

mkdir -p "$work/add/pyp-code"
cat > "$work/add/pyp-code/BUNDLE" <<EOF
format = 1
version = ${version}
commit = ${rev}
image_sha256 = ${image_sha256}
EOF
tar -C "$work/add" --owner=0 --group=0 --numeric-owner --mtime="@${when}" \
    -rf "$work/code.tar" pyp-code/BUNDLE

gzip -n -9 < "$work/code.tar" > "$work/code.tar.gz"
mv -f "$work/code.tar.gz" "$out"
echo "Made ${out}: pyp ${version} at ${rev:0:12}, for image ${image_sha256:0:12}"

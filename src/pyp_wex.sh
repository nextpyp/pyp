#!/bin/bash
# Wrapper to export particles to Relion STAR via Warp ts_export_particles

# find pyp in the current directory of this script
# or the directory of symlink to this script, if executing through a symlink
pyp=`dirname "$0"`/pyp

warptools_export_particles=warptools_export_particles $pyp "$@"

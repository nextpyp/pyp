#!/bin/bash
# Wrapper to run Warp/M M-core refinement

# find pyp in the current directory of this script
# or the directory of symlink to this script, if executing through a symlink
pyp=`dirname "$0"`/pyp

warptools_refine=warptools_refine $pyp "$@"

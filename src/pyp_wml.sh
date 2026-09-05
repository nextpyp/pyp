#!/bin/bash
# Wrapper to prepare Warp/M M-core inputs and submit the refinement job

# find pyp in the current directory of this script
# or the directory of symlink to this script, if executing through a symlink
pyp=`dirname "$0"`/pyp

warptools_mcore_launch=warptools_mcore_launch $pyp "$@"

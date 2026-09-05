#!/bin/bash
# Wrapper to run Relion tomography initial refinement (de novo + Refine3D)

# find pyp in the current directory of this script
# or the directory of symlink to this script, if executing through a symlink
pyp=`dirname "$0"`/pyp

relion_initial_refine=relion_initial_refine $pyp "$@"

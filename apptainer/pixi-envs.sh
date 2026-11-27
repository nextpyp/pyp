#!/usr/bin/env bash
set -euo pipefail

# install fulltilt
FULLTILT=/opt/pyp/external/fulltilt
mkdir -p $FULLTILT
cd $FULLTILT
pixi init --import ./environment.yaml
pixi add --pypi "fulltilt @ file:///opt/pyp/external/fulltilt"
export CUDA_HOME=${FULLTILT}/.pixi/envs/default
export PATH="${CUDA_HOME}/bin:${PATH}"
export TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0+PTX"
pip install -e . --no-build-isolation
./prepare_e2e_test.sh
pixi remove cuda-nvcc cuda-cudart-dev cuda-libraries-dev cuda-cccl || true

# install milopyp
MILOPYP=/opt/pixi/milopyp
mkdir -p $MILOPYP
cd $MILOPYP
pixi init --format pyproject
pixi add python=3.11.14 cuda-version=12.8
pixi add \
	colored-traceback==0.3.0 \
	overrides==7.7.0 \
	imagesize==1.4.1
pixi add --pypi \
	h5py==3.15.1 \
	hdbscan==0.8.40 \
	torch==2.9.0 \
	torchvision==0.24.0 \
	setuptools==82.0.0
# install dependencies from requirements.txt (ignoring commented out lines)
pixi add --pypi $(awk 'NF && $1 !~ /^#/{print $1}' /opt/pyp/external/cet_pick/requirements.txt | paste -sd' ' -)

# install prismpyp
PRISMPYP=/opt/pixi/prismpyp
mkdir -p $PRISMPYP
cd $PRISMPYP
pixi init --format pyproject
pixi add python=3.11.14 cuda-version=12.8
pixi add --pypi \
	torch==2.9.0 \
	torchvision==0.24.0
# install dependencies from requirements.txt (ignoring commented out lines)
pixi add --pypi $(awk 'NF && $1 !~ /^#/{print $1}' /opt/pyp/external/prismpyp/requirements.txt | paste -sd' ' -)
rm -rf .git/

# Install topaz from source
cd /opt/pixi
git clone --branch v0.3.18 https://github.com/tbepler/topaz.git
cd topaz
sed -i 's/"dependencies",\? *//g' pyproject.toml
pixi init --format pyproject
pixi install
pixi add python=3.12.12 cuda-version=12.8
pixi add --pypi \
	h5py==3.15.1 \
	tqdm==4.67.3 \
	torch==2.10.0 \
	torchvision==0.25.0 \
	torchaudio==2.10.0 \
	pandas==3.0.1 \
	scipy==1.17.1 \
  scikit-learn==1.8.0
rm -rf .git/

# Install pytom-match-pick
PYTOM=/opt/pixi/pytom
mkdir -p $PYTOM
cd $PYTOM
pixi init --format pyproject
pixi add python=3.12.12 cupy=13.5.1 cuda-version=11.8 matplotlib=3.10.8 seaborn=0.13.2
pixi add --pypi pytom-match-pick==0.8.0

# Install tomoDRGN
TOMODRGN=/opt/pyp/external/tomodrgn
cd $TOMODRGN
pixi init --format pyproject
pixi add python=3.10.19
pixi add --pypi \
	torch==2.10.0 \
	pandas==2.3.3 \
	seaborn==0.13.2 \
	scikit-learn==1.7.2 \
	umap-learn==0.5.11 \
	notebook==7.5.4 \
	ipyvolume==0.6.3 \
	pythreejs==2.4.2 \
	ipython_genutils==0.2.0 \
	numpy==1.26.4
pixi install
rm -rf .git/

# Install cryoCARE
CRYOCARE=/opt/pixi/cryocare
mkdir -p $CRYOCARE
cd $CRYOCARE
pixi init
pixi add python=3.8 cudnn=8.0 tensorflow=2.6
pixi add --pypi tifffile==2019.7.26 cryoCARE==0.3.0

# Install cryoDRGN
CRYODRGN=/opt/pixi/cryodrgn
mkdir -p $CRYODRGN
cd $CRYODRGN
pixi init
pixi add python=3.9
pixi add --pypi cryodrgn==3.4.4
sed -i 's/.png/.svgz/g' /opt/pixi/cryodrgn/.pixi/envs/default/lib/python3.9/site-packages/cryodrgn/commands/analyze.py

# Install membrain-seg
MEMBRAIN=/opt/pixi/membrain
mkdir -p $MEMBRAIN
cd $MEMBRAIN
pixi init
pixi add python=3.9
pixi add --pypi membrain-seg==0.0.10

# Install tardis
TARDIS=/opt/pixi/tardis
mkdir -p $TARDIS
cd $TARDIS
pixi init
pixi add python=3.11
pixi add --pypi torch==2.10.0 
pixi add --pypi tardis-em==0.3.19

# Install IsoNet
ISONET=/opt/pixi/IsoNet
cd /opt/pixi
git clone --depth=1 https://github.com/IsoNet-cryoET/IsoNet.git
cd $ISONET
pixi init
pixi add python=3.9.23 cudatoolkit=11.2.2 cudnn=8.1.0.77
cat << EOF >> pixi.toml
[pypi-options]
extra-index-urls = ["https://pypi.nvidia.com/"]
EOF
pixi add --pypi tensorflow==2.10.0 nvidia-tensorrt==8.4.3.1 numpy==1.23.4
pixi add --pypi mrcfile==1.5.4 scipy==1.13.1 fire==0.7.1 tqdm==4.67.3 PyQt5==5.15.11 scikit-image==0.24.0
rm -rf .git

# Install IsoNet2
# One source checkout, two pixi environments selected at runtime from the GPU:
#   /opt/pixi/IsoNet2        sm_80 and newer, including Blackwell (CUDA 12.8 wheels)
#   /opt/pixi/IsoNet2-volta  below sm_80 (pytorch 2.1.1, CUDA 12.1). cuDNN 9.11+ dropped sm_70.
cd /opt/pixi
# Pin to IsoNet-2.1.0 (0311dd1), the release that was HEAD when this was locked.
git clone --depth=1 --branch IsoNet-2.1.0 https://github.com/IsoNet-cryoET/IsoNet2.git
cd IsoNet2
rm -rf .git

prepare_isonet2_yml() {
	cp /opt/pixi/IsoNet2/isonet2_environment.yml "$1/isonet2_environment.pixi.yml"
	# Remove strict pins that conflict with conda-pinned transitive deps under pixi.
	sed -i '/six==/d;/requests==/d;/pytz==/d;/python-dateutil==/d;/pyparsing==/d;/packaging==/d;/markupsafe==/d;/lazy-loader==/d;/kiwisolver==/d;/idna==/d;/fonttools==/d;/contourpy==/d;/charset-normalizer==/d;/certifi==/d' "$1/isonet2_environment.pixi.yml"
}

prepare_isonet2_yml /opt/pixi/IsoNet2
pixi init --import ./isonet2_environment.pixi.yml
# The imported env pins conda pytorch 2.1 + CUDA 12.1. Drop that stack and
# install CUDA 12.8 wheels instead. pixi 0.63 has no `add --index` / `--index-url`
# (`--pypi` is only valid on `pixi add` / `pixi remove`, not `pixi upgrade`).
# cuDNN 9.11+ no longer ships sm_70 kernels, so this stack is for sm_80 and newer.
# Torch 2.10's CUDA 12.8 wheel requires nvidia-cudnn-cu12==9.10.2.21, so a newer
# cuDNN cannot be pinned alongside it.
sed -i \
	-e '/^pytorch = /d' \
	-e '/^pytorch-cuda = /d' \
	-e '/^torchvision = /d' \
	-e '/^torchaudio = /d' \
	pixi.toml
sed -i '/^\[pypi-dependencies\]/a\
torch = { version = ">=2.7.0", index = "https://download.pytorch.org/whl/cu128" }\
torchvision = { version = "*", index = "https://download.pytorch.org/whl/cu128" }\
torchaudio = { version = "*", index = "https://download.pytorch.org/whl/cu128" }
' pixi.toml
pixi add --pypi "IsoNet2 @ file:///opt/pixi/IsoNet2"

# Volta keeps the imported pytorch 2.1.1 + pytorch-cuda 12.1 pins. That cuDNN 8
# build still has an FP16 3D convolution for sm_70.
ISONET2_VOLTA=/opt/pixi/IsoNet2-volta
mkdir -p "$ISONET2_VOLTA"
prepare_isonet2_yml "$ISONET2_VOLTA"
cd "$ISONET2_VOLTA"
pixi init --import ./isonet2_environment.pixi.yml
pixi add --pypi "IsoNet2 @ file:///opt/pixi/IsoNet2"

# Install WarpTools.
# v2.0.0dev38+ needs CUDA 12.9 and .NET 10. pixi 0.63 solves with strict
# channel priority, and nvidia/label/cuda-11.8.0 still publishes cuda-cudart,
# so conda-forge's 12.9.79 build is rejected. The cuda-12.9.0 label only has
# cudart 12.9.37; cuda-12.9.2 has the versions warp pins (cudart 12.9.79,
# nvrtc 12.9.86, cublas 12.9.2.10). PyTorch's cuda129 build is on conda-forge.
# warp depends on "pytorch * cuda129*" with no version, so an unpinned solve
# takes the newest conda-forge build (2.14.1). Keep the 2.13 CUDA 12.9 build.
# %post has no GPU driver. system-requirements lets the solve assume
# CUDA 12.9; CONDA_OVERRIDE_CUDA satisfies the install-time __cuda check.
#
# WARP_SRC picks where the binaries come from (build.sh sets it):
#   prebuilt          the warp conda package (also used when it is unset)
#   folder or URL     compiled here from that git repository. build.sh
#                     clones the nextPYP fork on the host and mounts it at
#                     /src/warp, because the fork is private.
# Either way they land in the same pixi environment, which also carries the
# libraries they load at run time (libtorch, CUDA 12.9, FFTW, libtiff), so
# get_warptools_path() does not need to know which one was used.
WARP=/opt/pixi/warp
WARP_VERSION=2.0.0dev41
WARP_SRC=${WARP_SRC:-prebuilt}
WARP_REF=${WARP_REF:-}
WARP_ENV=$WARP/.pixi/envs/default
mkdir -p $WARP
cd $WARP
if [ "$WARP_SRC" = prebuilt ]; then
	pixi init -c warpem -c nvidia/label/cuda-12.9.2 -c conda-forge
else
	pixi init -c nvidia/label/cuda-12.9.2 -c conda-forge
fi
cat >> pixi.toml << 'EOF'

[system-requirements]
cuda = "12.9"
EOF
CONDA_OVERRIDE_CUDA=12.9 pixi add python=3.11.9
if [ "$WARP_SRC" = prebuilt ]; then
	CONDA_OVERRIDE_CUDA=12.9 pixi add 'pytorch=2.13.0=*cuda129*' warp=$WARP_VERSION
else
	# Same steps as warp's conda-recipe/build.sh. The package lists come from
	# conda-recipe/meta.yaml: WARP_RUN_DEPS stay in the image, WARP_BUILD_DEPS
	# are removed once the binaries exist.
	WARP_RUN_DEPS=(
		'pytorch=2.13.0=*cuda129*' libtiff fontconfig fftw
		cuda-version=12.9 cuda-cudart libcufft libcublas libcurand cuda-nvrtc
	)
	WARP_BUILD_DEPS=(
		'cmake<4' cxx-compiler=1.3 sysroot_linux-64=2.28 dotnet=10.0 cuda-nvcc=12.9
		cuda-cudart-dev cuda-cudart-static libcufft-dev libcublas-dev libcurand-dev cuda-nvrtc-dev
	)
	CONDA_OVERRIDE_CUDA=12.9 pixi add "${WARP_RUN_DEPS[@]}"
	CONDA_OVERRIDE_CUDA=12.9 pixi add "${WARP_BUILD_DEPS[@]}"

	WARP_BUILD=/build/warp
	rm -rf "$WARP_BUILD"
	mkdir -p "$WARP_BUILD/home"
	# With no WARP_REF this builds the commit the source has checked out.
	# Only committed changes are cloned.
	warp_depth="--depth 1"
	if [ -d "$WARP_SRC" ]; then
		# git ignores --depth for a local path, and warns about it
		warp_depth=
	fi
	# The source belongs to whoever ran build.sh and %post runs as root, so
	# git refuses to read it ("dubious ownership"). `git -c safe.directory`
	# does not help: a clone reads a local source through a second git
	# process that drops -c settings. A config file is passed on, and unlike
	# `git config --global` it does not write into the folder bound at /root.
	printf '[safe]\n\tdirectory = *\n' > "$WARP_BUILD/gitconfig"
	GIT_CONFIG_GLOBAL="$WARP_BUILD/gitconfig" git clone $warp_depth ${WARP_REF:+--branch "$WARP_REF"} "$WARP_SRC" "$WARP_BUILD/src"
	GIT_CONFIG_GLOBAL="$WARP_BUILD/gitconfig" git -C "$WARP_BUILD/src" log -1 --format='Building Warp from %H (%cd)'

	(
		# dotnet and NuGet write under HOME. build.sh binds the host's ~/.ssh
		# to /root, so keep them in the build folder instead.
		export HOME="$WARP_BUILD/home"
		export DOTNET_CLI_HOME="$HOME" NUGET_PACKAGES="$HOME/nuget"
		export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_GENERATE_ASPNET_CERTIFICATE=false
		export CONDA_OVERRIDE_CUDA=12.9
		# dotnet normally leaves its MSBuild nodes and compiler server running
		# for several minutes. They outlive %post on the build host, keep the
		# deleted build tree open, and a rebuild that connects to them through
		# /tmp fails with CS2001. Compile in-process and keep temp files here.
		export MSBUILDDISABLENODEREUSE=1 UseSharedCompilation=false DOTNET_CLI_USE_MSBUILD_SERVER=0
		export TMPDIR="$WARP_BUILD/tmp"
		mkdir -p "$TMPDIR"
		# Still set to the fulltilt environment from the top of this script.
		unset CUDA_HOME TORCH_CUDA_ARCH_LIST
		# The compiler, CUDA and dotnet packages are configured by their
		# activation scripts (CC, CXX, CMAKE_ARGS, DOTNET_ROOT), which are not
		# written for set -eu.
		warp_activate=$(pixi shell-hook --manifest-path "$WARP/pixi.toml")
		set +eu
		eval "$warp_activate"
		set -eu
		cd "$WARP_BUILD/src"
		./scripts/build-native-unix.sh -j "$(nproc)"
		./scripts/publish-unix.sh
		dotnet build-server shutdown > /dev/null 2>&1 || true
	)

	# Remove the toolchain before copying the binaries in, so that pixi only
	# ever touches files it installed itself.
	cd $WARP
	CONDA_OVERRIDE_CUDA=12.9 pixi remove "${WARP_BUILD_DEPS[@]%%[<=]*}"

	WARP_PUBLISH=$WARP_BUILD/src/Release/linux-x64/publish
	mkdir -p "$WARP_ENV/bin" "$WARP_ENV/lib"
	cp "$WARP_PUBLISH"/{EstimateWeights,Frankenmap,MCore,MTools,MrcConverter,Noise2Half,Noise2Map,Noise2Mic,Noise2Tomo,WarpTools,WarpWorker,WarpWorker2} "$WARP_ENV/bin/"
	cp "$WARP_PUBLISH"/*.pdb "$WARP_PUBLISH"/*.config "$WARP_ENV/bin/"
	cp "$WARP_PUBLISH"/{libLibTorchSharp.so,libNativeAcceleration.so,libSkiaSharp.so} "$WARP_ENV/lib/"
	rm -rf "$WARP_BUILD"
fi
# Start the tools the way get_warptools_path() does. A missing library here
# would otherwise only show up when a Warp/M block runs. Only for binaries
# compiled here: the prebuilt package was never checked this way.
if [ "$WARP_SRC" != prebuilt ]; then
(
	export HOME=$(mktemp -d)
	export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$WARP_ENV/lib"
	for lib in libNativeAcceleration.so libLibTorchSharp.so; do
		if ldd "$WARP_ENV/lib/$lib" | grep 'not found'; then
			echo "ERROR: $lib has unresolved libraries"
			exit 1
		fi
	done
	for tool in WarpTools MTools MCore; do
		"$WARP_ENV/bin/$tool" --help > /dev/null
	done
	rm -rf "$HOME"
)
fi

# Install miss-alignment (Warp-ecosystem tilt-series alignment refinement).
# Requires CUDA 12.9, torch 2.8, and torch-projectors from the warpem index.
# Pretrained weights are baked under /opt as a read-only seed; jobs stage them
# into $PYP_SCRATCH/miss-alignment at runtime.
MISSALIGN=/opt/pixi/miss-alignment
mkdir -p "$MISSALIGN"
cd "$MISSALIGN"
pixi init -c nvidia/label/cuda-12.9.2 -c conda-forge
cat >> pixi.toml << 'EOF'

[system-requirements]
cuda = "12.9"
EOF
# Conda python has no pip; install it before the PyPI packages that need a
# custom torch-projectors index (not available as a plain pixi --pypi add).
CONDA_OVERRIDE_CUDA=12.9 pixi add python=3.12 cuda-toolkit=12.9 pip
MISS_ENV="$MISSALIGN/.pixi/envs/default"
export PATH="$MISS_ENV/bin:$PATH"
export LD_LIBRARY_PATH="$MISS_ENV/lib:${LD_LIBRARY_PATH:-}"
"$MISS_ENV/bin/python" -m pip install --upgrade pip
"$MISS_ENV/bin/python" -m pip install torch==2.8.0
"$MISS_ENV/bin/python" -m pip install torch-projectors --index-url https://warpem.github.io/torch-projectors/cu129/simple/
"$MISS_ENV/bin/python" -m pip install 'miss-alignment==0.2.0'
# Bake easymode pretrained checkpoints into the image as a read-only seed.
# Runtime staging uses $PYP_SCRATCH/miss-alignment (see missalign_tools /
# get_missalign_path); do not export MISS_ALIGNMENT_CACHE_DIR to /opt here.
MISSALIGN_BAKED=/opt/pyp/cache/miss-alignment
mkdir -p "$MISSALIGN_BAKED"
MISSALIGN_PRETRAINED_URL="https://huggingface.co/mgflast/easymode-v2/resolve/main/missalignment/easymode_missalignment.zip"
MISSALIGN_PRETRAINED_ZIP="$MISSALIGN_BAKED/easymode_missalignment.zip"
if [ ! -f "$MISSALIGN_BAKED/easymode_missalignment/iter1/model.ckpt" ]; then
	curl -fsSL -o "$MISSALIGN_PRETRAINED_ZIP" "$MISSALIGN_PRETRAINED_URL" \
		&& unzip -qo "$MISSALIGN_PRETRAINED_ZIP" -d "$MISSALIGN_BAKED" \
		&& rm -f "$MISSALIGN_PRETRAINED_ZIP" \
		|| echo "WARNING: could not bake pretrained miss-alignment models (offline?)"
fi

# Install easymode (pretrained general networks for cryo-ET denoising, segmentation and picking).
# Source is cloned at a pinned release; the pixi project lives next to it so pixi does not
# pick up easymode's own pyproject.toml. TensorFlow 2.15 ships its own CUDA/cuDNN wheels.
# Models are not downloaded here: they are copied into /opt/pyp/external/models/easymode by %files
# in pyp.def, together with the other pre-trained models (see src/pyp/detect/easymode.py).
# To refresh or add models in that folder (requires internet access), point easymode at it and run e.g.:
#   mkdir -p ~/easymode && echo '{"MODEL_DIRECTORY": "/nfs/bartesaghilab/ab690/nextpyp/models/easymode"}' > ~/easymode/settings.txt
#   easymode download membrane ribosome microtubule actin intermediate_filament tric vault proteasome npc \
#     atp_synthase mitochondrion nuclear_envelope lipid_droplet void ice_particle n2n_direct ddw_direct iso_direct
#   easymode download ribosome microtubule tric --version sv2-3d   # alternative versions in the Model version menu
EASYMODE=/opt/pixi/easymode
EASYMODE_VERSION=v1.2.6
mkdir -p $EASYMODE
cd $EASYMODE
git clone --depth 1 --branch $EASYMODE_VERSION https://github.com/mgflast/easymode.git src
rm -rf src/.git
pixi init
pixi add python=3.10
pixi add --pypi "tensorflow[and-cuda]==2.15.1" "protobuf==3.20.3" "easymode @ file://$EASYMODE/src"
EASYMODE_ENV=$EASYMODE/.pixi/envs/default
# headless sanity checks (Ais imports glfw/OpenGL at module level)
"$EASYMODE_ENV/bin/easymode" --help > /dev/null
"$EASYMODE_ENV/bin/ais" pick -h > /dev/null

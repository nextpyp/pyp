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
WARP=/opt/pixi/warp
mkdir -p $WARP
cd $WARP
pixi init -c warpem -c nvidia/label/cuda-12.9.2 -c conda-forge
cat >> pixi.toml << 'EOF'

[system-requirements]
cuda = "12.9"
EOF
CONDA_OVERRIDE_CUDA=12.9 pixi add python=3.11.9
CONDA_OVERRIDE_CUDA=12.9 pixi add 'pytorch=2.13.0=*cuda129*' warp=2.0.0dev41

# Install miss-alignment (Warp-ecosystem tilt-series alignment refinement).
# Requires CUDA 12.9, torch 2.8, and torch-projectors from the warpem index.
# Pretrained models are cached under MISS_ALIGNMENT_CACHE_DIR for offline nodes.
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
mkdir -p /opt/pyp/cache/miss-alignment
export MISS_ALIGNMENT_CACHE_DIR=/opt/pyp/cache/miss-alignment
# 0.2.0 has no download-models command; bake easymode pretrained checkpoints for infer.
# Layout: $MISS_ALIGNMENT_CACHE_DIR/easymode_missalignment/iter{1..8}/model.ckpt
MISSALIGN_PRETRAINED_URL="https://huggingface.co/mgflast/easymode-v2/resolve/main/missalignment/easymode_missalignment.zip"
MISSALIGN_PRETRAINED_ZIP="$MISS_ALIGNMENT_CACHE_DIR/easymode_missalignment.zip"
if [ ! -f "$MISS_ALIGNMENT_CACHE_DIR/easymode_missalignment/iter1/model.ckpt" ]; then
	curl -fsSL -o "$MISSALIGN_PRETRAINED_ZIP" "$MISSALIGN_PRETRAINED_URL" \
		&& unzip -qo "$MISSALIGN_PRETRAINED_ZIP" -d "$MISS_ALIGNMENT_CACHE_DIR" \
		&& rm -f "$MISSALIGN_PRETRAINED_ZIP" \
		|| echo "WARNING: could not cache pretrained miss-alignment models (offline?)"
fi
echo "export MISS_ALIGNMENT_CACHE_DIR=/opt/pyp/cache/miss-alignment" >> "${APPTAINER_ENVIRONMENT:-/dev/null}" || true

# Install easymode (pretrained general networks for cryo-ET denoising, segmentation and picking).
# Source is cloned at a pinned release; the pixi project lives next to it so pixi does not
# pick up easymode's own pyproject.toml. TensorFlow 2.15 ships its own CUDA/cuDNN wheels.
# Models are baked into /opt/pyp/cache/easymode so jobs run offline (see src/pyp/detect/easymode.py).
EASYMODE=/opt/pixi/easymode
EASYMODE_VERSION=v1.2.6
EASYMODE_MODELS=/opt/pyp/cache/easymode
# default version of each feature exposed in the UI (config/pyp_config.toml), plus the denoisers
EASYMODE_FEATURES=(
	membrane ribosome microtubule actin intermediate_filament tric vault proteasome npc
	atp_synthase mitochondrion nuclear_envelope lipid_droplet void ice_particle
	n2n_direct ddw_direct iso_direct
)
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
# bake models: easymode reads its cache location from $HOME/easymode/settings.txt
mkdir -p $EASYMODE_MODELS
EASYMODE_HOME=$(mktemp -d)
mkdir -p $EASYMODE_HOME/easymode
echo "{\"MODEL_DIRECTORY\": \"$EASYMODE_MODELS\"}" > $EASYMODE_HOME/easymode/settings.txt
HOME=$EASYMODE_HOME "$EASYMODE_ENV/bin/easymode" download "${EASYMODE_FEATURES[@]}"
rm -rf $EASYMODE_HOME $EASYMODE_MODELS/.cache
chmod -R a+rX $EASYMODE_MODELS

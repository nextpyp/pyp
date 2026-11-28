#!/usr/bin/env bash
set -euo pipefail

# make in/out folders we can mount to
mkdir /var/batch
mkdir /var/data
mkdir /var/users
mkdir /var/out
mkdir /var/scratch

# load external packages
cd /opt/pyp/external
git clone https://github.com/nextpyp/spr_pick.git --depth 1
rm -rf spr_pick/.git
# git clone https://github.com/nextpyp/cet_pick.git --depth 1
# rm -rf cet_pick/.git
git clone https://github.com/nextpyp/postprocessing.git --depth 1
rm -rf postprocessing/.git
cd -

apt-get -y install software-properties-common

# install IMOD (legacy version without 16-bit support)
IMOD_FILE=imod_4.11.24_RHEL7-64_CUDA8.0.sh
wget --no-check-certificate https://bio3d.colorado.edu/imod/AMD64-RHEL5/${IMOD_FILE}
sh ${IMOD_FILE} -yes -skip -name IMOD -dir /opt -name IMOD_4.11.24
rm -rf ${IMOD_FILE}

# Newer version of IMOD with 16-bit support
IMOD_FILE=imod_5.1.0_RHEL8-64_CUDA12.0.sh
wget --no-check-certificate https://bio3d.colorado.edu/imod/AMD64-RHEL5/${IMOD_FILE}
sh ${IMOD_FILE} -yes -skip -name IMOD -dir /opt
rm -rf ${IMOD_FILE}

# install CUDA-12.8
CUDA_HOME=/usr/local/cuda-12.8
wget https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i cuda-keyring_1.1-1_all.deb
apt-get update
apt-get -y install cuda-toolkit-12-8
# The toolkit lands in cuda-12.8. Relion's FindCUDAToolkit looks for /usr/local/cuda
# and does not read CUDA_HOME.
ln -sfn "${CUDA_HOME}" /usr/local/cuda

apt-get -y install cudnn9-cuda-12
apt-get -y install libcu++-dev

# add symlink to cuda library needed by MotionCor3 and AreTomo
ln -s /usr/local/cuda-12.8/targets/x86_64-linux/lib/stubs/libcuda.so /usr/local/cuda-12.8/targets/x86_64-linux/lib/stubs/libcuda.so.1

# build AreTomo2
cd /opt/pyp/external/AreTomo2
rm -rf .git/
make exe -f makefile11 CUDAHOME=${CUDA_HOME} CUDALIB=/usr/local/cuda-12.8/targets/x86_64-linux/lib/stubs -j "$(nproc)"
find . ! -name "AreTomo2" -type f -exec rm -f {} \;
cd -

# build AreTomo3
cd /opt/pyp/external/AreTomo3
rm -rf .git/
make exe -f makefile11 CUDAHOME=${CUDA_HOME} CUDALIB=/usr/local/cuda-12.8/targets/x86_64-linux/lib/stubs -j "$(nproc)"
find . ! -name "AreTomo3" -type f -exec rm -f {} \;
cd -

# build MotionCor3
cd /opt/pyp/external/MotionCor3
rm -rf .git/
make exe -f makefile11 CUDAHOME=${CUDA_HOME} CUDALIB=/usr/local/cuda-12.8/targets/x86_64-linux/lib/stubs -j "$(nproc)"
find . ! -name "MotionCor3" -type f -exec rm -f {} \;
cd -


# Download and unpack MPICH source
wget http://www.mpich.org/static/downloads/3.2.1/mpich-3.2.1.tar.gz
tar -xzf mpich-3.2.1.tar.gz

# Configure, build, and install MPICH
# Choose an installation directory, e.g., /opt/mpich-3.2.1
cd mpich-3.2.1
./configure --prefix=/opt/mpich-3.2.1 --disable-fortran --without-slurm
make -j "$(nproc)"
make install

# Clean up installation files to reduce image size
cd ..
rm mpich-3.2.1.tar.gz
rm -rf mpich-3.2.1

cd /opt
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p "/opt/miniforge3"
rm -f /opt/Miniforge3-Linux-x86_64.sh
export PATH="/opt/miniforge3/bin:$PATH"

# Two Relion 5.1 installs. CUDA and ALTCPU cannot be combined in one binary.
#   /opt/relion-gpu  CUDA, used when the Compute-tab GPU option is on
#   /opt/relion-cpu  Intel classic compiler + ALTCPU + MKL, used when it is off
#
# The classic compiler is bind-mounted only while this script runs. The CPU
# build links oneAPI MKL, which stays in the image. The compiler tree does not.
RELION_SRC=/opt/relion
RELION_PYTHON=/opt/miniforge3/envs/relion-5.1/bin/python
RELION_TORCH=/opt/miniforge3/envs/relion-5.1/lib/python3.10/site-packages/torch
# Host Intel classic compiler. build.sh bind-mounts INTEL_ROOT at the prefix
# recorded in compilervars.sh and passes that path as INTEL_VARS.
INTEL_VARS=${INTEL_VARS:?Set INTEL_VARS to compilervars.sh inside the image}
# Use -mavx2/-mfma, not -xCORE-AVX2 / -xCOMMON-AVX512. Intel's -x* options
# embed a GenuineIntel CPU check that aborts on AMD even when the chip has
# the same SIMD instructions ("Please verify that both the operating system
# and the processor support Intel(R) ... AVX2"). Override with RELION_CPU_SIMD
# when iterating via build_relion.sh / build-relion-test.sh.
# icc 19.1 defines __GNUC__ as 11, and current glibc headers then use
# __attribute__((malloc(free, 1))), which this compiler rejects. FindOpenMP
# fails on that parse error. Reporting GCC 10 keeps the older header syntax.
# GCC 12's libstdc++ writes "using type = unsigned __int128", which icc 19.1
# cannot parse. Point both compilers at the GCC 11 headers instead.
RELION_CPU_SIMD="${RELION_CPU_SIMD:--O3 -ip -g -mavx2 -mfma -restrict -D__GNUC__=10 -D__GNUC_MINOR__=2 -gcc-name=gcc-11 -gxx-name=g++-11}"

cd "$RELION_SRC"
conda env create -f environment.yml

# Blush, the class ranker and the amyloid tracer run on the PyTorch in a conda
# env, not on Relion's CUDA kernels. Relion pins torch +cu128, whose wheels
# cover sm_75..sm_120 but have no sm_70 code, so Blush fails on V100 ("no
# kernel image is available"). The cu126 wheels of the same version cover
# sm_50..sm_90. No single wheel covers both Volta and Blackwell, so a second,
# smaller env carries cu126 torch with only what those three tools import.
# relion_torch_python picks the env per node at run time. Relion does not link
# libtorch, so the CUDA 12.8 toolkit build is unaffected. Both envs read the
# weights from RELION_TORCH (TORCH_HOME in the wrappers), so they are stored once.
RELION_LEGACY_ENV=relion-5.1-cu126
RELION_LEGACY_PYTHON=/opt/miniforge3/envs/${RELION_LEGACY_ENV}/bin/python
relion_torch_version=$(grep -oE 'torch==[0-9.]+' environment.yml | head -1)
if [ -z "$relion_torch_version" ]; then
	echo "ERROR: could not read the torch pin from ${RELION_SRC}/environment.yml"
	exit 1
fi
# Versions match Relion's environment.yml. pandas and scikit-image come in
# through starfile and skan.
relion_legacy_yml=$(mktemp /tmp/relion-cu126.XXXXXX.yml)
cat > "$relion_legacy_yml" << EOF
name: ${RELION_LEGACY_ENV}
channels:
  - conda-forge
dependencies:
  - pip
  - python=3.10
  - setuptools=59.5.0
  - pip:
      - --extra-index-url https://download.pytorch.org/whl/cu126
      - ${relion_torch_version}+cu126
      - tqdm==4.65.0
      - mrcfile==1.4.3
      - starfile>=0.5.6
      - loguru==0.7.0
      - scikit-learn==1.3.0
      - matplotlib==3.7.2
      - pydantic==1.10.18
      - typer==0.9.0
      - click<8.2.0
      - numpy==1.26.1
      - scipy==1.11.2
      - skan==0.12.2
      - opencv-python-headless==4.10.0.84
      - git+https://github.com/3dem/relion-classranker
      - git+https://github.com/3dem/relion-blush
EOF
conda env create -f "$relion_legacy_yml"
rm -f "$relion_legacy_yml"

# torch.cuda.get_arch_list() returns [] when is_available() is False, which is
# always the case in the build (no driver, no GPU). _cuda_getArchFlags() reads
# the list compiled into the wheel directly. A CPU-only wheel has no such
# function and torch.version.cuda is None there.
check_torch_arch() {
	local python=$1 arch=$2 arches
	arches=$("$python" -c '
import torch
flags = getattr(torch._C, "_cuda_getArchFlags", lambda: None)()
print("torch", torch.__version__, "cuda", torch.version.cuda, "arches", flags or "")
' 2>&1)
	echo "${python}: ${arches}"
	if ! grep -qw "$arch" <<< "$arches"; then
		echo "ERROR: ${python} torch has no ${arch} kernels"
		"$python" -m pip list 2>/dev/null | grep -iE '^(torch|nvidia-cuda-runtime)'
		exit 1
	fi
}
check_torch_arch "$RELION_PYTHON" sm_120
check_torch_arch "$RELION_LEGACY_PYTHON" sm_70
"$RELION_LEGACY_PYTHON" -c 'import relion_blush, relion_classranker, starfile, mrcfile, skan, cv2, matplotlib, pandas, skimage'

# Prints the Python that Relion's torch wrappers should use on this node.
# RELION_TORCH_ENV=cu126|cu128 forces a choice. Otherwise any visible GPU below
# compute capability 7.5 selects the cu126 env. With no nvidia-smi (CPU jobs
# run without --nv) the default env is used, and torch runs on the CPU there.
cat > /usr/local/bin/relion_torch_python << EOF
#!/bin/bash
default=${RELION_PYTHON}
legacy=${RELION_LEGACY_PYTHON}
EOF
cat >> /usr/local/bin/relion_torch_python << 'EOF'
case "${RELION_TORCH_ENV:-auto}" in
	cu126) echo "$legacy"; exit 0 ;;
	cu128) echo "$default"; exit 0 ;;
esac
use_legacy() {
	[ -x "$legacy" ] || { echo "$default"; exit 0; }
	echo "$legacy"
	exit 0
}
# Slurm with GPU cgroups renumbers both CUDA_VISIBLE_DEVICES and nvidia-smi
# from 0, so plain indices match. UUIDs are matched as given.
visible=",${CUDA_VISIBLE_DEVICES:-},"
is_visible() {
	[ -z "${CUDA_VISIBLE_DEVICES:-}" ] && return 0
	[[ "$visible" == *",$1,"* || "$visible" == *",$2,"* ]]
}
if gpus=$(nvidia-smi --query-gpu=index,uuid,compute_cap --format=csv,noheader 2>/dev/null); then
	while IFS=', ' read -r index uuid cap; do
		is_visible "$index" "$uuid" || continue
		case "$cap" in
			[0-9]*.[0-9]*) ;;
			*) continue ;;
		esac
		major=${cap%%.*}
		minor=${cap#*.}
		if [ "$major" -lt 7 ] || { [ "$major" -eq 7 ] && [ "$minor" -lt 5 ]; }; then
			use_legacy
		fi
	done <<< "$gpus"
# Drivers older than R510 have no compute_cap field. Match Volta by name.
elif gpus=$(nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader 2>/dev/null); then
	while IFS=', ' read -r index uuid name; do
		is_visible "$index" "$uuid" || continue
		case "$name" in
			*V100*|*"TITAN V"*|*GV100*) use_legacy ;;
		esac
	done <<< "$gpus"
fi
echo "$default"
EOF
chmod 755 /usr/local/bin/relion_torch_python

# ldd exits 1 when the NVIDIA driver library is absent. The image only has the
# toolkit, so a pipeline with pipefail must not treat that as a link failure.
ldd_text() {
	ldd "$1" || true
}

# Remove Intel classic TBB from the paths compilervars.sh exports.
strip_intel_tbb_paths() {
	local var value out part
	for var in CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH LD_LIBRARY_PATH; do
		value="${!var:-}"
		[ -n "$value" ] || continue
		out=""
		IFS=: read -ra parts <<< "$value"
		for part in "${parts[@]}"; do
			case "$part" in
				*[Tt][Bb][Bb]*) continue ;;
			esac
			out="${out:+$out:}$part"
		done
		printf -v "$var" '%s' "$out"
		export "$var"
	done
	unset TBBROOT TBB_DIR
}

build_relion_gpu() {
	local build=/tmp/relion-build-gpu
	rm -rf "$build"
	mkdir -p "$build"
	cd "$build"
	export CUDA_HOME=/usr/local/cuda-12.8
	export CUDAToolkit_ROOT="${CUDA_HOME}"
	export CUDA_PATH="${CUDA_HOME}"
	export PATH="${CUDA_HOME}/bin:${PATH}"
	if [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
		echo "ERROR: nvcc not found at ${CUDA_HOME}/bin/nvcc"
		exit 1
	fi
	# No GPU is visible in this build VM, so CMake's own default is sm_52.
	# These real architectures plus Hopper PTX cover Volta through Blackwell.
	cmake -DCMAKE_INSTALL_PREFIX=/opt/relion-gpu \
		-DCUDA=ON \
		-DCUDA_ARCH="70;75;80;86;89;90;90-virtual" \
		-DCUDAToolkit_ROOT="${CUDA_HOME}" \
		-DCUDA_TOOLKIT_ROOT_DIR="${CUDA_HOME}" \
		-DPYTHON_EXE_PATH="${RELION_PYTHON}" \
		-DTORCH_HOME_PATH="${RELION_TORCH}" \
		-DFETCH_WEIGHTS=ON \
		"$RELION_SRC"
	# add_definitions(-D_CUDA_ENABLED) is not written into CMakeFiles. The
	# compiler cache entry is set only after FindCUDAToolkit succeeds.
	cuda_compiler=$(sed -n 's/^CMAKE_CUDA_COMPILER:STRING=//p' CMakeCache.txt)
	case "${cuda_compiler}" in
		*/nvcc) ;;
		*)
			echo "ERROR: Relion GPU build did not enable CUDA (CMAKE_CUDA_COMPILER=${cuda_compiler:-unset})"
			grep -n -i cuda CMakeCache.txt | head -40 || true
			exit 1
			;;
	esac
	make -j "$(nproc)"
	make install
	if ! ldd_text /opt/relion-gpu/bin/relion_refine | grep -q libcudart; then
		echo "ERROR: /opt/relion-gpu/bin/relion_refine is not linked to CUDA"
		ldd_text /opt/relion-gpu/bin/relion_refine || true
		exit 1
	fi
	cd /tmp
	rm -rf "$build"
}

# Link the CPU build against the redistributable oneAPI MKL. Classic icc still
# compiles the kernels. -mkl would select the MKL shipped beside that compiler,
# so the wrappers below drop it.
install_oneapi_mkl() {
	if [ -d /opt/intel/oneapi/mkl ]; then
		return 0
	fi
	apt-get update
	apt-get install -y --no-install-recommends gnupg ca-certificates wget
	wget -qO- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
		| gpg --dearmor -o /usr/share/keyrings/oneapi-archive-keyring.gpg
	echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
		> /etc/apt/sources.list.d/oneAPI.list
	apt-get update
	apt-get install -y intel-oneapi-mkl-devel
	apt-get clean
}

# Drop static archives and samples after the link. Shared libraries and the
# MKL license stay in the image. mkl-devel also installs the oneAPI compiler.
# Relion's RUNPATH only needs the four runtime libraries below.
prune_oneapi_mkl() {
	local compiler lib keep rel name found
	find /opt/intel/oneapi -type f -name '*.a' -delete
	find /opt/intel/oneapi -type d \( -name benchmarks -o -name examples \) -prune -exec rm -rf {} +

	compiler=/opt/intel/oneapi/compiler
	if [ ! -d "$compiler" ]; then
		echo "ERROR: oneAPI compiler tree is missing; libiomp5 was not installed"
		exit 1
	fi
	lib=$(find "$compiler" -path '*/lib/libiomp5.so' -printf '%h\n' -quit)
	if [ -z "$lib" ]; then
		echo "ERROR: libiomp5.so not found under ${compiler}"
		exit 1
	fi
	rel=${lib#/opt/intel/oneapi/}
	keep=$(mktemp -d)
	mkdir -p "${keep}/${rel}"
	for name in libimf libintlc libiomp5 libsvml; do
		find "$lib" -maxdepth 1 -name "${name}.so*" -exec cp -a {} "${keep}/${rel}/" \;
		found=$(find "${keep}/${rel}" -maxdepth 1 -name "${name}.so*" -print -quit)
		if [ -z "$found" ]; then
			echo "ERROR: failed to preserve ${name} from ${lib}"
			exit 1
		fi
	done
	rm -rf "$compiler"
	mkdir -p "/opt/intel/oneapi/$(dirname "$rel")"
	mv "${keep}/${rel}" "/opt/intel/oneapi/${rel}"
	rm -rf "$keep"
}

build_relion_cpu() {
	if [ ! -f "$INTEL_VARS" ]; then
		echo "ERROR: Intel classic compiler is not visible at ${INTEL_VARS}"
		echo "Set INTEL_ROOT when running apptainer/build.sh."
		exit 1
	fi

	install_oneapi_mkl

	set +e
	set +u
	# compilervars.sh is not nounset-clean, and it prepends Intel MPI.
	# shellcheck disable=SC1090
	source "$INTEL_VARS" intel64
	set -e
	set -u
	# Keep the container Open MPI. It is the build with SLURM PMI2.
	# Intel MPI's mpicc would otherwise shadow /opt/openmpi/bin.
	export PATH="/opt/openmpi/bin:${PATH}"
	# compilervars puts Intel's classic TBB on the compiler's default search
	# path. Its headers use the old task API, which Debian's oneTBB library
	# does not provide. Drop those entries so the build uses libtbb-dev.
	# IPP is a separate product. Relion links it whenever IPPROOT is set.
	strip_intel_tbb_paths
	unset IPPROOT IPP_ROOT
	hash -r

	fftw_header=$(find /opt/intel/oneapi/mkl -path '*/include/fftw/fftw3.h' -print -quit)
	if [ -z "$fftw_header" ]; then
		echo "ERROR: oneAPI MKL FFTW headers were not installed"
		exit 1
	fi
	export MKLROOT=$(dirname "$(dirname "$(dirname "$fftw_header")")")
	oneapi_mkl_lib=$(dirname "$(find "$MKLROOT" -name 'libmkl_core.so' -print -quit)")
	oneapi_omp_lib=$(dirname "$(find /opt/intel/oneapi -name 'libiomp5.so' -print -quit)")
	if [ ! -d "$oneapi_mkl_lib" ] || [ ! -d "$oneapi_omp_lib" ]; then
		echo "ERROR: oneAPI MKL or OpenMP library directory is missing"
		exit 1
	fi
	real_icc=$(command -v icc)
	real_icpc=$(command -v icpc)
	cat > /usr/local/bin/icc-oneapi << EOF
#!/bin/bash
link=1
args=()
for a in "\$@"; do
	case "\$a" in
		-c|-S|-E) link=0 ;;
	esac
	case "\$a" in
		-mkl|-mkl=*|-qmkl|-qmkl=*|-lipps|-lipp|-qipp|-qipp=*|*\/ipp\/*) ;;
		*) args+=("\$a") ;;
	esac
done
if [ "\$link" = 1 ]; then
	exec ${real_icc} "\${args[@]}" \\
		-L${oneapi_mkl_lib} -L${oneapi_omp_lib} \\
		-Wl,-rpath,${oneapi_mkl_lib} -Wl,-rpath,${oneapi_omp_lib} \\
		-lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -liomp5
else
	exec ${real_icc} "\${args[@]}"
fi
EOF
	sed "s|${real_icc}|${real_icpc}|" /usr/local/bin/icc-oneapi > /usr/local/bin/icpc-oneapi
	chmod 755 /usr/local/bin/icc-oneapi /usr/local/bin/icpc-oneapi
	export OMPI_CC=/usr/local/bin/icc-oneapi
	export OMPI_CXX=/usr/local/bin/icpc-oneapi

	icc_from_mpi="$(/opt/openmpi/bin/mpicc -showme:command)"
	case "$icc_from_mpi" in
		*icc-oneapi*) ;;
		*)
			echo "ERROR: Open MPI mpicc is not driving the oneAPI MKL wrapper (got: ${icc_from_mpi})"
			exit 1
			;;
	esac

	local build=/tmp/relion-build-cpu
	rm -rf "$build"
	mkdir -p "$build"
	cd "$build"
	cmake -DCMAKE_INSTALL_PREFIX=/opt/relion-cpu \
		-DALTCPU=ON \
		-DCUDA=OFF \
		-DGUI=OFF \
		-DMKLFFT=ON \
		-DCMAKE_C_COMPILER=/usr/local/bin/icc-oneapi \
		-DCMAKE_CXX_COMPILER=/usr/local/bin/icpc-oneapi \
		-DMPI_C_COMPILER=/opt/openmpi/bin/mpicc \
		-DMPI_CXX_COMPILER=/opt/openmpi/bin/mpicxx \
		-DMPI_HOME=/opt/openmpi \
		-DCMAKE_C_FLAGS="${RELION_CPU_SIMD}" \
		-DCMAKE_CXX_FLAGS="${RELION_CPU_SIMD}" \
		-DPYTHON_EXE_PATH="${RELION_PYTHON}" \
		-DTORCH_HOME_PATH="${RELION_TORCH}" \
		-DFETCH_WEIGHTS=OFF \
		"$RELION_SRC"
	grep -q '^ALTCPU:BOOL=ON$' CMakeCache.txt \
		|| { echo "ERROR: Relion CPU build did not enable ALTCPU"; exit 1; }
	grep -q '^MKLFFT:BOOL=ON$' CMakeCache.txt \
		|| { echo "ERROR: Relion CPU build did not enable MKL FFT"; exit 1; }
	if grep -q '^CMAKE_CUDA_COMPILER:STRING=.*/nvcc$' CMakeCache.txt; then
		echo "ERROR: Relion CPU build picked up CUDA; ALTCPU and CUDA are mutually exclusive"
		exit 1
	fi
	make -j "$(nproc)"
	make install
	if ldd_text /opt/relion-cpu/bin/relion_refine | grep -q libcudart; then
		echo "ERROR: CPU Relion is linked to CUDA"
		exit 1
	fi
	if ! ldd_text /opt/relion-cpu/bin/relion_refine | grep -q '/opt/intel/oneapi/.*libmkl'; then
		echo "ERROR: CPU Relion is not linked to oneAPI MKL"
		ldd_text /opt/relion-cpu/bin/relion_refine || true
		exit 1
	fi
	if ldd_text /opt/relion-cpu/bin/relion_refine | grep -q 'not found\|libipps'; then
		echo "ERROR: CPU Relion still needs a library that is not shipped in this image"
		ldd_text /opt/relion-cpu/bin/relion_refine || true
		exit 1
	fi
	prune_oneapi_mkl
	cd /tmp
	rm -rf "$build"
}

build_relion_gpu
build_relion_cpu

# Point the torch wrappers nextPYP uses at relion_torch_python. relion_refine
# runs relion_python_blush from PATH, so this covers --blush too.
for prefix in /opt/relion-gpu /opt/relion-cpu; do
	for tool in blush classranker trace_amyloids; do
		wrapper="${prefix}/bin/relion_python_${tool}"
		if ! grep -q "^python_executable=\"${RELION_PYTHON}\"$" "$wrapper"; then
			echo "ERROR: unexpected python_executable line in ${wrapper}"
			grep -n python_executable "$wrapper" || true
			exit 1
		fi
		sed -i 's|^python_executable=".*"$|python_executable="$(/usr/local/bin/relion_torch_python)"|' "$wrapper"
		# torch loads libcudnn.so.9 from the env's nvidia-cudnn wheel, but
		# cuDNN then dlopens libcudnn_cnn etc. through LD_LIBRARY_PATH, which
		# lists /lib/x86_64-linux-gnu first. That picks up the apt cuDNN
		# (cudnn9-cuda-12, 9.11+ has no sm_70 code) and conv3d fails on V100
		# with "GET was unable to find an engine". Put each env's own cuDNN first.
		sed -i '/^python_executable="\$(\/usr\/local\/bin\/relion_torch_python)"$/a export LD_LIBRARY_PATH="$(dirname "$(dirname "$python_executable")")/lib/python3.10/site-packages/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"' "$wrapper"
		if ! grep -q 'nvidia/cudnn/lib' "$wrapper"; then
			echo "ERROR: could not add the env cuDNN path to ${wrapper}"
			exit 1
		fi
	done
done
for python in "$RELION_PYTHON" "$RELION_LEGACY_PYTHON"; do
	cudnn_dir="$(dirname "$(dirname "$python")")/lib/python3.10/site-packages/nvidia/cudnn/lib"
	if [ ! -f "${cudnn_dir}/libcudnn_cnn.so.9" ]; then
		echo "ERROR: ${cudnn_dir}/libcudnn_cnn.so.9 not found"
		exit 1
	fi
done
for env in cu126 cu128; do
	echo "relion_torch_python with RELION_TORCH_ENV=${env}: $(RELION_TORCH_ENV=$env /usr/local/bin/relion_torch_python)"
done

# FETCH_WEIGHTS on the GPU build downloads ModelAngelo. nextPYP does not call it.
relion_checkpoints="${RELION_TORCH}/hub/checkpoints"
rm -f "${relion_checkpoints}/esm1b_t33_650M_UR50S.pt"
rm -rf "${relion_checkpoints}/model_angelo_v1.0"
for name in relion_blush relion_class_ranker relion_trace_amyloids; do
	if [ ! -d "${relion_checkpoints}/${name}" ]; then
		echo "ERROR: Relion checkpoint directory missing after weight cleanup: ${name}"
		exit 1
	fi
	found=$(find "${relion_checkpoints}/${name}" -name '*.ckpt' -print -quit)
	if [ -z "$found" ]; then
		echo "ERROR: Relion checkpoint missing after weight cleanup: ${name}"
		exit 1
	fi
done
ldd_text /opt/relion-cpu/bin/relion_refine > /tmp/relion-cpu-ldd.txt || true
for lib in libmkl_core libimf libiomp5; do
	if ! grep -q "$lib" /tmp/relion-cpu-ldd.txt || grep "$lib" /tmp/relion-cpu-ldd.txt | grep -q 'not found'; then
		echo "ERROR: CPU Relion lost ${lib} after oneAPI cleanup"
		cat /tmp/relion-cpu-ldd.txt || true
		exit 1
	fi
done
rm -f /tmp/relion-cpu-ldd.txt

# Installed binaries are /opt/relion-gpu and /opt/relion-cpu.
rm -rf /opt/relion
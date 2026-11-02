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

apt-get -y install cudnn9-cuda-12
apt-get -y install libcu++-dev

# add symlink to cuda library needed by MotionCor3 and AreTomo
ln -s /usr/local/cuda-12.8/targets/x86_64-linux/lib/stubs/libcuda.so /usr/local/cuda-12.8/targets/x86_64-linux/lib/stubs/libcuda.so.1

# build AreTomo2
cd /opt/pyp/external/AreTomo2
rm -rf .git/
make exe -f makefile11 CUDAHOME=${CUDA_HOME} CUDALIB=/usr/local/cuda-12.8/targets/x86_64-linux/lib/stubs -j 4
find . ! -name "AreTomo2" -type f -exec rm -f {} \;
cd -

# build AreTomo3
cd /opt/pyp/external/AreTomo3
rm -rf .git/
make exe -f makefile11 CUDAHOME=${CUDA_HOME} CUDALIB=/usr/local/cuda-12.8/targets/x86_64-linux/lib/stubs -j 4
find . ! -name "AreTomo3" -type f -exec rm -f {} \;
cd -

# build MotionCor3
cd /opt/pyp/external/MotionCor3
rm -rf .git/
make exe -f makefile11 CUDAHOME=${CUDA_HOME} CUDALIB=/usr/local/cuda-12.8/targets/x86_64-linux/lib/stubs -j 4
find . ! -name "MotionCor3" -type f -exec rm -f {} \;
cd -


# Download and unpack MPICH source
wget http://www.mpich.org/static/downloads/3.2.1/mpich-3.2.1.tar.gz
tar -xzf mpich-3.2.1.tar.gz

# Configure, build, and install MPICH
# Choose an installation directory, e.g., /opt/mpich-3.2.1
cd mpich-3.2.1
./configure --prefix=/opt/mpich-3.2.1 --disable-fortran --without-slurm
make
make install

# Clean up installation files to reduce image size
cd ..
rm mpich-3.2.1.tar.gz
rm -rf mpich-3.2.1

cd /opt
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p "/opt/miniforge3"
export PATH="/opt/miniforge3/bin:$PATH"

# Two Relion 5.1 installs. CUDA and ALTCPU cannot be combined in one binary.
#   /opt/relion-gpu  CUDA, used when the Compute-tab GPU option is on
#   /opt/relion-cpu  Intel classic compiler + ALTCPU + MKL, used when it is off
#
# The Intel 2020 tree is not part of the image. build.sh bind-mounts
# /opt/apps/rhel8/intel-2020 for this script, and the CPU install copies the
# shared libraries it needs so the mount is not required at runtime.
RELION_SRC=/opt/relion
RELION_PYTHON=/opt/miniforge3/envs/relion-5.1/bin/python
RELION_TORCH=/opt/miniforge3/envs/relion-5.1/lib/python3.10/site-packages/torch
INTEL_VARS=/opt/apps/rhel8/intel-2020/compilers_and_libraries/linux/bin/compilervars.sh
# AVX-512 baseline. Nodes that only have AVX2 need -xCORE-AVX2 instead.
RELION_CPU_SIMD="-O3 -ip -g -xCOMMON-AVX512 -restrict"

cd "$RELION_SRC"
conda env create -f environment.yml

build_relion_gpu() {
	local build=/tmp/relion-build-gpu
	rm -rf "$build"
	mkdir -p "$build"
	cd "$build"
	export CUDA_HOME=/usr/local/cuda-12.8
	export PATH="${CUDA_HOME}/bin:${PATH}"
	cmake -DCMAKE_INSTALL_PREFIX=/opt/relion-gpu \
		-DCUDA=ON \
		-DPYTHON_EXE_PATH="${RELION_PYTHON}" \
		-DTORCH_HOME_PATH="${RELION_TORCH}" \
		-DFETCH_WEIGHTS=ON \
		"$RELION_SRC"
	grep -rq -- '-D_CUDA_ENABLED' CMakeFiles \
		|| { echo "ERROR: Relion GPU build did not enable CUDA"; exit 1; }
	make -j 4
	make install
	if ! ldd /opt/relion-gpu/bin/relion_refine | grep -q libcudart; then
		echo "ERROR: /opt/relion-gpu/bin/relion_refine is not linked to CUDA"
		exit 1
	fi
	rm -rf "$build"
}

# Copy MKL and the Intel OpenMP runtime next to the CPU build, then wrap each
# ELF so those libraries are found without putting Intel's libimf on the
# container-wide library path.
bundle_relion_cpu_runtime() {
	local prefix=/opt/relion-cpu
	local dest="${prefix}/lib"
	local libexec="${prefix}/libexec"
	local mkl_dir intel_dir bin dep base
	mkdir -p "$dest" "$libexec"

	mkl_dir="$(readlink -f "${MKLROOT}/lib/intel64")"
	intel_dir="$(readlink -f /opt/apps/rhel8/intel-2020/compilers_and_libraries/linux/lib/intel64)"
	cp -a "${mkl_dir}/"libmkl_*.so "${dest}/"
	cp -a \
		"${intel_dir}/libiomp5.so" \
		"${intel_dir}/libimf.so" \
		"${intel_dir}/libsvml.so" \
		"${intel_dir}/libirng.so" \
		"${intel_dir}/"libintlc.so* \
		"${dest}/"

	for bin in "${prefix}/bin/"*; do
		[ -f "$bin" ] && [ -x "$bin" ] || continue
		file "$bin" | grep -q 'ELF' || continue
		while read -r dep; do
			[ -n "$dep" ] && [ -e "$dep" ] || continue
			case "$dep" in
				/lib/*|/lib64/*|/usr/lib/*|/opt/openmpi/*) continue ;;
			esac
			cp -a "$(readlink -f "$dep")" "${dest}/"
			if [ -L "$dep" ]; then
				ln -sfn "$(basename "$(readlink -f "$dep")")" "${dest}/$(basename "$dep")"
			fi
		done < <(ldd "$bin" | awk '/=> \// {print $3}')
	done

	for bin in "${prefix}/bin/"*; do
		[ -f "$bin" ] && file "$bin" | grep -q 'ELF' || continue
		base="$(basename "$bin")"
		mv "$bin" "${libexec}/${base}"
		cat > "${prefix}/bin/${base}" << EOF
#!/bin/bash
export LD_LIBRARY_PATH="${dest}\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
exec "${libexec}/${base}" "\$@"
EOF
		chmod 755 "${prefix}/bin/${base}"
	done
}

build_relion_cpu() {
	if [ ! -f "$INTEL_VARS" ]; then
		echo "ERROR: Intel classic compiler is not visible at ${INTEL_VARS}"
		echo "Bind /opt/apps/rhel8/intel-2020 into the build (see apptainer/build.sh)."
		exit 1
	fi

	set +e
	set +u
	# compilervars.sh is not nounset-clean, and it prepends Intel MPI.
	# shellcheck disable=SC1090
	source "$INTEL_VARS" intel64
	set -e
	set -u
	# Keep the container Open MPI. It is the build with SLURM PMI2.
	# Intel MPI's mpicc would otherwise shadow /opt/openmpi/bin.
	export OMPI_CC=icc
	export OMPI_CXX=icpc
	export PATH="/opt/openmpi/bin:${PATH}"
	unset TBBROOT
	hash -r

	command -v icc >/dev/null
	command -v icpc >/dev/null
	icc_from_mpi="$(/opt/openmpi/bin/mpicc -showme:command)"
	case "$icc_from_mpi" in
		*icc*) ;;
		*)
			echo "ERROR: Open MPI mpicc is not driving icc (got: ${icc_from_mpi})"
			exit 1
			;;
	esac
	if [ -z "${MKLROOT:-}" ]; then
		echo "ERROR: compilervars.sh did not set MKLROOT"
		exit 1
	fi

	local build=/tmp/relion-build-cpu
	rm -rf "$build"
	mkdir -p "$build"
	cd "$build"
	cmake -DCMAKE_INSTALL_PREFIX=/opt/relion-cpu \
		-DALTCPU=ON \
		-DCUDA=OFF \
		-DGUI=OFF \
		-DMKLFFT=ON \
		-DCMAKE_C_COMPILER=icc \
		-DCMAKE_CXX_COMPILER=icpc \
		-DMPI_C_COMPILER=/opt/openmpi/bin/mpicc \
		-DMPI_CXX_COMPILER=/opt/openmpi/bin/mpicxx \
		-DMPI_HOME=/opt/openmpi \
		-DCMAKE_C_FLAGS="${RELION_CPU_SIMD}" \
		-DCMAKE_CXX_FLAGS="${RELION_CPU_SIMD}" \
		-DPYTHON_EXE_PATH="${RELION_PYTHON}" \
		-DTORCH_HOME_PATH="${RELION_TORCH}" \
		-DFETCH_WEIGHTS=OFF \
		"$RELION_SRC"
	grep -rq -- '-DALTCPU=1' CMakeFiles \
		|| { echo "ERROR: Relion CPU build did not enable ALTCPU"; exit 1; }
	if grep -rq -- '-D_CUDA_ENABLED' CMakeFiles; then
		echo "ERROR: Relion CPU build picked up CUDA; ALTCPU and CUDA are mutually exclusive"
		exit 1
	fi
	make -j 4
	make install
	if ldd /opt/relion-cpu/bin/relion_refine | grep -q libcudart; then
		echo "ERROR: CPU Relion is linked to CUDA"
		exit 1
	fi
	if ! ldd /opt/relion-cpu/bin/relion_refine | grep -q libmkl; then
		echo "ERROR: CPU Relion is not linked to MKL"
		exit 1
	fi
	bundle_relion_cpu_runtime
	rm -rf "$build"
}

build_relion_gpu
build_relion_cpu
rm -rf /opt/relion/external/tbb /opt/relion/build
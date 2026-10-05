#!/bin/bash

# Build the manylinux wheels and the sdist of BioEN, ready for upload to PyPI.
#
# Adapted from
# https://github.com/pypa/python-manylinux-demo
# This script must have the variables PLAT and CPYTHONS set, cf. gitlab-ci.yml!
# It is intended to run inside a manylinux container (quay.io/pypa/manylinux_2_28_x86_64),
# after GSL and liblbfgs were installed via third-party/install_dependencies.sh.
#
# Optional variables (the defaults correspond to the manylinux container):
# PYTHON_ROOT      directory containing the Python installations, default /opt/python
# PREFIX           installation prefix of GSL and liblbfgs, default ~/.local
# CPYTHONS_NUMPY1  subset of CPYTHONS for which the wheels are additionally
#                  tested with NumPy 1.x, default: none

set -e -u -x

PYTHON_ROOT=${PYTHON_ROOT:-/opt/python}
PREFIX=${PREFIX:-${HOME}/.local}

function repair_wheel {
    wheel="$1"
    if ! auditwheel show "$wheel"; then
        echo "Skipping non-platform wheel $wheel"
    else
        auditwheel repair "$wheel" --plat "$PLAT" -w ./wheelhouse/
    fi
}

function clean_build_files {
    rm -rf build bioen.egg-info bioen/optimize/ext/c_bioen.c
}


# make GSL and liblbfgs visible to the linker and to auditwheel
export LD_LIBRARY_PATH="${PREFIX}/lib"

# Compile wheels.  Note that pip builds in an isolated environment, using
# the build requirements from pyproject.toml (numpy>=2, Cython>=3).
mkdir -p wheelhouse
for PY in $CPYTHONS; do
    PYBIN=${PYTHON_ROOT}/$PY/bin
    # runtime and test requirements, needed for testing the wheels below
    "${PYBIN}/pip3" install -r scripts/requirements_${PY}.txt
    clean_build_files
    "${PYBIN}/pip3" wheel . --no-deps -w wheelhouse
done
clean_build_files


# Bundle external shared libraries into the wheels
for whl in wheelhouse/*.whl; do
    repair_wheel "$whl"
done


# We're only interested in keeping the manylinux builds
rm -vf wheelhouse/*-linux_x86_64.whl


# Install packages and test, without access to the libraries from PREFIX,
# so that the bundled shared objects are used
unset LD_LIBRARY_PATH
for PY in $CPYTHONS; do
    PYBIN=${PYTHON_ROOT}/$PY/bin
    "${PYBIN}/pip3" install --force-reinstall --no-deps --no-index -f ./wheelhouse bioen
    pushd test/optimize
    for NT in 1 4; do
        OMP_NUM_THREADS=$NT "${PYBIN}/python3" -m pytest -sv -p no:cacheprovider
    done
    popd
    "${PYBIN}/pip3" uninstall -y bioen
done


# The wheels are built against NumPy 2, but are compatible with NumPy >= 1.21.
# Test them with NumPy 1.x as well, in separate virtual environments.
for PY in ${CPYTHONS_NUMPY1:-}; do
    PYBIN=${PYTHON_ROOT}/$PY/bin
    VENV=$(mktemp -d)
    "${PYBIN}/python3" -m venv "${VENV}"
    "${VENV}/bin/pip3" install "numpy<2" $(grep -v -i -E "^(#|numpy|cython)" scripts/requirements_${PY}.txt)
    "${VENV}/bin/pip3" install --force-reinstall --no-deps --no-index -f ./wheelhouse bioen
    pushd test/optimize
    "${VENV}/bin/python3" -c "import numpy; assert numpy.__version__.startswith('1.'), numpy.__version__"
    OMP_NUM_THREADS=4 "${VENV}/bin/python3" -m pytest -sv -p no:cacheprovider
    popd
    rm -rf "${VENV}"
done


# simply use the lastly-set python to create the source tarball
"${PYBIN}/pip3" install build twine
"${PYBIN}/python3" -m build --sdist --outdir dist .
clean_build_files

# check that a wheel can be built from the sdist (e.g. no missing files)
export LD_LIBRARY_PATH="${PREFIX}/lib"
SDIST_CHECK_DIR=$(mktemp -d)
"${PYBIN}/pip3" wheel dist/bioen-*.tar.gz --no-deps -w "${SDIST_CHECK_DIR}"
rm -rf "${SDIST_CHECK_DIR}"
unset LD_LIBRARY_PATH

# check the package metadata, as PyPI would do it upon upload
"${PYBIN}/python3" -m twine check --strict dist/* wheelhouse/*

# SPDX-License-Identifier: Apache-2.0
"""Build the external LMCache XPU device plugin with native SYCL ops."""

# Standard
import os
import shutil
import sys

# Third Party
from setuptools import find_packages, setup


def _resolve_lmcache_csrc_include_dir() -> str:
    csrc_dir = os.environ.get("LMCACHE_CSRC_INCLUDE_DIR")
    if not csrc_dir:
        raise RuntimeError(
            "LMCACHE_CSRC_INCLUDE_DIR is required and must point to the "
            "LMCache checkout csrc directory"
        )
    if not os.path.isdir(csrc_dir):
        raise RuntimeError(
            "LMCACHE_CSRC_INCLUDE_DIR does not exist or is not a directory: "
            f"{csrc_dir}"
        )
    return csrc_dir


def _build_sycl_extension():
    if "sdist" in sys.argv or os.environ.get("NO_NATIVE_EXT", "0") == "1":
        return [], {}

    if shutil.which("icpx") is None:
        raise RuntimeError("icpx not found. Please source oneAPI setvars.sh first")

    # Third Party
    from torch.utils import cpp_extension

    os.environ["CXX"] = "icpx"
    oneapi_root = os.environ.get("ONEAPI_ROOT", "/opt/intel/oneapi")
    lmcache_csrc_include_dir = _resolve_lmcache_csrc_include_dir()
    include_dirs = [f"{oneapi_root}/include", lmcache_csrc_include_dir]
    library_dirs = [f"{oneapi_root}/lib"]
    sycl_sources = [
        "csrc/sycl/pybind_sycl.cpp",
        "csrc/sycl/mem_kernels_sycl.cpp",
        "csrc/sycl/cal_cdf_sycl.cpp",
        "csrc/sycl/pos_kernels_sycl.cpp",
        "csrc/sycl/ac_enc_sycl.cpp",
        "csrc/sycl/ac_dec_sycl.cpp",
    ]

    ext_modules = [
        cpp_extension.SyclExtension(
            "lmcache_xpu_device_with_native.xpu_ops",
            sources=sycl_sources,
            include_dirs=include_dirs,
            library_dirs=library_dirs,
            extra_compile_args={
                "cxx": [
                    "-std=c++17",
                    "-D_GLIBCXX_USE_CXX11_ABI=1",
                    "-O3",
                    "-fsycl",
                    "-fno-sycl-id-queries-fit-in-int",
                    "-ffast-math",
                    "-funroll-loops",
                    "-Wno-deprecated-declarations",
                    "-Wno-nan-infinity-disabled",
                ],
            },
            extra_link_args=["-fsycl"],
        ),
    ]
    return ext_modules, {"build_ext": cpp_extension.BuildExtension}


if __name__ == "__main__":
    ext_modules, cmdclass = _build_sycl_extension()

    setup(
        packages=find_packages(exclude=("csrc",)),
        ext_modules=ext_modules,
        cmdclass=cmdclass,
        include_package_data=True,
    )

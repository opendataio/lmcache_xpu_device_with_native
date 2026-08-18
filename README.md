# lmcache_xpu_device_with_native

`lmcache_xpu_device_with_native` is an out-of-tree LMCache XPU device plugin
that carries both the XPU platform registration layer and the native SYCL
extension sources needed to build
`lmcache_xpu_device_with_native.xpu_ops`.

Its purpose is to let an LMCache checkout remove the built-in XPU platform
package and `csrc/sycl` implementation, then restore XPU functionality by
installing this external package into the same Python environment.

## What this package owns

- `device_type="xpu"` registration through the `lmcache.device_plugins`
  entry-point group
- `XpuDeviceSpec` hardware detection
- `XpuDeviceOps` lazy binding to `lmcache_xpu_device_with_native.xpu_ops`
- native SYCL sources for `lmcache_xpu_device_with_native.xpu_ops`

## What stays in LMCache

- XPU GPU connector implementations
- XPU tests and CI orchestration

## Build

This package must be built in an environment where Intel oneAPI is already
enabled and `icpx` is available. It also expects the LMCache checkout to
provide the shared public headers from `csrc/`.

```bash
source /opt/intel/oneapi/setvars.sh
export LMCACHE_CSRC_INCLUDE_DIR=/path/to/LMCache/csrc
uv pip install build
python -m build --wheel --no-isolation
```

The wheel is written to `dist/`.

## Install

Install the wheel into the same environment as LMCache:

```bash
uv pip install dist/lmcache_xpu_device_with_native-0.1.4-*.whl
```

After installation, LMCache should resolve the `xpu` backend through this
package's entry point and import
`lmcache_xpu_device_with_native.xpu_ops` from this wheel.

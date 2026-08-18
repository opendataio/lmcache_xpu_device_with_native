# SPDX-License-Identifier: Apache-2.0
"""LMCache platform registration for Intel XPU devices."""

# Future
from __future__ import annotations

# Standard
from typing import TYPE_CHECKING

# First Party
from lmcache.v1.platform.base.device_spec import DeviceSpec

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.platform.base.device_ops import DeviceOps


class XpuDeviceSpec(DeviceSpec):
    """XPU device specification exposed through ``lmcache.device_plugins``."""

    @property
    def device_type(self) -> str:
        return "xpu"

    @property
    def backend_name(self) -> str:
        return "xpu"

    @property
    def torch_module_name(self) -> str:
        return "xpu"

    @property
    def ops_cls(self) -> type["DeviceOps"]:
        # First Party
        from lmcache_xpu_device_with_native.device_ops import XpuDeviceOps

        return XpuDeviceOps

    def is_available(self) -> bool:
        """Check XPU availability without importing ``lmcache.__init__``."""
        try:
            # Third Party
            import torch

            return hasattr(torch, "xpu") and torch.xpu.is_available()
        except Exception:
            return False

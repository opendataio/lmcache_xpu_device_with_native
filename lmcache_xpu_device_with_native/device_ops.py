# SPDX-License-Identifier: Apache-2.0
"""XPU ops backend that binds external SYCL native ops lazily."""

# Future
from __future__ import annotations

# Standard
from typing import ClassVar

# First Party
from lmcache.logging import init_logger
from lmcache.v1.platform.base.device_ops import DeviceOps

logger = init_logger(__name__)


class XpuDeviceOps(DeviceOps):
    """LMCache ``DeviceOps`` implementation for Intel XPU."""

    device_type: ClassVar[str] = "xpu"

    def ensure_native(self) -> None:
        if self._native_bound:
            return
        self._native_bound = True
        try:
            # First Party
            import lmcache_xpu_device_with_native.xpu_ops as sycl
        except ImportError:
            logger.warning(
                "lmcache_xpu_device_with_native.xpu_ops not built from the "
                "external XPU device wheel; "
                "XpuDeviceOps stays on the torch baseline for all ops."
            )
            return
        self.bind_native(sycl)

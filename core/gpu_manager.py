from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto

logger = logging.getLogger(__name__)


class MemoryUnit:
    _SUFFIXES = {"B": 1, "KB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12}
    _SUFFIX_SORTED = sorted(_SUFFIXES.items(), key=lambda x: -len(x[0]))

    @staticmethod
    def parse(size_str: str) -> int:
        size_str = size_str.strip().upper()
        for suffix, multiplier in MemoryUnit._SUFFIX_SORTED:
            if size_str.endswith(suffix):
                try:
                    return int(float(size_str[: -len(suffix)].strip()) * multiplier)
                except ValueError:
                    raise ValueError(f"Invalid size string: {size_str}")
        raise ValueError(
            f"Unknown size suffix in {size_str!r}. Use one of {list(MemoryUnit._SUFFIXES.keys())}"
        )

    @staticmethod
    def format(bytes_: int) -> str:
        for suffix, multiplier in sorted(
            MemoryUnit._SUFFIXES.items(), key=lambda x: -x[1]
        ):
            if bytes_ >= multiplier:
                return f"{bytes_ / multiplier:.2f}{suffix}"
        return f"{bytes_}B"


class DeviceState(Enum):
    AVAILABLE = auto()
    DEGRADED = auto()
    OOM = auto()
    ERROR = auto()


@dataclass
class GPUDevice:
    device_id: int
    total_memory: int = 0
    free_memory: int = 0
    used_memory: int = 0
    state: DeviceState = DeviceState.AVAILABLE
    temperature: float = 0.0
    utilization: float = 0.0
    streams: int = 0
    max_streams: int = 4

    @property
    def memory_utilization(self) -> float:
        if self.total_memory == 0:
            return 0.0
        return self.used_memory / self.total_memory

    @property
    def is_healthy(self) -> bool:
        return self.state in (DeviceState.AVAILABLE, DeviceState.DEGRADED)


@dataclass
class MemoryAllocation:
    handle: int
    device_id: int
    size_bytes: int
    stream_id: int
    model_name: str


class GPUNotAvailableError(RuntimeError):
    pass


class GPUManager:
    def __init__(
        self,
        device_ids: list[int],
        memory_fraction: float = 0.9,
        streams_per_device: int = 4,
        memory_pool_size: str = "10GB",
    ) -> None:
        self._lock = threading.RLock()
        self._memory_fraction = memory_fraction
        self._devices: dict[int, GPUDevice] = {}
        self._allocations: dict[int, MemoryAllocation] = {}
        self._next_handle = 0
        self._pool_size = MemoryUnit.parse(memory_pool_size)

        for device_id in device_ids:
            self._devices[device_id] = GPUDevice(
                device_id=device_id,
                total_memory=self._pool_size,
                free_memory=int(self._pool_size * self._memory_fraction),
                max_streams=streams_per_device,
            )

        logger.info(
            "GPUManager initialized: devices=%s, memory_pool=%s, memory_fraction=%.2f",
            device_ids,
            MemoryUnit.format(self._pool_size),
            memory_fraction,
        )

    @property
    def devices(self) -> dict[int, GPUDevice]:
        with self._lock:
            return dict(self._devices)

    @property
    def total_allocated(self) -> int:
        with self._lock:
            return sum(a.size_bytes for a in self._allocations.values())

    def get_device(self, device_id: int) -> GPUDevice:
        with self._lock:
            device = self._devices.get(device_id)
            if device is None:
                raise GPUNotAvailableError(f"Device {device_id} not found")
            return device

    def allocate(
        self,
        size_bytes: int,
        model_name: str,
        device_id: int = 0,
        stream_id: int = 0,
    ) -> MemoryAllocation:
        with self._lock:
            device = self._devices.get(device_id)
            if device is None:
                raise GPUNotAvailableError(f"Device {device_id} not found")

            if device.state == DeviceState.ERROR:
                raise GPUNotAvailableError(
                    f"Device {device_id} is in ERROR state"
                )

            if device.free_memory < size_bytes:
                logger.warning(
                    "Insufficient memory on device %d: need %s, free %s",
                    device_id,
                    MemoryUnit.format(size_bytes),
                    MemoryUnit.format(device.free_memory),
                )
                raise MemoryError(
                    f"Insufficient GPU memory on device {device_id}: "
                    f"required {MemoryUnit.format(size_bytes)}, "
                    f"available {MemoryUnit.format(device.free_memory)}"
                )

            handle = self._next_handle
            self._next_handle += 1

            allocation = MemoryAllocation(
                handle=handle,
                device_id=device_id,
                size_bytes=size_bytes,
                stream_id=stream_id,
                model_name=model_name,
            )

            device.free_memory -= size_bytes
            device.used_memory += size_bytes
            device.utilization = device.memory_utilization * 100
            self._allocations[handle] = allocation

            logger.debug(
                "Allocated %s on device %d for model %s (handle=%d)",
                MemoryUnit.format(size_bytes),
                device_id,
                model_name,
                handle,
            )

            return allocation

    def free(self, handle: int) -> None:
        with self._lock:
            allocation = self._allocations.pop(handle, None)
            if allocation is None:
                logger.warning("Double-free detected for handle %d", handle)
                return

            device = self._devices[allocation.device_id]
            device.free_memory += allocation.size_bytes
            device.used_memory -= allocation.size_bytes
            device.utilization = device.memory_utilization * 100

            if device.state == DeviceState.OOM:
                device.state = DeviceState.DEGRADED

            logger.debug(
                "Freed %s on device %d (handle=%d, model=%s)",
                MemoryUnit.format(allocation.size_bytes),
                allocation.device_id,
                handle,
                allocation.model_name,
            )

    @contextmanager
    def allocate_scope(
        self,
        size_bytes: int,
        model_name: str,
        device_id: int = 0,
        stream_id: int = 0,
    ) -> Iterator[MemoryAllocation]:
        allocation = self.allocate(size_bytes, model_name, device_id, stream_id)
        try:
            yield allocation
        finally:
            self.free(allocation.handle)

    def get_device_stats(self, device_id: int) -> dict:
        device = self.get_device(device_id)
        return {
            "device_id": device.device_id,
            "total_memory": MemoryUnit.format(device.total_memory),
            "free_memory": MemoryUnit.format(device.free_memory),
            "used_memory": MemoryUnit.format(device.used_memory),
            "memory_utilization": round(device.memory_utilization * 100, 1),
            "state": device.state.name,
            "streams": device.streams,
            "max_streams": device.max_streams,
            "temperature": device.temperature,
            "utilization": round(device.utilization, 1),
        }

    def get_summary(self) -> dict:
        with self._lock:
            return {
                "devices": {
                    str(did): self.get_device_stats(did)
                    for did in self._devices
                },
                "total_allocated": MemoryUnit.format(self.total_allocated),
                "active_allocations": len(self._allocations),
            }

"""Metadata overhead accounting and small statistics helpers."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from .model import CompactionConfig, GpuCompactionError


# Conservative per-record descriptor sizes.  These are metadata only; the
# actual tensor/activation bytes are counted by MemoryPool capacity.
BLOCK_RECORD_BYTES = 192
ALLOCATION_RECORD_BYTES = 128
POINTER_RECORD_BYTES = 96
PROCESS_RECORD_BYTES = 256
STREAM_RECORD_BYTES = 96
ACTIVE_OP_RECORD_BYTES = 160
STREAM_REF_RECORD_BYTES = 128
IPC_LEASE_RECORD_BYTES = 128
WAITER_RECORD_BYTES = 128
MOVE_RECORD_BYTES = 256
ALLOCATOR_RECORD_BYTES = 512


def percentile(values: Sequence[float], percent: float) -> float:
    if not values:
        return 0.0
    if not 0.0 <= percent <= 1.0:
        raise ValueError("percent must be in [0, 1]")
    ordered = sorted(values)
    rank = max(1, min(len(ordered), math.ceil(percent * len(ordered))))
    return float(ordered[rank - 1])


def estimate_metadata_bytes(*, block_count: int, active_allocation_count: int,
                            pointer_count: int, process_count: int,
                            stream_count: int, active_operation_count: int,
                            stream_ref_count: int, ipc_lease_count: int,
                            waiter_count: int, active_move_count: int,
                            allocator_count: int) -> int:
    return (
        block_count * BLOCK_RECORD_BYTES
        + active_allocation_count * ALLOCATION_RECORD_BYTES
        + pointer_count * POINTER_RECORD_BYTES
        + process_count * PROCESS_RECORD_BYTES
        + stream_count * STREAM_RECORD_BYTES
        + active_operation_count * ACTIVE_OP_RECORD_BYTES
        + stream_ref_count * STREAM_REF_RECORD_BYTES
        + ipc_lease_count * IPC_LEASE_RECORD_BYTES
        + waiter_count * WAITER_RECORD_BYTES
        + active_move_count * MOVE_RECORD_BYTES
        + allocator_count * ALLOCATOR_RECORD_BYTES
    )


def check_metadata_budget(metadata_bytes: int, capacity_bytes: int,
                          config: CompactionConfig) -> None:
    ratio = metadata_bytes / capacity_bytes if capacity_bytes else 1.0
    if ratio > config.metadata_budget_ratio:
        raise GpuCompactionError(
            f"metadata overhead {metadata_bytes} bytes "
            f"({ratio:.3%}) exceeds budget "
            f"{config.metadata_budget_ratio:.1%}"
        )

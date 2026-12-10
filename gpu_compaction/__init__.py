"""Safe GPU memory-pool compaction planner and reference coordinator.

The package is a metadata-level reference implementation.  It models the
ownership, stream/IPC leases, cancellation and crash reclamation rules that
a production CUDA runtime must enforce.  It does not require a GPU or CUDA
toolkit.
"""

from .model import (
    BlockState,
    CompactionConfig,
    CompactionPlan,
    DevicePointer,
    GpuCompactionError,
    IpcLease,
    MemoryBlock,
    MoveDirective,
    MoveSession,
    MoveStatus,
    OutOfMemoryError,
    OwnershipConflict,
    BlockPinnedError,
    RequestRecord,
    SafetyInvariantError,
    StreamOperation,
    mib,
)
from .planner import CompactionPlanner, CompactionSnapshot, BlockView
from .registry import ReferenceRegistry
from .pool import MemoryPool
from .coordinator import GpuMemoryCoordinator, Allocator

__all__ = [
    "Allocator",
    "BlockState",
    "BlockView",
    "BlockPinnedError",
    "CompactionConfig",
    "CompactionPlan",
    "CompactionPlanner",
    "CompactionSnapshot",
    "DevicePointer",
    "GpuMemoryCoordinator",
    "GpuCompactionError",
    "IpcLease",
    "MemoryBlock",
    "MemoryPool",
    "MoveDirective",
    "MoveSession",
    "MoveStatus",
    "OutOfMemoryError",
    "OwnershipConflict",
    "ReferenceRegistry",
    "RequestRecord",
    "SafetyInvariantError",
    "StreamOperation",
    "mib",
]

"""Core domain objects and error types."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


def mib(value: float) -> int:
    """Convert MiB to bytes."""
    return int(round(value * 1024 * 1024))


class GpuCompactionError(Exception):
    """Base class for all planner/coordinator failures."""


class OwnershipConflict(GpuCompactionError):
    """A block transition violated the single-owner CAS protocol."""


class OutOfMemoryError(GpuCompactionError):
    """No contiguous free extent can satisfy a request."""

    def __init__(self, requested_bytes: int, total_free_bytes: int,
                 largest_free_bytes: int):
        self.requested_bytes = requested_bytes
        self.total_free_bytes = total_free_bytes
        self.largest_free_bytes = largest_free_bytes
        super().__init__(
            f"OOM: requested={requested_bytes} total_free={total_free_bytes} "
            f"largest_free={largest_free_bytes}"
        )


class BlockPinnedError(GpuCompactionError):
    """A move cannot commit or a source cannot be reused because leases remain."""


class SafetyInvariantError(GpuCompactionError):
    """A data/pointer/ownership invariant was violated."""


class InvalidStateError(GpuCompactionError):
    """An operation is invalid for the current object state."""


class BlockState(str, Enum):
    FREE = "free"
    ALLOCATED = "allocated"
    MOVING = "moving"
    MOVE_TARGET = "move_target"


class OperationState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class LeaseState(str, Enum):
    ACTIVE = "active"
    RELEASED = "released"


class RequestStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    CANCELLED = "cancelled"
    FAILED_OOM = "failed_oom"


class MoveStatus(str, Enum):
    PLANNED = "planned"
    COPYING = "copying"
    DRAINING = "draining"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ProcessStatus(str, Enum):
    ALIVE = "alive"
    DEAD = "dead"


class IdFactory:
    """Deterministic-ish process-local identifier generator."""

    def __init__(self) -> None:
        self._counters: Dict[str, int] = {}

    def next(self, kind: str) -> str:
        value = self._counters.get(kind, 0) + 1
        self._counters[kind] = value
        return f"{kind}-{value:06d}"


@dataclass
class MemoryBlock:
    """A contiguous physical extent.

    A block is the CAS-owned unit of memory.  At every stable instant it has
    at most one allocation owner.  ``MOVING`` and ``MOVE_TARGET`` are owned by
    exactly one move session and can never be returned by an allocator.
    """

    id: str
    start: int
    size: int
    state: BlockState = BlockState.FREE
    epoch: int = 0
    allocation_id: Optional[str] = None
    owner_pid: Optional[str] = None
    allocator_id: Optional[str] = None
    move_id: Optional[str] = None
    checksum: Optional[int] = None

    @property
    def end(self) -> int:
        return self.start + self.size

    def contains_address(self, address: int) -> bool:
        return self.start <= address < self.end


@dataclass
class DevicePointer:
    """A published device pointer mapping to the current physical block."""

    id: str
    allocation_id: str
    block_id: str
    address: int
    owner_pid: str
    version: int = 1


@dataclass
class Allocation:
    id: str
    size: int
    block_id: str
    pointer_id: str
    owner_pid: str
    allocator_id: str
    request_id: Optional[str] = None
    model_generation: Optional[str] = None
    state: str = "active"  # active | release_pending | released
    checksum: int = 0
    created_ms: float = 0.0
    released_ms: Optional[float] = None


@dataclass
class ProcessInfo:
    pid: str
    status: ProcessStatus = ProcessStatus.ALIVE
    last_heartbeat_ms: float = 0.0
    heartbeat_timeout_ms: float = 5000.0
    stream_ids: List[str] = field(default_factory=list)
    allocation_ids: List[str] = field(default_factory=list)


@dataclass
class StreamInfo:
    id: str
    pid: str


@dataclass
class StreamOperation:
    id: str
    stream_id: str
    allocation_id: str
    block_id: str
    request_id: Optional[str] = None
    kind: str = "kernel"  # kernel | async_copy
    access: str = "read"  # read | write
    state: OperationState = OperationState.RUNNING
    created_ms: float = 0.0
    started_ms: float = 0.0
    finish_at_ms: float = 0.0
    duration_ms: float = 0.0
    ref_id: Optional[str] = None
    observed_checksum: Optional[int] = None


@dataclass
class StreamRef:
    id: str
    stream_id: str
    operation_id: str
    block_id: str
    allocation_id: str
    status: LeaseState = LeaseState.ACTIVE


@dataclass
class IpcLease:
    id: str
    handle_id: str
    allocation_id: str
    block_id: str
    exporter_pid: str
    holder_pid: str
    state: LeaseState = LeaseState.ACTIVE
    created_ms: float = 0.0
    closed_ms: Optional[float] = None


@dataclass
class AllocationWaiter:
    id: str
    request_id: str
    pid: str
    size: int
    created_ms: float
    priority: int = 0
    cancelled: bool = False


@dataclass
class RequestRecord:
    id: str
    pid: str
    size: int
    arrival_ms: float
    status: RequestStatus = RequestStatus.WAITING
    stream_id: Optional[str] = None
    allocation_id: Optional[str] = None
    waiter_id: Optional[str] = None
    started_ms: Optional[float] = None
    completed_ms: Optional[float] = None
    cancelled_ms: Optional[float] = None
    fail_reason: Optional[str] = None


@dataclass(frozen=True)
class CompactionConfig:
    max_pause_ms: float = 100.0
    critical_switch_ms: float = 0.25
    copy_bandwidth_mib_per_ms: float = 512.0
    max_steps: int = 128
    metadata_budget_ratio: float = 0.05


@dataclass(frozen=True)
class MoveDirective:
    source_block_id: str
    destination_start: int
    size: int
    copy_ms: float
    critical_ms: float
    pause_ms: float
    reason: str


@dataclass
class CompactionPlan:
    success: bool
    need_bytes: int
    steps: List[MoveDirective] = field(default_factory=list)
    initial_largest_free_bytes: int = 0
    final_largest_free_bytes: int = 0
    total_copy_bytes: int = 0
    estimated_copy_ms: float = 0.0
    estimated_total_ms: float = 0.0
    max_pause_ms: float = 0.0
    blocked: List[Dict[str, Any]] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


@dataclass
class MoveSession:
    id: str
    directive: MoveDirective
    source_block_id: str
    destination_start: int
    destination_block_id: Optional[str]
    allocation_id: str
    status: MoveStatus = MoveStatus.PLANNED
    created_ms: float = 0.0
    copy_finished_ms: Optional[float] = None
    committed_ms: Optional[float] = None
    error: Optional[str] = None

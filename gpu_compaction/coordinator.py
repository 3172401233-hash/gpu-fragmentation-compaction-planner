"""Coordinator connecting the pool, planner, leases, requests and reaper."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional

from .metrics import check_metadata_budget, estimate_metadata_bytes
from .model import (
    Allocation,
    AllocationWaiter,
    BlockPinnedError,
    BlockState,
    CompactionConfig,
    CompactionPlan,
    DevicePointer,
    GpuCompactionError,
    IpcLease,
    IdFactory,
    InvalidStateError,
    MemoryBlock,
    MoveDirective,
    MoveSession,
    MoveStatus,
    OperationState,
    OutOfMemoryError,
    ProcessInfo,
    ProcessStatus,
    RequestRecord,
    RequestStatus,
    StreamInfo,
    StreamOperation,
    StreamRef,
)
from .planner import BlockView, CompactionPlanner, CompactionSnapshot
from .pool import MemoryPool
from .registry import ReferenceRegistry


@dataclass
class AllocationHandle:
    allocation: Allocation
    pointer: DevicePointer
    block: MemoryBlock

    @property
    def id(self) -> str:
        return self.allocation.id


@dataclass
class SubmissionResult:
    request: RequestRecord
    handle: Optional[AllocationHandle] = None
    waiter: Optional[AllocationWaiter] = None
    plan: Optional[CompactionPlan] = None
    error: Optional[Exception] = None


@dataclass
class ReleaseResult:
    allocation_id: str
    released: bool
    pending: bool
    refs: int


class GpuMemoryCoordinator:
    """Thread-safe metadata coordinator for the safe compaction protocol."""

    def __init__(self, capacity_bytes: int,
                 config: Optional[CompactionConfig] = None,
                 clock_ms: float = 0.0):
        self.config = config or CompactionConfig()
        self.capacity_bytes = capacity_bytes
        self.pool = MemoryPool(capacity_bytes)
        self.registry = ReferenceRegistry()
        self.ids = IdFactory()
        self.clock_ms = float(clock_ms)

        self.allocations: Dict[str, Allocation] = {}
        self.pointers: Dict[str, DevicePointer] = {}
        self.processes: Dict[str, ProcessInfo] = {}
        self.streams: Dict[str, StreamInfo] = {}
        self.operations: Dict[str, StreamOperation] = {}
        self.requests: Dict[str, RequestRecord] = {}
        self.waiters: deque[AllocationWaiter] = deque()
        self.moves: Dict[str, MoveSession] = {}
        self.allocator_ids: set[str] = set()
        self.pending_releases: Dict[str, str] = {}

        self.move_count = 0
        self.total_moved_bytes = 0
        self.max_observed_pause_ms = 0.0

    @property
    def lock(self):
        return self.pool.lock

    def advance(self, milliseconds: float) -> None:
        if milliseconds < 0:
            raise ValueError("clock cannot move backwards")
        self.clock_ms += float(milliseconds)

    def register_allocator(self, allocator_id: str) -> None:
        with self.lock:
            self.allocator_ids.add(allocator_id)

    def register_process(self, pid: str,
                          heartbeat_timeout_ms: float = 5000.0) -> ProcessInfo:
        with self.lock:
            process = self.processes.get(pid)
            if process is None:
                process = ProcessInfo(
                    pid=pid,
                    last_heartbeat_ms=self.clock_ms,
                    heartbeat_timeout_ms=heartbeat_timeout_ms,
                )
                self.processes[pid] = process
            else:
                process.heartbeat_timeout_ms = heartbeat_timeout_ms
            return process

    def heartbeat(self, pid: str, now_ms: Optional[float] = None) -> None:
        with self.lock:
            process = self.processes[pid]
            process.last_heartbeat_ms = (
                self.clock_ms if now_ms is None else float(now_ms)
            )
            process.status = ProcessStatus.ALIVE

    def register_stream(self, stream_id: str, pid: str) -> StreamInfo:
        with self.lock:
            self._ensure_process_locked(pid)
            stream = StreamInfo(id=stream_id, pid=pid)
            self.streams[stream_id] = stream
            process = self.processes[pid]
            if stream_id not in process.stream_ids:
                process.stream_ids.append(stream_id)
            return stream

    def _ensure_process_locked(self, pid: str) -> ProcessInfo:
        process = self.processes.get(pid)
        if process is None:
            process = ProcessInfo(pid=pid, last_heartbeat_ms=self.clock_ms)
            self.processes[pid] = process
        return process

    def _ensure_stream_locked(self, stream_id: str, pid: str) -> StreamInfo:
        stream = self.streams.get(stream_id)
        if stream is None:
            return self.register_stream(stream_id, pid)
        return stream

    def metadata_bytes(self) -> int:
        active_allocations = sum(
            1 for allocation in self.allocations.values()
            if allocation.state != "released"
        )
        active_operations = sum(
            1 for operation in self.operations.values()
            if operation.state in (OperationState.QUEUED, OperationState.RUNNING)
        )
        active_moves = sum(
            1 for move in self.moves.values()
            if move.status not in (MoveStatus.COMPLETED, MoveStatus.FAILED,
                                    MoveStatus.CANCELLED)
        )
        active_waiters = sum(1 for waiter in self.waiters if not waiter.cancelled)
        return estimate_metadata_bytes(
            block_count=len(self.pool.blocks),
            active_allocation_count=active_allocations,
            pointer_count=len(self.pointers),
            process_count=len(self.processes),
            stream_count=len(self.streams),
            active_operation_count=active_operations,
            stream_ref_count=len(self.registry.stream_refs),
            ipc_lease_count=len(self.registry.ipc_leases),
            waiter_count=active_waiters,
            active_move_count=active_moves,
            allocator_count=len(self.allocator_ids),
        )

    def check_metadata_budget(self) -> int:
        metadata = self.metadata_bytes()
        check_metadata_budget(metadata, self.capacity_bytes, self.config)
        return metadata

    def snapshot(self) -> CompactionSnapshot:
        blocks = [
            BlockView(
                id=block.id,
                start=block.start,
                size=block.size,
                state=block.state.value,
                allocation_id=block.allocation_id,
                stream_refs=self.registry.stream_ref_count(block.id),
                ipc_refs=self.registry.ipc_ref_count(block.id),
                epoch=block.epoch,
            )
            for block in self.pool.sorted_blocks()
        ]
        return CompactionSnapshot(
            capacity_bytes=self.capacity_bytes,
            blocks=blocks,
            metadata_bytes=self.metadata_bytes(),
        )

    def plan_compaction(self, need_bytes: int,
                        config: Optional[CompactionConfig] = None) -> CompactionPlan:
        planner = CompactionPlanner(config or self.config)
        return planner.plan(self.snapshot(), need_bytes)

    def allocate(self, *, pid: str, size: int,
                 allocator_id: str = "coordinator-default",
                 request_id: Optional[str] = None,
                 stream_id: Optional[str] = None,
                 model_generation: Optional[str] = None,
                 pointer_id: Optional[str] = None,
                 checksum: Optional[int] = None) -> AllocationHandle:
        with self.lock:
            self.allocator_ids.add(allocator_id)
            process = self._ensure_process_locked(pid)
            if process.status == ProcessStatus.DEAD:
                raise InvalidStateError(f"process {pid} is dead")
            if stream_id is not None:
                self._ensure_stream_locked(stream_id, pid)

            allocation_id = self.ids.next("alloc")
            block = self.pool.allocate_extent(
                size,
                allocator_id=allocator_id,
                owner_pid=pid,
                allocation_id=allocation_id,
            )
            if checksum is not None:
                block.checksum = checksum

            pointer = DevicePointer(
                id=pointer_id or self.ids.next("ptr"),
                allocation_id=allocation_id,
                block_id=block.id,
                address=block.start,
                owner_pid=pid,
                version=1,
            )
            allocation = Allocation(
                id=allocation_id,
                size=block.size,
                block_id=block.id,
                pointer_id=pointer.id,
                owner_pid=pid,
                allocator_id=allocator_id,
                request_id=request_id,
                model_generation=model_generation,
                checksum=checksum if checksum is not None else 0,
                created_ms=self.clock_ms,
            )
            self.allocations[allocation_id] = allocation
            self.pointers[pointer.id] = pointer
            if allocation_id not in process.allocation_ids:
                process.allocation_ids.append(allocation_id)
            return AllocationHandle(allocation, pointer, block)

    def submit_request(self, request_id: str, pid: str, size: int,
                       stream_id: Optional[str] = None,
                       compact_on_oom: bool = True,
                       config: Optional[CompactionConfig] = None) -> SubmissionResult:
        with self.lock:
            if request_id in self.requests:
                raise ValueError(f"request already exists: {request_id}")
            request = RequestRecord(
                id=request_id,
                pid=pid,
                size=size,
                arrival_ms=self.clock_ms,
                stream_id=stream_id,
            )
            self.requests[request_id] = request
            compaction_plan: Optional[CompactionPlan] = None
            try:
                handle = self.allocate(
                    pid=pid, size=size, request_id=request_id,
                    stream_id=stream_id,
                )
            except OutOfMemoryError as error:
                compaction_plan = None
                handle: Optional[AllocationHandle] = None
                if compact_on_oom:
                    compaction_plan = self.compact_for(size, config=config)
                    if compaction_plan.success:
                        try:
                            handle = self.allocate(
                                pid=pid, size=size, request_id=request_id,
                                stream_id=stream_id,
                            )
                        except OutOfMemoryError as retry_error:
                            error = retry_error

                if handle is None:
                    waiter = AllocationWaiter(
                        id=self.ids.next("wait"),
                        request_id=request_id,
                        pid=pid,
                        size=size,
                        created_ms=self.clock_ms,
                    )
                    self.waiters.append(waiter)
                    request.status = RequestStatus.WAITING
                    request.waiter_id = waiter.id
                    request.fail_reason = str(error)
                    return SubmissionResult(
                        request=request, waiter=waiter,
                        plan=compaction_plan, error=error
                    )
            request.status = RequestStatus.RUNNING
            request.allocation_id = handle.allocation.id
            request.started_ms = self.clock_ms
            return SubmissionResult(request=request, handle=handle,
                                    plan=compaction_plan)

    def begin_operation(self, operation_id: str, stream_id: str,
                       allocation_id: str, *, request_id: Optional[str] = None,
                       kind: str = "kernel", access: str = "read",
                       duration_ms: float = 0.0) -> StreamOperation:
        with self.lock:
            stream = self.streams.get(stream_id)
            if stream is None:
                raise KeyError(f"unknown stream: {stream_id}")
            process = self.processes.get(stream.pid)
            if process is not None and process.status == ProcessStatus.DEAD:
                raise InvalidStateError(f"stream owner {stream.pid} is dead")
            allocation = self.allocations.get(allocation_id)
            if allocation is None or allocation.state == "released":
                raise InvalidStateError(f"allocation {allocation_id} is not active")
            block = self.pool.get(allocation.block_id)
            if block.state == BlockState.MOVING:
                raise BlockPinnedError(
                    f"block {block.id} is moving; new operation cannot bind"
                )
            if block.state != BlockState.ALLOCATED:
                raise InvalidStateError(
                    f"block {block.id} state {block.state.value}"
                )

            operation = StreamOperation(
                id=operation_id,
                stream_id=stream_id,
                allocation_id=allocation_id,
                block_id=block.id,
                request_id=request_id,
                kind=kind,
                access=access,
                state=OperationState.RUNNING,
                created_ms=self.clock_ms,
                started_ms=self.clock_ms,
                finish_at_ms=self.clock_ms + duration_ms,
                duration_ms=duration_ms,
            )
            ref = StreamRef(
                id=self.ids.next("ref"),
                stream_id=stream_id,
                operation_id=operation_id,
                block_id=block.id,
                allocation_id=allocation_id,
            )
            operation.ref_id = ref.id
            self.operations[operation_id] = operation
            self.registry.add_stream_ref(ref)
            return operation

    def complete_operation(self, operation_id: str,
                           observed_checksum: Optional[int] = None) -> StreamOperation:
        with self.lock:
            operation = self.operations.get(operation_id)
            if operation is None:
                raise KeyError(f"unknown operation: {operation_id}")
            if operation.state == OperationState.COMPLETED:
                return operation
            block = self.pool.blocks.get(operation.block_id)
            if (observed_checksum is not None and block is not None
                    and block.checksum is not None
                    and observed_checksum != block.checksum):
                raise GpuCompactionError(
                    f"operation {operation_id} observed stale/cleared content"
                )
            if operation.ref_id is not None:
                self.registry.release_stream_ref(operation.ref_id)
            operation.state = OperationState.COMPLETED
            operation.observed_checksum = observed_checksum
            self._after_reference_released_locked(operation.block_id)
            return operation

    def cancel_operation(self, operation_id: str) -> StreamOperation:
        with self.lock:
            operation = self.operations.get(operation_id)
            if operation is None:
                raise KeyError(f"unknown operation: {operation_id}")
            if operation.state in (OperationState.COMPLETED,
                                   OperationState.CANCELLED):
                operation.state = OperationState.CANCELLED
                return operation
            if operation.ref_id is not None:
                self.registry.release_stream_ref(operation.ref_id)
            operation.state = OperationState.CANCELLED
            self._after_reference_released_locked(operation.block_id)
            return operation

    def open_ipc_handle(self, handle_id: str, allocation_id: str,
                        holder_pid: str,
                        exporter_pid: Optional[str] = None) -> IpcLease:
        with self.lock:
            allocation = self.allocations.get(allocation_id)
            if allocation is None or allocation.state == "released":
                raise InvalidStateError(f"allocation {allocation_id} is not active")
            block = self.pool.get(allocation.block_id)
            if block.state != BlockState.ALLOCATED:
                raise InvalidStateError(
                    f"cannot share block in state {block.state.value}"
                )
            self._ensure_process_locked(holder_pid)
            lease = IpcLease(
                id=handle_id,
                handle_id=handle_id,
                allocation_id=allocation_id,
                block_id=block.id,
                exporter_pid=exporter_pid or allocation.owner_pid,
                holder_pid=holder_pid,
                created_ms=self.clock_ms,
            )
            self.registry.add_ipc_lease(lease)
            return lease

    def close_ipc_handle(self, handle_id: str) -> Optional[IpcLease]:
        with self.lock:
            lease = self.registry.close_ipc_lease(handle_id)
            if lease is not None:
                lease.closed_ms = self.clock_ms
                self._after_reference_released_locked(lease.block_id)
            return lease

    def release_allocation(self, allocation_id: str,
                           reason: str = "release") -> ReleaseResult:
        with self.lock:
            allocation = self.allocations.get(allocation_id)
            if allocation is None:
                raise KeyError(f"unknown allocation: {allocation_id}")
            if allocation.state == "released":
                return ReleaseResult(allocation_id, False, False, 0)
            block = self.pool.blocks.get(allocation.block_id)
            refs = self.registry.total_ref_count(block.id) if block else 0
            if refs > 0:
                allocation.state = "release_pending"
                self.pending_releases[allocation_id] = reason
                return ReleaseResult(allocation_id, False, True, refs)
            self._free_allocation_locked(allocation, reason)
            return ReleaseResult(allocation_id, True, False, 0)

    def cancel_request(self, request_id: str) -> RequestRecord:
        with self.lock:
            request = self.requests.get(request_id)
            if request is None:
                raise KeyError(f"unknown request: {request_id}")
            if request.status == RequestStatus.CANCELLED:
                return request

            if request.waiter_id is not None:
                self.waiters = deque(
                    waiter for waiter in self.waiters
                    if waiter.id != request.waiter_id
                )
                request.waiter_id = None

            for operation in list(self.operations.values()):
                if (operation.request_id == request_id
                        and operation.state in (OperationState.QUEUED,
                                                OperationState.RUNNING)):
                    self.cancel_operation(operation.id)

            if request.allocation_id is not None:
                self.release_allocation(request.allocation_id,
                                        reason="request-cancel")

            request.status = RequestStatus.CANCELLED
            request.cancelled_ms = self.clock_ms
            self._pump_waiters_locked()
            return request

    def crash_process(self, pid: str) -> Dict[str, object]:
        with self.lock:
            process = self.processes.get(pid)
            if process is None:
                raise KeyError(f"unknown process: {pid}")
            process.status = ProcessStatus.DEAD
            stream_ids = list(process.stream_ids)

            cancelled_operations: List[str] = []
            for operation in list(self.operations.values()):
                if (operation.stream_id in stream_ids
                        and operation.state in (OperationState.QUEUED,
                                                OperationState.RUNNING)):
                    self.cancel_operation(operation.id)
                    cancelled_operations.append(operation.id)

            closed_ipc: List[str] = []
            for lease in list(self.registry.ipc_leases.values()):
                if lease.holder_pid == pid:
                    self.close_ipc_handle(lease.handle_id)
                    closed_ipc.append(lease.handle_id)

            allocation_ids = list(process.allocation_ids)
            released: List[str] = []
            pending: List[str] = []
            for allocation_id in allocation_ids:
                result = self.release_allocation(allocation_id,
                                                reason="process-crash")
                if result.released:
                    released.append(allocation_id)
                elif result.pending:
                    pending.append(allocation_id)

            self._pump_waiters_locked()
            return {
                "pid": pid,
                "cancelled_operations": cancelled_operations,
                "closed_ipc_leases": closed_ipc,
                "released_allocations": released,
                "pending_allocations": pending,
            }

    def reap_dead_processes(self, now_ms: Optional[float] = None,
                           timeout_ms: Optional[float] = None) -> List[str]:
        now = self.clock_ms if now_ms is None else float(now_ms)
        reaped: List[str] = []
        with self.lock:
            for process in list(self.processes.values()):
                timeout = (process.heartbeat_timeout_ms if timeout_ms is None
                           else timeout_ms)
                if (process.status == ProcessStatus.ALIVE
                        and now - process.last_heartbeat_ms >= timeout):
                    self.crash_process(process.pid)
                    reaped.append(process.pid)
        return reaped

    def compact_for(self, need_bytes: int,
                    config: Optional[CompactionConfig] = None,
                    execute: bool = True) -> CompactionPlan:
        plan = self.plan_compaction(need_bytes, config)
        if execute and plan.success:
            for directive in plan.steps:
                self.execute_directive(directive)
        return plan

    def execute_directive(self, directive: MoveDirective) -> MoveSession:
        session = self.start_move(
            directive.source_block_id,
            destination_start=directive.destination_start,
            directive=directive,
        )
        return self.complete_move(session.id)

    def start_move(self, source_block_id: str,
                   destination_start: Optional[int] = None,
                   *, directive: Optional[MoveDirective] = None,
                   move_id: Optional[str] = None) -> MoveSession:
        with self.lock:
            source = self.pool.get(source_block_id)
            if source.state != BlockState.ALLOCATED:
                raise InvalidStateError(
                    f"source {source_block_id} state {source.state.value}"
                )
            if destination_start is None:
                fit = self.pool.find_fit(source.size)
                if fit is None:
                    from .model import OutOfMemoryError
                    raise OutOfMemoryError(
                        source.size,
                        self.pool.total_free_bytes(),
                        self.pool.largest_free_bytes(),
                    )
                destination_start = fit.start

            move_id = move_id or self.ids.next("move")
            if directive is None:
                copy_ms = (source.size / (1024 * 1024)
                           / self.config.copy_bandwidth_mib_per_ms)
                critical_ms = self.config.critical_switch_ms
                directive = MoveDirective(
                    source_block_id=source.id,
                    destination_start=destination_start,
                    size=source.size,
                    copy_ms=copy_ms,
                    critical_ms=critical_ms,
                    pause_ms=copy_ms + critical_ms,
                    reason="manual_move",
                )

            destination = self.pool.reserve_range(
                destination_start, source.size, move_id
            )
            self.pool.mark_moving(source.id, move_id)
            destination.checksum = source.checksum

            session = MoveSession(
                id=move_id,
                directive=directive,
                source_block_id=source.id,
                destination_start=destination_start,
                destination_block_id=destination.id,
                allocation_id=source.allocation_id or "",
                status=MoveStatus.COPYING,
                created_ms=self.clock_ms,
                copy_finished_ms=self.clock_ms,
            )
            self.moves[move_id] = session
            return session

    def complete_move(self, move_id: str) -> MoveSession:
        with self.lock:
            session = self.moves.get(move_id)
            if session is None:
                raise KeyError(f"unknown move: {move_id}")
            if session.status == MoveStatus.COMPLETED:
                return session
            source = self.pool.get(session.source_block_id)
            destination = self.pool.get(session.destination_block_id or "")
            refs = self.registry.total_ref_count(source.id)
            if refs > 0:
                session.status = MoveStatus.DRAINING
                raise BlockPinnedError(
                    f"move {move_id} blocked by {refs} active stream/IPC ref(s)"
                )
            if source.checksum != destination.checksum:
                session.status = MoveStatus.FAILED
                session.error = "copy checksum mismatch"
                raise SafetyInvariantError("compaction copy checksum mismatch")

            self.pool.commit_move(
                source.id, destination.id, session.allocation_id
            )
            allocation = self.allocations[session.allocation_id]
            allocation.block_id = destination.id
            for pointer in self.pointers.values():
                if pointer.allocation_id == allocation.id:
                    pointer.block_id = destination.id
                    pointer.address = destination.start
                    pointer.version += 1

            session.status = MoveStatus.COMPLETED
            session.committed_ms = self.clock_ms
            session.destination_block_id = destination.id
            self.move_count += 1
            self.total_moved_bytes += session.directive.size
            self.max_observed_pause_ms = max(
                self.max_observed_pause_ms, session.directive.pause_ms
            )
            self._pump_waiters_locked()
            return session

    def cancel_move(self, move_id: str) -> MoveSession:
        with self.lock:
            session = self.moves[move_id]
            self.pool.rollback_move(
                session.source_block_id,
                session.destination_block_id or "",
                session.id,
            )
            session.status = MoveStatus.CANCELLED
            return session

    def _free_allocation_locked(self, allocation: Allocation,
                                reason: str) -> None:
        block = self.pool.get(allocation.block_id)
        if block.state == BlockState.ALLOCATED and block.allocation_id == allocation.id:
            self.pool.release_allocated(
                block.id, expected_allocation_id=allocation.id
            )
        for pointer_id in [
            pointer.id for pointer in self.pointers.values()
            if pointer.allocation_id == allocation.id
        ]:
            del self.pointers[pointer_id]
        allocation.state = "released"
        allocation.released_ms = self.clock_ms
        self.pending_releases.pop(allocation.id, None)
        process = self.processes.get(allocation.owner_pid)
        if process is not None and allocation.id in process.allocation_ids:
            process.allocation_ids.remove(allocation.id)
        self._pump_waiters_locked()

    def _after_reference_released_locked(self, block_id: str) -> None:
        for allocation in list(self.allocations.values()):
            if (allocation.state == "release_pending"
                    and allocation.block_id == block_id
                    and self.registry.total_ref_count(block_id) == 0):
                self._free_allocation_locked(
                    allocation, reason=self.pending_releases.get(allocation.id,
                                                                 "lease_release")
                )

    def _pump_waiters_locked(self) -> List[tuple]:
        remaining: List[AllocationWaiter] = []
        allocated: List[tuple] = []
        for waiter in self.waiters:
            if waiter.cancelled:
                continue
            request = self.requests.get(waiter.request_id)
            if request is not None and request.status == RequestStatus.CANCELLED:
                continue
            try:
                handle = self.allocate(
                    pid=waiter.pid,
                    size=waiter.size,
                    allocator_id="waiter-pump",
                    request_id=waiter.request_id,
                )
            except Exception:
                remaining.append(waiter)
                continue
            if request is not None:
                request.status = RequestStatus.RUNNING
                request.allocation_id = handle.allocation.id
                request.waiter_id = None
                request.started_ms = self.clock_ms
            allocated.append((waiter, handle))
        self.waiters = deque(remaining)
        return allocated

    def pump_waiters(self) -> List[tuple]:
        with self.lock:
            return self._pump_waiters_locked()

    def validate_invariants(self) -> Dict[str, int]:
        with self.lock:
            self.pool.validate_layout()
            owner_to_block: Dict[str, str] = {}
            for allocation in self.allocations.values():
                if allocation.state == "released":
                    continue
                block = self.pool.blocks.get(allocation.block_id)
                if block is None:
                    raise GpuCompactionError(
                        f"allocation {allocation.id} points to missing block"
                    )
                if block.state == BlockState.FREE:
                    raise GpuCompactionError(
                        f"allocation {allocation.id} owns free block {block.id}"
                    )
                if allocation.id in owner_to_block:
                    raise GpuCompactionError(
                        f"allocation {allocation.id} has two blocks"
                    )
                if block.allocation_id not in (None, allocation.id):
                    raise GpuCompactionError(
                        f"block {block.id} has conflicting owner "
                        f"{block.allocation_id}"
                    )
                owner_to_block[allocation.id] = block.id

            for pointer in self.pointers.values():
                allocation = self.allocations.get(pointer.allocation_id)
                if allocation is None or allocation.state == "released":
                    raise GpuCompactionError(
                        f"pointer {pointer.id} has no active allocation"
                    )
                if pointer.block_id != allocation.block_id:
                    raise GpuCompactionError(
                        f"pointer {pointer.id} is stale: "
                        f"{pointer.block_id} != {allocation.block_id}"
                    )

            for ref in self.registry.all_stream_refs():
                block = self.pool.blocks.get(ref.block_id)
                if block is None or block.state == BlockState.FREE:
                    raise GpuCompactionError(
                        f"stream ref {ref.id} pins missing/free block"
                    )
                operation = self.operations.get(ref.operation_id)
                if operation is None or operation.ref_id != ref.id:
                    raise GpuCompactionError(
                        f"stream ref {ref.id} has no matching operation"
                    )

            for lease in self.registry.all_ipc_leases():
                block = self.pool.blocks.get(lease.block_id)
                if block is None or block.state == BlockState.FREE:
                    raise GpuCompactionError(
                        f"IPC lease {lease.id} pins missing/free block"
                    )

            for operation in self.operations.values():
                if operation.state == OperationState.RUNNING:
                    if not operation.ref_id or operation.ref_id not in \
                            self.registry.stream_refs:
                        raise GpuCompactionError(
                            f"running operation {operation.id} has no stream ref"
                        )

            metadata = self.check_metadata_budget()
            return {
                "blocks": len(self.pool.blocks),
                "allocations": sum(
                    1 for item in self.allocations.values()
                    if item.state != "released"
                ),
                "pointers": len(self.pointers),
                "stream_refs": len(self.registry.stream_refs),
                "ipc_leases": len(self.registry.ipc_leases),
                "waiters": len(self.waiters),
                "active_moves": sum(
                    1 for move in self.moves.values()
                    if move.status not in (MoveStatus.COMPLETED,
                                           MoveStatus.FAILED,
                                           MoveStatus.CANCELLED)
                ),
                "metadata_bytes": metadata,
            }


class Allocator:
    """Independent allocation front-end sharing the authoritative coordinator."""

    def __init__(self, coordinator: GpuMemoryCoordinator, allocator_id: str):
        self.coordinator = coordinator
        self.allocator_id = allocator_id
        coordinator.register_allocator(allocator_id)

    def allocate(self, *, pid: str, size: int,
                 request_id: Optional[str] = None,
                 stream_id: Optional[str] = None,
                 model_generation: Optional[str] = None) -> AllocationHandle:
        return self.coordinator.allocate(
            pid=pid,
            size=size,
            allocator_id=self.allocator_id,
            request_id=request_id,
            stream_id=stream_id,
            model_generation=model_generation,
        )

    def release(self, allocation_id: str,
                reason: str = "allocator-release") -> ReleaseResult:
        return self.coordinator.release_allocation(allocation_id, reason=reason)

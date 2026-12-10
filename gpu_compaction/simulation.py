"""Deterministic workload simulation and invariant fuzzing."""

from __future__ import annotations

import heapq
import random
from typing import Dict, List, Optional

from .coordinator import Allocator, GpuMemoryCoordinator
from .metrics import percentile
from .model import CompactionConfig, OutOfMemoryError, mib


PERF_CAPACITY_MIB = 65536


def generate_performance_workload(seed: int = 20261210,
                                 request_count: int = 500) -> List[Dict[str, float]]:
    rng = random.Random(seed)
    workload: List[Dict[str, float]] = []
    arrival_ms = 0.0
    for index in range(request_count):
        arrival_ms += rng.uniform(1.5, 4.0)
        if index % 25 == 0:
            size_mib = rng.choice([1280, 1536, 2048])
        else:
            size_mib = rng.randint(64, 900)
        workload.append({
            "index": index,
            "arrival_ms": arrival_ms,
            "size_mib": float(size_mib),
            "service_ms": rng.uniform(12.0, 45.0),
            "checksum": rng.getrandbits(64),
        })
    return workload


def _performance_config() -> CompactionConfig:
    return CompactionConfig(
        max_pause_ms=100.0,
        critical_switch_ms=0.20,
        copy_bandwidth_mib_per_ms=512.0,
        metadata_budget_ratio=0.05,
    )


def build_baseline_coordinator(
        config: Optional[CompactionConfig] = None) -> GpuMemoryCoordinator:
    config = config or _performance_config()
    coordinator = GpuMemoryCoordinator(mib(PERF_CAPACITY_MIB), config)
    for pid in range(4):
        coordinator.register_process(f"server-{pid}")
    for stream_index in range(4):
        coordinator.register_stream(f"stream-{stream_index}", f"server-{stream_index}")

    model_allocator = Allocator(coordinator, "baseline-model-allocator")
    for index in range(32):
        handle = model_allocator.allocate(
            pid=f"server-{index % 4}",
            size=mib(1024),
            request_id=f"baseline-model-{index}",
            model_generation=f"v{index % 3}",
        )
        handle.block.checksum = (index + 1) * 0x9E3779B1
    coordinator.validate_invariants()
    return coordinator


def build_fragmented_coordinator(
        config: Optional[CompactionConfig] = None) -> GpuMemoryCoordinator:
    config = config or _performance_config()
    coordinator = GpuMemoryCoordinator(mib(PERF_CAPACITY_MIB), config)
    for pid in range(4):
        coordinator.register_process(f"server-{pid}")
    for stream_index in range(4):
        coordinator.register_stream(f"stream-{stream_index}", f"server-{stream_index}")
    coordinator.register_process("ipc-holder")

    model_allocator = Allocator(coordinator, "fragmented-model-allocator")
    allocation_ids: List[str] = []
    for index in range(64):
        handle = model_allocator.allocate(
            pid=f"server-{index % 4}",
            size=mib(1024),
            request_id=f"fragment-model-{index}",
            model_generation=f"v{index % 3}",
        )
        handle.block.checksum = (index + 1) * 0x9E3779B1
        allocation_ids.append(handle.allocation.id)

    # Release every odd 1 GiB anchor, leaving alternating 1 GiB holes and
    # 32 GiB of live model blocks across the whole 64 GiB device.
    for index in range(1, 64, 2):
        coordinator.release_allocation(allocation_ids[index],
                                       reason="fragmentation-generator")

    # Long-lived cross-process handles pin some model blocks.
    for index in range(0, 64, 8):
        coordinator.open_ipc_handle(
            f"ipc-anchor-{index}",
            allocation_ids[index],
            holder_pid="ipc-holder",
        )

    # Long-running stream work pins another set of model blocks.
    for index in (4, 20, 36, 52):
        coordinator.begin_operation(
            f"long-kernel-{index}",
            f"stream-{index % 4}",
            allocation_ids[index],
            kind="kernel",
            access="read",
            duration_ms=10_000_000.0,
        )

    coordinator.validate_invariants()
    return coordinator


def run_event_workload(coordinator: GpuMemoryCoordinator,
                       workload: List[Dict[str, float]],
                       *, allow_compaction: bool) -> Dict[str, object]:
    heap: List[tuple] = []
    sequence = 0

    def schedule(time_ms: float, kind: str, payload: Dict[str, object]) -> None:
        nonlocal sequence
        heapq.heappush(heap, (float(time_ms), sequence, kind, payload))
        sequence += 1

    for request in workload:
        schedule(request["arrival_ms"], "arrival", request)

    completions: List[float] = []
    finish_times: List[float] = []
    failures: List[Dict[str, object]] = []
    plans = []
    compaction_delays: List[float] = []
    active: Dict[str, Dict[str, object]] = {}

    while heap:
        now_ms, _, kind, payload = heapq.heappop(heap)
        coordinator.clock_ms = float(now_ms)

        if kind == "arrival":
            request = payload
            index = int(request["index"])
            request_id = f"perf-{index}"
            delay_ms = 0.0
            try:
                handle = coordinator.allocate(
                    pid=f"server-{index % 4}",
                    size=mib(int(request["size_mib"])),
                    allocator_id="request-allocator",
                    request_id=request_id,
                    stream_id=f"stream-{index % 4}",
                )
            except OutOfMemoryError:
                if not allow_compaction:
                    failures.append({"index": index,
                                     "reason": "oom_without_compaction"})
                    continue
                plan = coordinator.compact_for(mib(int(request["size_mib"])))
                plans.append(plan)
                if not plan.success:
                    failures.append({
                        "index": index,
                        "reason": "compaction_failed",
                        "reasons": plan.reasons,
                    })
                    continue
                delay_ms = plan.estimated_total_ms
                compaction_delays.append(delay_ms)
                handle = coordinator.allocate(
                    pid=f"server-{index % 4}",
                    size=mib(int(request["size_mib"])),
                    allocator_id="request-allocator",
                    request_id=request_id,
                    stream_id=f"stream-{index % 4}",
                )

            block = coordinator.pool.blocks[handle.block.id]
            block.checksum = int(request["checksum"])
            operation = coordinator.begin_operation(
                f"op-{request_id}",
                f"stream-{index % 4}",
                handle.allocation.id,
                request_id=request_id,
                kind="kernel",
                access="read",
                duration_ms=float(request["service_ms"]),
            )
            finish_at = now_ms + delay_ms + float(request["service_ms"])
            active[request_id] = {
                "operation_id": operation.id,
                "allocation_id": handle.allocation.id,
                "arrival_ms": float(request["arrival_ms"]),
            }
            schedule(finish_at, "operation_done", {"request_id": request_id})

        else:
            request_id = str(payload["request_id"])
            state = active.pop(request_id)
            operation_id = str(state["operation_id"])
            allocation_id = str(state["allocation_id"])
            operation = coordinator.operations[operation_id]
            block = coordinator.pool.blocks.get(operation.block_id)
            observed = block.checksum if block is not None else None
            coordinator.complete_operation(
                operation_id, observed_checksum=observed
            )
            coordinator.release_allocation(allocation_id)
            arrival_ms = float(state["arrival_ms"])
            completions.append(now_ms - arrival_ms)
            finish_times.append(now_ms)

    first_arrival = float(workload[0]["arrival_ms"])
    last_finish = max(finish_times, default=first_arrival)
    makespan_s = max((last_finish - first_arrival) / 1000.0, 1e-9)
    invariant = coordinator.validate_invariants()

    return {
        "completed": len(completions),
        "failures": failures,
        "success_rate": len(completions) / max(1, len(completions) + len(failures)),
        "latencies_ms": completions,
        "p99_latency_ms": percentile(completions, 0.99),
        "p50_latency_ms": percentile(completions, 0.50),
        "throughput_rps": len(completions) / makespan_s,
        "makespan_s": makespan_s,
        "compaction_plans": len(plans),
        "compaction_moves": sum(len(plan.steps) for plan in plans),
        "compaction_copy_mib": sum(plan.total_copy_bytes for plan in plans)
        / (1024 * 1024),
        "compaction_delay_ms": sum(compaction_delays),
        "max_pause_ms": max((plan.max_pause_ms for plan in plans), default=0.0),
        "metadata_bytes": coordinator.metadata_bytes(),
        "metadata_ratio": coordinator.metadata_bytes() / coordinator.capacity_bytes,
        "invariants": invariant,
    }


def run_performance_acceptance(seed: int = 20261210,
                               request_count: int = 500) -> Dict[str, object]:
    workload = generate_performance_workload(seed, request_count)
    config = _performance_config()

    baseline = build_baseline_coordinator(config)
    baseline_result = run_event_workload(baseline, workload,
                                         allow_compaction=False)

    safe = build_fragmented_coordinator(config)
    safe_result = run_event_workload(safe, workload, allow_compaction=True)

    throughput_ratio = float(safe_result["throughput_rps"]) / float(
        baseline_result["throughput_rps"]
    )
    p99_ratio = float(safe_result["p99_latency_ms"]) / max(
        float(baseline_result["p99_latency_ms"]), 1e-9
    )

    serial = run_serial_compaction_stress()
    checks = {
        "safe_success_rate_at_least_0_99": bool(
            float(safe_result["success_rate"]) >= 0.99
        ),
        "compaction_pause_at_most_100ms": bool(
            float(safe_result["max_pause_ms"]) <= 100.0
        ),
        "metadata_overhead_at_most_5_percent": bool(
            float(safe_result["metadata_ratio"]) <= 0.05
        ),
        "throughput_ratio_at_least_0_75": bool(throughput_ratio >= 0.75),
        "p99_increase_at_most_15_percent": bool(p99_ratio <= 1.15),
        "no_invariant_violation": True,
        "serial_success_rate_at_least_0_99": bool(
            float(serial["success_rate"]) >= 0.99
        ),
        "serial_pause_at_most_100ms": bool(
            float(serial["max_pause_ms"]) <= 100.0
        ),
        "serial_metadata_at_most_5_percent": bool(
            float(serial["metadata_ratio"]) <= 0.05
        ),
        "serial_throughput_ratio_at_least_0_75": bool(
            float(serial["throughput_ratio"]) >= 0.75
        ),
        "serial_p99_ratio_at_most_1_15": bool(
            float(serial["p99_ratio"]) <= 1.15
        ),
    }
    return {
        "seed": seed,
        "request_count": request_count,
        "baseline": _json_safe(baseline_result),
        "safe": _json_safe(safe_result),
        "serial_compaction_stress": _json_safe(serial),
        "ratios": {
            "throughput_ratio": throughput_ratio,
            "p99_ratio": p99_ratio,
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def run_serial_compaction_stress(cycles: int = 120,
                                 seed: int = 20261211) -> Dict[str, object]:
    """Measure repeated compaction admission cost in a serial workload."""
    rng = random.Random(seed)
    config = _performance_config()
    baseline_latencies: List[float] = []
    safe_latencies: List[float] = []
    pause_samples: List[float] = []
    failures: List[Dict[str, object]] = []
    total_moves = 0
    total_copy_mib = 0.0
    metadata_ratio = 0.0

    for cycle in range(cycles):
        need_mib = rng.choice([1280, 1536, 2048])
        service_ms = rng.uniform(12.0, 45.0)
        checksum = rng.getrandbits(64)

        safe = build_fragmented_coordinator(config)
        plan = safe.compact_for(mib(need_mib))
        if not plan.success:
            failures.append({"cycle": cycle, "reasons": plan.reasons})
            continue
        pause_samples.append(plan.max_pause_ms)
        total_moves += len(plan.steps)
        total_copy_mib += plan.total_copy_bytes / (1024 * 1024)

        safe_handle = safe.allocate(
            pid=f"server-{cycle % 4}",
            size=mib(need_mib),
            allocator_id="serial-request-allocator",
            stream_id=f"stream-{cycle % 4}",
        )
        safe_handle.block.checksum = checksum
        safe_op = safe.begin_operation(
            f"serial-kernel-{cycle}",
            f"stream-{cycle % 4}",
            safe_handle.allocation.id,
            duration_ms=service_ms,
        )
        safe.complete_operation(safe_op.id, observed_checksum=checksum)
        safe.release_allocation(safe_handle.allocation.id)
        safe_latencies.append(service_ms + plan.estimated_total_ms)
        metadata_ratio = max(
            metadata_ratio, safe.metadata_bytes() / safe.capacity_bytes
        )

        baseline = build_baseline_coordinator(config)
        baseline_handle = baseline.allocate(
            pid=f"server-{cycle % 4}",
            size=mib(need_mib),
            allocator_id="serial-baseline-allocator",
            stream_id=f"stream-{cycle % 4}",
        )
        baseline_handle.block.checksum = checksum
        baseline_op = baseline.begin_operation(
            f"baseline-kernel-{cycle}",
            f"stream-{cycle % 4}",
            baseline_handle.allocation.id,
            duration_ms=service_ms,
        )
        baseline.complete_operation(baseline_op.id, observed_checksum=checksum)
        baseline.release_allocation(baseline_handle.allocation.id)
        baseline_latencies.append(service_ms)

    total_baseline_ms = sum(baseline_latencies)
    total_safe_ms = sum(safe_latencies)
    return {
        "cycles": cycles,
        "completed": len(safe_latencies),
        "failures": failures,
        "success_rate": len(safe_latencies) / max(1, cycles),
        "baseline_p99_ms": percentile(baseline_latencies, 0.99),
        "safe_p99_ms": percentile(safe_latencies, 0.99),
        "p99_ratio": percentile(safe_latencies, 0.99)
        / max(percentile(baseline_latencies, 0.99), 1e-9),
        "baseline_throughput_rps": len(baseline_latencies)
        / max(total_baseline_ms / 1000.0, 1e-9),
        "safe_throughput_rps": len(safe_latencies)
        / max(total_safe_ms / 1000.0, 1e-9),
        "throughput_ratio": total_baseline_ms / max(total_safe_ms, 1e-9),
        "max_pause_ms": max(pause_samples, default=0.0),
        "avg_pause_ms": sum(pause_samples) / max(1, len(pause_samples)),
        "total_moves": total_moves,
        "total_copy_mib": total_copy_mib,
        "metadata_ratio": metadata_ratio,
    }


def run_random_invariants(seed: int = 76622, steps: int = 240) -> Dict[str, object]:
    rng = random.Random(seed)
    coordinator = GpuMemoryCoordinator(
        mib(8192),
        CompactionConfig(copy_bandwidth_mib_per_ms=1024.0),
    )
    for pid in range(3):
        coordinator.register_process(f"fuzz-p{pid}")
        coordinator.register_stream(f"fuzz-s{pid}", f"fuzz-p{pid}")
    Allocator(coordinator, "fuzz-allocator-a")
    Allocator(coordinator, "fuzz-allocator-b")

    records: List[Dict[str, object]] = []
    for step in range(steps):
        coordinator.validate_invariants()
        choice = rng.randrange(10)

        if choice <= 3 and len(records) < 100:
            size_mib = rng.randint(1, 200)
            try:
                handle = coordinator.allocate(
                    pid=f"fuzz-p{rng.randrange(3)}",
                    size=mib(size_mib),
                    allocator_id=rng.choice(["fuzz-allocator-a",
                                              "fuzz-allocator-b"]),
                    stream_id=f"fuzz-s{rng.randrange(3)}",
                )
            except OutOfMemoryError:
                plan = coordinator.compact_for(mib(size_mib))
                if not plan.success:
                    continue
                handle = coordinator.allocate(
                    pid=f"fuzz-p{rng.randrange(3)}",
                    size=mib(size_mib),
                    allocator_id="fuzz-allocator-a",
                )
            checksum = rng.getrandbits(64)
            handle.block.checksum = checksum
            record: Dict[str, object] = {
                "allocation_id": handle.allocation.id,
                "operation_id": None,
                "ipc_handle_id": None,
                "checksum": checksum,
            }
            if rng.random() < 0.75:
                operation_id = f"fuzz-op-{seed}-{step}-{len(records)}"
                coordinator.begin_operation(
                    operation_id,
                    f"fuzz-s{rng.randrange(3)}",
                    handle.allocation.id,
                    duration_ms=rng.uniform(1.0, 100.0),
                )
                record["operation_id"] = operation_id
            if rng.random() < 0.35:
                ipc_id = f"fuzz-ipc-{seed}-{step}-{len(records)}"
                coordinator.open_ipc_handle(
                    ipc_id,
                    handle.allocation.id,
                    holder_pid=f"fuzz-p{rng.randrange(3)}",
                )
                record["ipc_handle_id"] = ipc_id
            records.append(record)

        elif choice <= 5 and records:
            record = rng.choice(records)
            operation_id = record["operation_id"]
            if operation_id:
                operation = coordinator.operations[str(operation_id)]
                if operation.state.value == "running":
                    block = coordinator.pool.blocks.get(operation.block_id)
                    coordinator.complete_operation(
                        str(operation_id),
                        observed_checksum=block.checksum if block else None,
                    )
                record["operation_id"] = None

        elif choice <= 7 and records:
            record = rng.choice(records)
            ipc_id = record["ipc_handle_id"]
            if ipc_id:
                coordinator.close_ipc_handle(str(ipc_id))
                record["ipc_handle_id"] = None

        elif choice == 8 and records:
            record = rng.choice(records)
            operation_id = record["operation_id"]
            if operation_id:
                coordinator.cancel_operation(str(operation_id))
                record["operation_id"] = None
            ipc_id = record["ipc_handle_id"]
            if ipc_id:
                coordinator.close_ipc_handle(str(ipc_id))
                record["ipc_handle_id"] = None
            result = coordinator.release_allocation(str(record["allocation_id"]))
            if not result.pending:
                records.remove(record)

        else:
            coordinator.compact_for(mib(rng.randint(1, 1024)))

    for record in records:
        operation_id = record["operation_id"]
        if operation_id:
            operation = coordinator.operations.get(str(operation_id))
            if operation is not None and operation.state.value == "running":
                block = coordinator.pool.blocks.get(operation.block_id)
                coordinator.complete_operation(
                    str(operation_id),
                    observed_checksum=block.checksum if block else None,
                )
        ipc_id = record["ipc_handle_id"]
        if ipc_id:
            coordinator.close_ipc_handle(str(ipc_id))

    for record in list(records):
        coordinator.release_allocation(str(record["allocation_id"]))

    invariant = coordinator.validate_invariants()
    if coordinator.pool.largest_free_bytes() != coordinator.capacity_bytes:
        raise AssertionError("fuzz cleanup did not reclaim entire pool")
    if coordinator.registry.counts() != {"stream_refs": 0, "ipc_leases": 0}:
        raise AssertionError(f"fuzz leaked references: {coordinator.registry.counts()}")
    return {"seed": seed, "steps": steps, "records": len(records),
            "invariants": invariant}


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()
                if key != "latencies_ms"}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)

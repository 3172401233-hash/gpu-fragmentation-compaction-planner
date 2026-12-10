"""Runnable acceptance suite for the safe compaction protocol."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Dict, List

from .coordinator import Allocator, GpuMemoryCoordinator
from .model import (
    BlockPinnedError,
    BlockState,
    CompactionConfig,
    OwnershipConflict,
    mib,
)
from .simulation import run_performance_acceptance, run_random_invariants


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_adversarial_fragmentation() -> Dict[str, object]:
    """Reproduce OOM + stale IPC/stream references + unsafe reuse."""
    coordinator = GpuMemoryCoordinator(mib(8192), CompactionConfig())
    coordinator.register_process("old-process")
    coordinator.register_process("hot-process")
    coordinator.register_process("stream-owner")
    coordinator.register_process("ipc-peer")
    coordinator.register_stream("stream-old", "old-process")
    coordinator.register_stream("stream-hot", "hot-process")
    coordinator.register_stream("stream-ref", "stream-owner")
    allocator_a = Allocator(coordinator, "allocator-A")
    allocator_b = Allocator(coordinator, "allocator-B")

    old_model = allocator_a.allocate(pid="old-process", size=mib(1024),
                                     request_id="model-old")
    old_model.block.checksum = 0x1111
    old_kernel = allocator_a.allocate(pid="old-process", size=mib(256),
                                       request_id="kernel-buffer")
    old_kernel.block.checksum = 0x2222

    hole_c = coordinator.allocate(pid="temp", size=mib(1024),
                                  allocator_id="allocator-A")

    referenced = allocator_b.allocate(
        pid="stream-owner", size=mib(256), request_id="stream-referenced",
        stream_id="stream-ref",
    )
    referenced.block.checksum = 0x4444
    coordinator.begin_operation(
        "op-referenced-address", "stream-ref", referenced.allocation.id,
        request_id="stream-referenced", kind="kernel", access="read",
        duration_ms=250.0,
    )

    hole_e = coordinator.allocate(pid="temp", size=mib(2048),
                                  allocator_id="allocator-B")

    hot_model = allocator_a.allocate(pid="hot-process", size=mib(1024),
                                     stream_id="stream-hot",
                                     request_id="model-hot-v2",
                                     model_generation="v2")
    hot_model.block.checksum = 0xCAFEBABE

    tail_hole = coordinator.allocate(pid="temp", size=mib(2560),
                                     allocator_id="allocator-B")

    # Releasing C/E/G after every separator exists creates three separated
    # holes: 1 GiB, 2 GiB and 2.5 GiB, while total free is 5.625 GiB.
    coordinator.release_allocation(hole_c.allocation.id)
    coordinator.release_allocation(hole_e.allocation.id)
    coordinator.release_allocation(tail_hole.allocation.id)

    coordinator.open_ipc_handle(
        "ipc-old-model", old_model.allocation.id, holder_pid="ipc-peer"
    )

    initial_largest = coordinator.pool.largest_free_bytes()
    plan = coordinator.plan_compaction(mib(3000))
    require(plan.success, f"planner should resolve 3 GiB request: {plan.reasons}")
    require(plan.max_pause_ms <= 100.0, "plan pause exceeds 100 ms")

    blocked_ids = {item["block_id"] for item in plan.blocked}
    require(referenced.block.id in blocked_ids,
            "stream-referenced block must be reported blocked")
    require(old_model.block.id in blocked_ids,
            "IPC-pinned block must be reported blocked")
    require(all(step.source_block_id not in blocked_ids for step in plan.steps),
            "plan selected a pinned block")

    for directive in plan.steps:
        coordinator.execute_directive(directive)
    coordinator.validate_invariants()

    require(coordinator.registry.stream_ref_count(referenced.block.id) == 1,
            "active stream reference disappeared")
    require(coordinator.registry.ipc_ref_count(old_model.block.id) == 1,
            "active IPC reference disappeared")
    require(referenced.block.state == BlockState.ALLOCATED,
            "referenced block was moved or freed")
    require(old_model.block.state == BlockState.ALLOCATED,
            "IPC block was moved or freed")

    pinned_release = coordinator.release_allocation(
        referenced.allocation.id, reason="test-attempt-reuse"
    )
    require(pinned_release.pending and pinned_release.refs == 1,
            "coordinator must defer release while stream reference exists")

    moved_allocation = coordinator.allocations[hot_model.allocation.id]
    moved_block = coordinator.pool.blocks[moved_allocation.block_id]
    require(moved_block.checksum == 0xCAFEBABE,
            "moved model content checksum changed")
    verify_op = coordinator.begin_operation(
        "verify-moved-model", "stream-hot", hot_model.allocation.id,
        kind="kernel", access="read",
    )
    coordinator.complete_operation("verify-moved-model",
                                   observed_checksum=0xCAFEBABE)

    new_request = coordinator.allocate(
        pid="new-process", size=mib(3000), allocator_id="allocator-A",
        request_id="new-inference-request", stream_id="stream-hot",
    )
    require(new_request.block.size >= mib(3000), "new request did not fit")
    coordinator.validate_invariants()

    coordinator.complete_operation("op-referenced-address",
                                   observed_checksum=0x4444)
    coordinator.close_ipc_handle("ipc-old-model")
    coordinator.release_allocation(new_request.allocation.id)
    return {
        "initial_largest_free_mib": initial_largest / (1024 * 1024),
        "plan_steps": len(plan.steps),
        "max_pause_ms": plan.max_pause_ms,
        "new_request_size_mib": new_request.allocation.size / (1024 * 1024),
        "status": "passed",
    }


def run_model_hot_switch_scenario() -> Dict[str, object]:
    coordinator = GpuMemoryCoordinator(mib(8192), CompactionConfig())
    coordinator.register_process("model-server")
    coordinator.register_process("old-ipc-peer")
    coordinator.register_stream("old-stream", "model-server")
    coordinator.register_stream("new-stream", "model-server")

    old_model = coordinator.allocate(
        pid="model-server", size=mib(2048), allocator_id="model-allocator",
        request_id="model-v1", model_generation="v1",
    )
    old_model.block.checksum = 0x11111111
    coordinator.begin_operation(
        "old-inference-kernel", "old-stream", old_model.allocation.id,
        request_id="old-request", kind="kernel", access="read", duration_ms=80.0,
    )
    coordinator.open_ipc_handle("old-model-ipc", old_model.allocation.id,
                                holder_pid="old-ipc-peer")

    coordinator.allocate(pid="filler", size=mib(1024),
                         allocator_id="model-allocator")
    hole_c = coordinator.allocate(pid="temp", size=mib(1024),
                                  allocator_id="model-allocator")
    separator_d = coordinator.allocate(pid="filler", size=mib(256),
                                       allocator_id="model-allocator")
    hole_e = coordinator.allocate(pid="temp", size=mib(1024),
                                  allocator_id="model-allocator")
    movable_f = coordinator.allocate(pid="filler", size=mib(1024),
                                     allocator_id="model-allocator")
    tail_g = coordinator.allocate(pid="temp", size=mib(1792),
                                 allocator_id="model-allocator")
    for placeholder in (hole_c, hole_e, tail_g):
        coordinator.release_allocation(placeholder.allocation.id)

    plan = coordinator.plan_compaction(mib(3072))
    require(plan.success, f"hot-switch layout compaction failed: {plan.reasons}")
    blocked_ids = {item["block_id"] for item in plan.blocked}
    require(old_model.block.id in blocked_ids,
            "old model generation with stream/IPC refs must be blocked")
    require(all(step.source_block_id != old_model.block.id
                for step in plan.steps),
            "compaction selected pinned old model")
    for directive in plan.steps:
        coordinator.execute_directive(directive)
    coordinator.validate_invariants()

    new_model = coordinator.allocate(
        pid="model-server", size=mib(3072), allocator_id="model-allocator",
        request_id="model-v2", model_generation="v2", stream_id="new-stream",
    )
    new_model.block.checksum = 0x22222222
    new_operation = coordinator.begin_operation(
        "new-inference-kernel", "new-stream", new_model.allocation.id,
        request_id="new-request", kind="kernel", access="read",
    )
    coordinator.complete_operation(new_operation.id,
                                   observed_checksum=0x22222222)

    old_operation = coordinator.operations["old-inference-kernel"]
    old_source = coordinator.pool.blocks[old_operation.block_id]
    require(old_source.checksum == 0x11111111,
            "old generation kernel observed stale/cleared model")
    coordinator.complete_operation(
        "old-inference-kernel", observed_checksum=0x11111111
    )
    pending_release = coordinator.release_allocation(old_model.allocation.id)
    require(pending_release.pending and pending_release.refs == 1,
            "old model must remain pinned by IPC after its stream drains")
    coordinator.close_ipc_handle("old-model-ipc")
    require(coordinator.allocations[old_model.allocation.id].state == "released",
            "old model generation was not reclaimed after IPC close")
    coordinator.validate_invariants()
    require(coordinator.pool.blocks[new_model.allocation.block_id].checksum
            == 0x22222222, "new model content mismatch after hot switch")
    return {
        "old_generation_reclaimed": True,
        "new_generation_bytes_mib": 3072,
        "plan_steps": len(plan.steps),
        "status": "passed",
    }

def run_lease_pin_moving_scenario() -> Dict[str, object]:
    coordinator = GpuMemoryCoordinator(mib(4096), CompactionConfig())
    coordinator.register_process("block-owner")
    coordinator.register_process("ipc-holder")
    coordinator.register_stream("owner-stream", "block-owner")

    handle = coordinator.allocate(pid="block-owner", size=mib(512),
                                  allocator_id="lease-allocator")
    source = handle.block
    allocation_id = handle.allocation.id
    source.checksum = 0x12345678
    coordinator.begin_operation("old-stream-kernel", "owner-stream",
                                allocation_id, duration_ms=100.0)
    coordinator.open_ipc_handle("persistent-ipc", allocation_id,
                                holder_pid="ipc-holder")

    session = coordinator.start_move(source.id, destination_start=mib(512))
    require(source.state == BlockState.MOVING, "source did not enter MOVING")
    target = coordinator.pool.blocks[session.destination_block_id or ""]
    require(target.state == BlockState.MOVE_TARGET, "target not reserved")

    try:
        coordinator.pool.reserve_range(source.start, source.size, "evil-reuse")
        raise AssertionError("MOVING source range was available for reservation")
    except OwnershipConflict:
        pass

    for attempt in range(2):
        try:
            coordinator.complete_move(session.id)
            raise AssertionError("move committed while references active")
        except BlockPinnedError:
            pass
        if attempt == 0:
            old_operation = coordinator.operations["old-stream-kernel"]
            old_source = coordinator.pool.blocks[old_operation.block_id]
            require(old_source.checksum == 0x12345678,
                    "old stream read moved/cleared source")
            coordinator.complete_operation(
                "old-stream-kernel", observed_checksum=0x12345678
            )

    coordinator.close_ipc_handle("persistent-ipc")
    completed = coordinator.complete_move(session.id)
    destination = coordinator.pool.blocks[completed.destination_block_id or ""]
    require(destination.start == mib(512), "destination address mismatch")
    require(destination.checksum == 0x12345678, "copy lost content")
    require(source.state == BlockState.FREE, "source not freed after drain")
    require(source.checksum is None, "old source content was not invalidated")
    require(coordinator.registry.total_ref_count(source.id) == 0,
            "references remain after move completion")

    reuse = coordinator.allocate(pid="block-owner", size=mib(512),
                                allocator_id="lease-allocator")
    require(reuse.block.id == source.id, "freed source was not reusable")
    coordinator.validate_invariants()
    return {"moved_size_mib": 512, "status": "passed"}


def run_cancellation_and_crash_scenario() -> Dict[str, object]:
    coordinator = GpuMemoryCoordinator(mib(8192), CompactionConfig())
    coordinator.register_process("cancel-owner")
    coordinator.register_process("waiter-owner")
    coordinator.register_process("dead-owner")
    coordinator.register_process("surviving-peer")
    coordinator.register_stream("cancel-stream", "cancel-owner")
    coordinator.register_stream("waiter-stream", "waiter-owner")
    coordinator.register_stream("dead-stream", "dead-owner")

    held = coordinator.allocate(pid="cancel-owner", size=mib(1024),
                                 allocator_id="A")
    cancel_submission = coordinator.submit_request(
        "req-cancel", "cancel-owner", mib(4096),
        stream_id="cancel-stream", compact_on_oom=False,
    )
    require(cancel_submission.handle is not None,
            "cancel request should allocate directly")
    cancel_handle = cancel_submission.handle
    coordinator.begin_operation("cancel-kernel", "cancel-stream",
                                cancel_handle.allocation.id,
                                request_id="req-cancel", duration_ms=50.0)
    waiter_submission = coordinator.submit_request(
        "req-wait", "waiter-owner", mib(4096),
        stream_id="waiter-stream", compact_on_oom=False,
    )
    require(waiter_submission.waiter is not None, "waiter was not queued")
    require(len(coordinator.waiters) == 1, "wait queue size mismatch")

    cancelled = coordinator.cancel_request("req-cancel")
    require(cancelled.status.value == "cancelled", "request not cancelled")
    require(coordinator.requests["req-wait"].status.value == "running",
            "waiter was not admitted after cancellation")
    require(len(coordinator.waiters) == 0, "cancelled waiter queue leaked")
    require(coordinator.allocations[cancel_handle.allocation.id].state == "released",
            "cancelled request mapping remained")
    coordinator.validate_invariants()

    crash_coordinator = GpuMemoryCoordinator(mib(8192), CompactionConfig())
    crash_coordinator.register_process("dead-owner",
                                        heartbeat_timeout_ms=1000.0)
    crash_coordinator.register_process("surviving-peer")
    crash_coordinator.register_stream("dead-stream", "dead-owner")
    local = crash_coordinator.allocate(pid="dead-owner", size=mib(1024),
                                       request_id="local")
    crash_coordinator.begin_operation("dead-kernel", "dead-stream",
                                      local.allocation.id)
    orphan = crash_coordinator.allocate(pid="dead-owner", size=mib(2048),
                                        request_id="orphan-ipc")
    crash_coordinator.open_ipc_handle("remote-orphan", orphan.allocation.id,
                                      holder_pid="surviving-peer")
    timed = crash_coordinator.allocate(pid="dead-owner", size=mib(512),
                                       request_id="heartbeat-timeout")
    crash_coordinator.processes["dead-owner"].last_heartbeat_ms = 0.0
    crash_coordinator.clock_ms = 2000.0
    reaped = crash_coordinator.reap_dead_processes(now_ms=2000.0)
    require(reaped == ["dead-owner"], f"unexpected reaped processes: {reaped}")
    require(crash_coordinator.allocations[local.allocation.id].state == "released",
            "dead process local mapping leaked")
    require(crash_coordinator.allocations[timed.allocation.id].state == "released",
            "heartbeat-timeout mapping leaked")
    require(crash_coordinator.allocations[orphan.allocation.id].state
            == "release_pending", "IPC orphan was forcibly reused")
    require(crash_coordinator.registry.ipc_ref_count(orphan.block.id) == 1,
            "remote IPC lease lost")

    crash_coordinator.close_ipc_handle("remote-orphan")
    require(crash_coordinator.allocations[orphan.allocation.id].state == "released",
            "IPC orphan not reclaimed after holder close")
    crash_coordinator.validate_invariants()
    require(crash_coordinator.pool.largest_free_bytes()
            == crash_coordinator.capacity_bytes,
            "crash cleanup did not reclaim all memory")

    return {"cancellation_waiter_admitted": True,
            "crash_reaped": reaped, "ipc_orphan_reclaimed": True,
            "status": "passed"}


def run_dual_allocator_contention() -> Dict[str, object]:
    coordinator = GpuMemoryCoordinator(mib(1024), CompactionConfig())
    allocator_a = Allocator(coordinator, "dual-A")
    allocator_b = Allocator(coordinator, "dual-B")
    handle = allocator_a.allocate(pid="shared-owner", size=mib(64))
    block_id = handle.block.id
    allocation_id = handle.allocation.id
    expected_epoch = handle.block.epoch
    barrier = threading.Barrier(2)
    outcomes: List[str] = []

    def release_from_allocator() -> None:
        barrier.wait()
        try:
            coordinator.pool.release_allocated(
                block_id,
                expected_allocation_id=allocation_id,
                expected_epoch=expected_epoch,
            )
            outcomes.append("won")
        except OwnershipConflict:
            outcomes.append("lost")

    threads = [threading.Thread(target=release_from_allocator) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    require(sorted(outcomes) == ["lost", "won"],
            f"dual allocator CAS outcomes invalid: {outcomes}")
    require(coordinator.pool.get(block_id).state == BlockState.FREE,
            "block not free after winning CAS")
    coordinator.pool.validate_layout()
    return {"outcomes": sorted(outcomes), "status": "passed"}


def run_safety_acceptance() -> Dict[str, object]:
    started = time.perf_counter()
    scenarios = {
        "adversarial_fragmentation": run_adversarial_fragmentation(),
        "model_hot_switch": run_model_hot_switch_scenario(),
        "lease_pin_during_move": run_lease_pin_moving_scenario(),
        "cancellation_and_crash_reclamation":
            run_cancellation_and_crash_scenario(),
        "dual_allocator_cas": run_dual_allocator_contention(),
    }
    return {
        "passed": True,
        "elapsed_seconds": time.perf_counter() - started,
        "scenarios": scenarios,
    }


def main() -> int:
    safety = run_safety_acceptance()
    performance = run_performance_acceptance()
    fuzz = [
        run_random_invariants(seed=76622, steps=240),
        run_random_invariants(seed=424242, steps=180),
        run_random_invariants(seed=314159, steps=180),
    ]
    report = {
        "tool": "gpu-fragmentation-compaction-planner",
        "generated_unix_ms": int(time.time() * 1000),
        "safety": safety,
        "performance": performance,
        "random_invariant_fuzz": fuzz,
        "overall_passed": (
            safety["passed"] and performance["passed"]
            and all(item is not None for item in fuzz)
        ),
    }
    output_path = Path(__file__).resolve().parents[1] / "artifacts" / "acceptance.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")

    print("=== GPU compaction acceptance ===")
    for name, scenario in safety["scenarios"].items():
        print(f"[PASS] safety/{name}: {scenario.get('status')}")
    safe = performance["safe"]
    ratios = performance["ratios"]
    print(
        f"[PERF] success={safe['success_rate']:.4f} "
        f"p99={safe['p99_latency_ms']:.2f}ms "
        f"throughput={safe['throughput_rps']:.1f}rps "
        f"max_pause={safe['max_pause_ms']:.2f}ms "
        f"metadata={safe['metadata_ratio']:.4%}"
    )
    print(
        f"[RATIO] throughput={ratios['throughput_ratio']:.4f} "
        f"p99={ratios['p99_ratio']:.4f}"
    )
    serial = performance["serial_compaction_stress"]
    print(
        f"[SERIAL] cycles={serial['completed']}/{serial['cycles']} "
        f"throughput_ratio={serial['throughput_ratio']:.4f} "
        f"p99_ratio={serial['p99_ratio']:.4f} "
        f"max_pause={serial['max_pause_ms']:.2f}ms "
        f"metadata={serial['metadata_ratio']:.6%}"
    )
    for name, passed in performance["checks"].items():
        print(f"[{'PASS' if passed else 'FAIL'}] performance/{name}")
    for item in fuzz:
        print(f"[PASS] fuzz seed={item['seed']} steps={item['steps']}")
    print(f"[REPORT] {output_path}")
    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

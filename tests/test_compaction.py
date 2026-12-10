import threading
import unittest

from gpu_compaction.acceptance import run_safety_acceptance
from gpu_compaction.coordinator import Allocator, GpuMemoryCoordinator
from gpu_compaction.model import (
    BlockPinnedError,
    BlockState,
    CompactionConfig,
    OwnershipConflict,
    mib,
)
from gpu_compaction.planner import BlockView, CompactionPlanner, CompactionSnapshot
from gpu_compaction.simulation import (
    run_random_invariants,
    run_serial_compaction_stress,
)


def view(block_id, start_mib, size_mib, *, state="allocated",
         allocation_id=None, stream_refs=0, ipc_refs=0):
    return BlockView(
        id=block_id,
        start=mib(start_mib),
        size=mib(size_mib),
        state=state,
        allocation_id=allocation_id or f"alloc-{block_id}",
        stream_refs=stream_refs,
        ipc_refs=ipc_refs,
        epoch=1,
    )


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.blocks = [
            view("a-ipc", 0, 1024, ipc_refs=1),
            view("b-kernel", 1024, 256),
            view("c-hole", 1280, 1024, state="free", allocation_id=None),
            view("d-stream", 2304, 256, stream_refs=1),
            view("e-hole", 2560, 2048, state="free", allocation_id=None),
            view("f-hot", 4608, 1024),
            view("g-tail", 5632, 2560, state="free", allocation_id=None),
        ]
        self.snapshot = CompactionSnapshot(
            capacity_bytes=mib(8192), blocks=self.blocks
        )

    def test_plans_coalescing_and_excludes_pinned_blocks(self):
        plan = CompactionPlanner().plan(self.snapshot, mib(3000))
        self.assertTrue(plan.success, plan.reasons)
        self.assertGreaterEqual(plan.final_largest_free_bytes, mib(3000))
        blocked = {item["block_id"] for item in plan.blocked}
        self.assertIn("a-ipc", blocked)
        self.assertIn("d-stream", blocked)
        for step in plan.steps:
            self.assertNotIn(step.source_block_id, {"a-ipc", "d-stream"})
            self.assertLessEqual(step.pause_ms, 100.0)

    def test_direct_fit_needs_no_moves(self):
        snapshot = CompactionSnapshot(
            capacity_bytes=mib(1024),
            blocks=[view("free", 0, 1024, state="free", allocation_id=None)],
        )
        plan = CompactionPlanner().plan(snapshot, mib(512))
        self.assertTrue(plan.success)
        self.assertEqual(plan.steps, [])
        self.assertEqual(plan.reasons, ["direct_fit"])

    def test_pause_budget_blocks_oversized_moves(self):
        config = CompactionConfig(max_pause_ms=0.1,
                                  copy_bandwidth_mib_per_ms=512.0)
        plan = CompactionPlanner(config).plan(self.snapshot, mib(3000))
        self.assertFalse(plan.success)
        self.assertTrue(any(item["reason"] == "pause_budget_exceeded"
                            for item in plan.blocked))


class PoolOwnershipTests(unittest.TestCase):
    def test_cas_double_free_has_one_winner(self):
        coordinator = GpuMemoryCoordinator(mib(1024))
        allocator_a = Allocator(coordinator, "alloc-a")
        allocator_b = Allocator(coordinator, "alloc-b")
        handle = allocator_a.allocate(pid="p", size=mib(64))
        block_id = handle.block.id
        allocation_id = handle.allocation.id
        epoch = handle.block.epoch
        barrier = threading.Barrier(2)
        outcomes = []

        def release():
            barrier.wait()
            try:
                coordinator.pool.release_allocated(
                    block_id,
                    expected_allocation_id=allocation_id,
                    expected_epoch=epoch,
                )
                outcomes.append("won")
            except OwnershipConflict:
                outcomes.append("lost")

        threads = [threading.Thread(target=release) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        self.assertEqual(sorted(outcomes), ["lost", "won"])
        self.assertEqual(coordinator.pool.get(block_id).state, BlockState.FREE)
        coordinator.pool.validate_layout()

    def test_stale_epoch_release_rejected(self):
        coordinator = GpuMemoryCoordinator(mib(256))
        handle = coordinator.allocate(pid="p", size=mib(64))
        block_id = handle.block.id
        coordinator.pool.release_allocated(block_id)
        with self.assertRaises(OwnershipConflict):
            coordinator.pool.release_allocated(
                block_id, expected_epoch=handle.block.epoch
            )


class CoordinatorProtocolTests(unittest.TestCase):
    def test_move_waits_for_stream_and_ipc_references(self):
        coordinator = GpuMemoryCoordinator(mib(4096))
        coordinator.register_process("owner")
        coordinator.register_process("peer")
        coordinator.register_stream("stream", "owner")
        handle = coordinator.allocate(pid="owner", size=mib(512))
        source = handle.block
        source.checksum = 0xABC
        operation = coordinator.begin_operation(
            "op", "stream", handle.allocation.id
        )
        coordinator.open_ipc_handle("ipc", handle.allocation.id, "peer")

        session = coordinator.start_move(source.id, destination_start=mib(512))
        self.assertEqual(source.state, BlockState.MOVING)
        with self.assertRaises(BlockPinnedError):
            coordinator.complete_move(session.id)

        coordinator.complete_operation(
            operation.id, observed_checksum=0xABC
        )
        with self.assertRaises(BlockPinnedError):
            coordinator.complete_move(session.id)

        coordinator.close_ipc_handle("ipc")
        completed = coordinator.complete_move(session.id)
        destination = coordinator.pool.blocks[completed.destination_block_id]
        self.assertEqual(destination.checksum, 0xABC)
        self.assertEqual(source.state, BlockState.FREE)
        coordinator.validate_invariants()

    def test_safety_acceptance_scenarios(self):
        report = run_safety_acceptance()
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["scenarios"]), 5)

    def test_random_invariant_fuzz_small(self):
        report = run_random_invariants(seed=12345, steps=80)
        self.assertEqual(report["steps"], 80)
        self.assertEqual(report["invariants"]["ipc_leases"], 0)

    def test_serial_compaction_stress_meets_basic_budget(self):
        report = run_serial_compaction_stress(cycles=8)
        self.assertEqual(report["completed"], 8)
        self.assertGreaterEqual(report["success_rate"], 0.99)
        self.assertLessEqual(report["max_pause_ms"], 100.0)
        self.assertGreaterEqual(report["throughput_ratio"], 0.75)
        self.assertLessEqual(report["p99_ratio"], 1.15)
        self.assertLessEqual(report["metadata_ratio"], 0.05)


if __name__ == "__main__":
    unittest.main()

"""Safety-aware fragmentation compaction planner.

The planner is a pure function over a block/reference snapshot.  It never
mutates the live pool.  Its greedy interval transformation only proposes moves
for blocks with no active stream or IPC references and each proposed batch
fits the configured pause budget.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .model import CompactionConfig, CompactionPlan, MoveDirective


@dataclass(frozen=True)
class BlockView:
    id: str
    start: int
    size: int
    state: str
    allocation_id: Optional[str]
    stream_refs: int = 0
    ipc_refs: int = 0
    epoch: int = 0

    @property
    def end(self) -> int:
        return self.start + self.size


@dataclass
class CompactionSnapshot:
    capacity_bytes: int
    blocks: Sequence[BlockView]
    metadata_bytes: int = 0


@dataclass
class _PlannerBlock:
    id: str
    start: int
    size: int
    state: str
    allocation_id: Optional[str]
    stream_refs: int = 0
    ipc_refs: int = 0
    moved_in_plan: bool = False

    @property
    def end(self) -> int:
        return self.start + self.size


class CompactionPlanner:
    def __init__(self, config: Optional[CompactionConfig] = None):
        self.config = config or CompactionConfig()

    def plan(self, snapshot: CompactionSnapshot,
             need_bytes: int) -> CompactionPlan:
        if need_bytes <= 0:
            raise ValueError("need_bytes must be positive")
        config = self.config
        work = [
            _PlannerBlock(
                id=block.id,
                start=block.start,
                size=block.size,
                state=block.state,
                allocation_id=block.allocation_id,
                stream_refs=block.stream_refs,
                ipc_refs=block.ipc_refs,
            )
            for block in sorted(snapshot.blocks, key=lambda item: (item.start, item.id))
        ]

        initial_largest = self._largest_free(work)
        blocked: List[Dict[str, Any]] = []
        reasons: List[str] = []
        steps: List[MoveDirective] = []

        for block in work:
            if block.state != "allocated":
                if block.state in ("moving", "move_target"):
                    blocked.append({
                        "block_id": block.id,
                        "reason": "existing_move",
                        "state": block.state,
                    })
                continue
            if block.stream_refs or block.ipc_refs:
                blocked.append({
                    "block_id": block.id,
                    "reason": "active_reference",
                    "stream_refs": block.stream_refs,
                    "ipc_refs": block.ipc_refs,
                })
                continue
            pause = self._estimate_pause(block.size)
            if pause > config.max_pause_ms:
                blocked.append({
                    "block_id": block.id,
                    "reason": "pause_budget_exceeded",
                    "pause_ms": pause,
                    "max_pause_ms": config.max_pause_ms,
                })

        if initial_largest >= need_bytes:
            return CompactionPlan(
                success=True,
                need_bytes=need_bytes,
                steps=[],
                initial_largest_free_bytes=initial_largest,
                final_largest_free_bytes=initial_largest,
                reasons=["direct_fit"],
            )

        for _ in range(config.max_steps):
            current_largest = self._largest_free(work)
            if current_largest >= need_bytes:
                break

            candidates: List[Dict[str, Any]] = []
            for source in work:
                if source.state != "allocated" or source.moved_in_plan:
                    continue
                if source.stream_refs or source.ipc_refs:
                    continue
                directive = self._make_directive(source, 0, "coalesce_free_gap")
                if directive.pause_ms > config.max_pause_ms:
                    continue

                for destination in self._free_intervals(work):
                    if destination.size < source.size:
                        continue
                    trial = copy.deepcopy(work)
                    coalesced_size = self._apply_move(
                        trial, source.id, destination.start, source.size
                    )
                    trial_largest = self._largest_free(trial)
                    if trial_largest <= current_largest:
                        continue
                    candidate_directive = self._make_directive(
                        source, destination.start, "coalesce_separator"
                    )
                    key = (
                        trial_largest,
                        coalesced_size,
                        -source.size,
                        -candidate_directive.pause_ms,
                        source.id,
                        destination.start,
                    )
                    candidates.append({
                        "key": key,
                        "source_id": source.id,
                        "destination_start": destination.start,
                        "directive": candidate_directive,
                        "trial_largest": trial_largest,
                        "coalesced_size": coalesced_size,
                    })

            if not candidates:
                reasons.append("no safe move increases the largest free extent")
                break

            chosen = max(candidates, key=lambda item: item["key"])
            self._apply_move(
                work,
                chosen["source_id"],
                chosen["destination_start"],
                chosen["directive"].size,
            )
            steps.append(chosen["directive"])

        final_largest = self._largest_free(work)
        success = final_largest >= need_bytes and bool(steps)
        if not success and not reasons:
            reasons.append("compaction reached step limit without satisfying request")
        if blocked and not success:
            reasons.append(
                f"{len(blocked)} block(s) are pinned or outside pause budget"
            )

        total_copy_bytes = sum(step.size for step in steps)
        estimated_copy_ms = sum(step.copy_ms for step in steps)
        estimated_total_ms = sum(step.pause_ms for step in steps)
        max_pause = max((step.pause_ms for step in steps), default=0.0)

        return CompactionPlan(
            success=success,
            need_bytes=need_bytes,
            steps=steps,
            initial_largest_free_bytes=initial_largest,
            final_largest_free_bytes=final_largest,
            total_copy_bytes=total_copy_bytes,
            estimated_copy_ms=estimated_copy_ms,
            estimated_total_ms=estimated_total_ms,
            max_pause_ms=max_pause,
            blocked=blocked,
            reasons=reasons,
        )

    def _estimate_pause(self, size_bytes: int) -> float:
        size_mib = size_bytes / (1024 * 1024)
        copy_ms = size_mib / self.config.copy_bandwidth_mib_per_ms
        return copy_ms + self.config.critical_switch_ms

    def _make_directive(self, source: _PlannerBlock, destination_start: int,
                        reason: str) -> MoveDirective:
        copy_ms = source.size / (1024 * 1024) / self.config.copy_bandwidth_mib_per_ms
        critical_ms = self.config.critical_switch_ms
        return MoveDirective(
            source_block_id=source.id,
            destination_start=destination_start,
            size=source.size,
            copy_ms=copy_ms,
            critical_ms=critical_ms,
            pause_ms=copy_ms + critical_ms,
            reason=reason,
        )

    @staticmethod
    def _largest_free(blocks: Sequence[_PlannerBlock]) -> int:
        return max((block.size for block in blocks if block.state == "free"),
                   default=0)

    @staticmethod
    def _free_intervals(blocks: Sequence[_PlannerBlock]) -> List[_PlannerBlock]:
        return [block for block in sorted(blocks, key=lambda item: item.start)
                if block.state == "free"]

    @staticmethod
    def _coalesce_free(blocks: List[_PlannerBlock]) -> None:
        ordered = sorted(blocks, key=lambda item: (item.start, item.id))
        merged: List[_PlannerBlock] = []
        for block in ordered:
            if (block.state == "free" and merged
                    and merged[-1].state == "free"
                    and merged[-1].end == block.start):
                merged[-1].size += block.size
            else:
                merged.append(block)
        blocks[:] = merged

    @classmethod
    def _apply_move(cls, blocks: List[_PlannerBlock], source_id: str,
                    destination_start: int, size: int) -> int:
        source = next(block for block in blocks if block.id == source_id)
        old_source_start = source.start
        destination = next(
            block for block in blocks
            if block.state == "free"
            and block.start <= destination_start < block.end
            and block.size >= size
        )

        remainder_size = destination.size - size
        destination.start = destination_start
        destination.size = size
        destination.state = "allocated"
        destination.allocation_id = source.allocation_id
        destination.stream_refs = 0
        destination.ipc_refs = 0
        destination.moved_in_plan = True

        if remainder_size > 0:
            blocks.append(_PlannerBlock(
                id=f"{destination.id}-tail",
                start=destination_start + size,
                size=remainder_size,
                state="free",
                allocation_id=None,
            ))

        source.state = "free"
        source.allocation_id = None
        source.stream_refs = 0
        source.ipc_refs = 0
        source.moved_in_plan = False

        cls._coalesce_free(blocks)
        coalesced = next(
            block.size for block in blocks
            if block.state == "free"
            and block.start <= old_source_start < block.end
        )
        return coalesced

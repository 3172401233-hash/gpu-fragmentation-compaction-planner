"""Authoritative physical block pool and single-owner CAS transitions."""

from __future__ import annotations

import threading
from typing import Dict, List, Optional

from .model import (
    BlockState,
    MemoryBlock,
    OwnershipConflict,
    OutOfMemoryError,
)


class MemoryPool:
    """Interval-managed GPU memory pool.

    The pool is the only component allowed to move a block between ``FREE``
    and an owned state.  All transitions use expected epochs/state so two
    independent allocators with stale metadata cannot both win a free claim.
    """

    def __init__(self, capacity_bytes: int, root_id: str = "blk-root"):
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        self.capacity_bytes = capacity_bytes
        self.blocks: Dict[str, MemoryBlock] = {
            root_id: MemoryBlock(id=root_id, start=0, size=capacity_bytes,
                                 state=BlockState.FREE, epoch=1)
        }
        self._lock = threading.RLock()
        self._sequence = 0

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    def new_block_id(self) -> str:
        self._sequence += 1
        return f"blk-{self._sequence:06d}"

    def get(self, block_id: str) -> MemoryBlock:
        try:
            return self.blocks[block_id]
        except KeyError as exc:
            raise KeyError(f"unknown memory block: {block_id}") from exc

    def sorted_blocks(self) -> List[MemoryBlock]:
        with self._lock:
            return sorted(self.blocks.values(), key=lambda block: block.start)

    def free_blocks(self) -> List[MemoryBlock]:
        return [block for block in self.sorted_blocks()
                if block.state == BlockState.FREE]

    def total_free_bytes(self) -> int:
        with self._lock:
            return sum(block.size for block in self.blocks.values()
                       if block.state == BlockState.FREE)

    def largest_free_bytes(self) -> int:
        with self._lock:
            free = [block.size for block in self.blocks.values()
                    if block.state == BlockState.FREE]
            return max(free, default=0)

    def validate_layout(self) -> None:
        """Raise if intervals overlap, escape the device, or state is invalid."""
        with self._lock:
            ordered = self.sorted_blocks()
            cursor = 0
            for block in ordered:
                if block.start < 0 or block.size <= 0:
                    raise OwnershipConflict(f"invalid block extent {block.id}")
                if block.start != cursor:
                    if block.start > cursor:
                        raise OwnershipConflict(
                            f"unrepresented gap [{cursor}, {block.start})"
                        )
                if block.end > self.capacity_bytes:
                    raise OwnershipConflict(
                        f"block {block.id} escapes capacity"
                    )
                if block.state == BlockState.ALLOCATED and not block.allocation_id:
                    raise OwnershipConflict(
                        f"allocated block {block.id} has no allocation owner"
                    )
                if block.state in (BlockState.MOVING, BlockState.MOVE_TARGET):
                    if not block.move_id:
                        raise OwnershipConflict(
                            f"moving block {block.id} has no move session"
                        )
                if block.state == BlockState.FREE and (
                        block.allocation_id or block.owner_pid or block.move_id):
                    raise OwnershipConflict(
                        f"free block {block.id} still carries owner metadata"
                    )
                cursor = block.end
            if cursor != self.capacity_bytes:
                raise OwnershipConflict(
                    f"layout covers {cursor} of {self.capacity_bytes} bytes"
                )

    def find_fit(self, size: int) -> Optional[MemoryBlock]:
        with self._lock:
            candidates = [
                block for block in self.blocks.values()
                if block.state == BlockState.FREE and block.size >= size
            ]
            if not candidates:
                return None
            return min(candidates, key=lambda block: (block.size, block.start,
                                                      block.id))

    def allocate_extent(self, size: int, *, allocator_id: str,
                         owner_pid: str, allocation_id: str) -> MemoryBlock:
        if size <= 0:
            raise ValueError("allocation size must be positive")
        with self._lock:
            chosen = self.find_fit(size)
            if chosen is None:
                raise OutOfMemoryError(
                    requested_bytes=size,
                    total_free_bytes=self.total_free_bytes(),
                    largest_free_bytes=self.largest_free_bytes(),
                )

            if chosen.size == size:
                chosen.state = BlockState.ALLOCATED
                chosen.epoch += 1
                chosen.allocation_id = allocation_id
                chosen.owner_pid = owner_pid
                chosen.allocator_id = allocator_id
                chosen.move_id = None
                return chosen

            remainder_size = chosen.size - size
            remainder = MemoryBlock(
                id=self.new_block_id(),
                start=chosen.end - remainder_size,
                size=remainder_size,
                state=BlockState.FREE,
                epoch=1,
            )
            chosen.size = size
            chosen.state = BlockState.ALLOCATED
            chosen.epoch += 1
            chosen.allocation_id = allocation_id
            chosen.owner_pid = owner_pid
            chosen.allocator_id = allocator_id
            chosen.move_id = None
            self.blocks[remainder.id] = remainder
            return chosen

    def reserve_range(self, start: int, size: int, move_id: str) -> MemoryBlock:
        """Reserve an exact free range as a compaction destination."""
        if size <= 0:
            raise ValueError("reservation size must be positive")
        with self._lock:
            containing: Optional[MemoryBlock] = None
            for block in self.blocks.values():
                if (block.state == BlockState.FREE
                        and block.start <= start
                        and block.end >= start + size):
                    containing = block
                    break
            if containing is None:
                raise OwnershipConflict(
                    f"no free extent contains destination [{start}, {start + size})"
                )

            old_start = containing.start
            old_end = containing.end
            left_size = start - old_start
            right_start = start + size
            right_size = old_end - right_start

            target = MemoryBlock(
                id=self.new_block_id(),
                start=start,
                size=size,
                state=BlockState.MOVE_TARGET,
                epoch=1,
                move_id=move_id,
            )
            self.blocks[target.id] = target
            del self.blocks[containing.id]

            if left_size > 0:
                left = MemoryBlock(
                    id=self.new_block_id(), start=old_start, size=left_size,
                    state=BlockState.FREE, epoch=1,
                )
                self.blocks[left.id] = left
            if right_size > 0:
                right = MemoryBlock(
                    id=self.new_block_id(), start=right_start, size=right_size,
                    state=BlockState.FREE, epoch=1,
                )
                self.blocks[right.id] = right
            return target

    def mark_moving(self, block_id: str, move_id: str,
                     expected_epoch: Optional[int] = None) -> MemoryBlock:
        with self._lock:
            block = self.get(block_id)
            if block.state != BlockState.ALLOCATED:
                raise OwnershipConflict(
                    f"block {block_id} state {block.state.value} is not allocatable"
                )
            if expected_epoch is not None and block.epoch != expected_epoch:
                raise OwnershipConflict(
                    f"block {block_id} epoch {block.epoch} != expected {expected_epoch}"
                )
            block.state = BlockState.MOVING
            block.move_id = move_id
            block.epoch += 1
            return block

    def commit_move(self, source_id: str, destination_id: str,
                    allocation_id: str) -> MemoryBlock:
        """Publish destination as the owner block and free/coalesce source."""
        with self._lock:
            source = self.get(source_id)
            destination = self.get(destination_id)
            if source.state != BlockState.MOVING:
                raise OwnershipConflict(
                    f"source {source_id} is {source.state.value}, not moving"
                )
            if destination.state != BlockState.MOVE_TARGET:
                raise OwnershipConflict(
                    f"destination {destination_id} is "
                    f"{destination.state.value}, not a move target"
                )
            if source.allocation_id != allocation_id:
                raise OwnershipConflict(
                    f"move allocation mismatch for source {source_id}"
                )

            destination.state = BlockState.ALLOCATED
            destination.epoch += 1
            destination.allocation_id = allocation_id
            destination.owner_pid = source.owner_pid
            destination.allocator_id = source.allocator_id
            destination.checksum = source.checksum
            destination.move_id = None

            source.state = BlockState.FREE
            source.epoch += 1
            source.allocation_id = None
            source.owner_pid = None
            source.allocator_id = None
            source.move_id = None
            source.checksum = None
            self._coalesce_free_locked(source)
            return destination

    def rollback_move(self, source_id: str, destination_id: str,
                      move_id: str) -> None:
        with self._lock:
            source = self.get(source_id)
            destination = self.get(destination_id)
            if source.state == BlockState.MOVING and source.move_id == move_id:
                source.state = BlockState.ALLOCATED
                source.move_id = None
                source.epoch += 1
            if (destination.state == BlockState.MOVE_TARGET
                    and destination.move_id == move_id):
                destination.state = BlockState.FREE
                destination.move_id = None
                destination.epoch += 1
                self._coalesce_free_locked(destination)

    def release_allocated(self, block_id: str, *,
                          expected_allocation_id: Optional[str] = None,
                          expected_epoch: Optional[int] = None) -> MemoryBlock:
        """CAS free an ordinary owned block.

        This is the guard against two allocators marking the same block free:
        only the first valid transition wins; stale callers get
        ``OwnershipConflict``.
        """
        with self._lock:
            block = self.get(block_id)
            if block.state == BlockState.FREE:
                raise OwnershipConflict(f"block {block_id} is already free")
            if block.state != BlockState.ALLOCATED:
                raise OwnershipConflict(
                    f"block {block_id} state {block.state.value} cannot be released"
                )
            if (expected_allocation_id is not None
                    and block.allocation_id != expected_allocation_id):
                raise OwnershipConflict(
                    f"block {block_id} owner mismatch: "
                    f"{block.allocation_id!r} != {expected_allocation_id!r}"
                )
            if expected_epoch is not None and block.epoch != expected_epoch:
                raise OwnershipConflict(
                    f"block {block_id} epoch {block.epoch} != expected {expected_epoch}"
                )
            block.state = BlockState.FREE
            block.epoch += 1
            block.allocation_id = None
            block.owner_pid = None
            block.allocator_id = None
            block.move_id = None
            block.checksum = None
            self._coalesce_free_locked(block)
            return block

    def _coalesce_free_locked(self, block: MemoryBlock) -> None:
        """Merge ``block`` with immediately adjacent free extents."""
        ordered = sorted(self.blocks.values(), key=lambda item: item.start)
        index = next(i for i, item in enumerate(ordered) if item.id == block.id)
        merged_start = block.start
        merged_size = block.size
        removed: List[str] = []

        if index > 0:
            previous = ordered[index - 1]
            if (previous.state == BlockState.FREE
                    and previous.end == block.start):
                merged_start = previous.start
                merged_size += previous.size
                removed.append(previous.id)

        if index + 1 < len(ordered):
            following = ordered[index + 1]
            if (following.state == BlockState.FREE
                    and following.start == block.end):
                merged_size += following.size
                removed.append(following.id)

        for block_id in removed:
            del self.blocks[block_id]
        block.start = merged_start
        block.size = merged_size

"""Active stream-operation and cross-process IPC reference registry."""

from __future__ import annotations

import threading
from typing import Dict, List, Optional

from .model import IpcLease, StreamRef


class ReferenceRegistry:
    """Counts every external user that may still touch a physical block.

    References are authoritative for pinning.  A moving source is allowed to
    retain these references while it remains ``MOVING``, but commit/reuse is
    forbidden until both counters for that physical block are zero.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.stream_refs: Dict[str, StreamRef] = {}
        self.ipc_leases: Dict[str, IpcLease] = {}

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    def add_stream_ref(self, ref: StreamRef) -> StreamRef:
        with self._lock:
            self.stream_refs[ref.id] = ref
            return ref

    def release_stream_ref(self, ref_id: str) -> Optional[StreamRef]:
        with self._lock:
            return self.stream_refs.pop(ref_id, None)

    def add_ipc_lease(self, lease: IpcLease) -> IpcLease:
        with self._lock:
            self.ipc_leases[lease.id] = lease
            return lease

    def close_ipc_lease(self, handle_id: str) -> Optional[IpcLease]:
        with self._lock:
            return self.ipc_leases.pop(handle_id, None)

    def stream_ref_count(self, block_id: str) -> int:
        with self._lock:
            return sum(1 for ref in self.stream_refs.values()
                       if ref.block_id == block_id)

    def ipc_ref_count(self, block_id: str) -> int:
        with self._lock:
            return sum(1 for lease in self.ipc_leases.values()
                       if lease.block_id == block_id)

    def total_ref_count(self, block_id: str) -> int:
        return self.stream_ref_count(block_id) + self.ipc_ref_count(block_id)

    def refs_for_block(self, block_id: str) -> Dict[str, int]:
        return {
            "stream_refs": self.stream_ref_count(block_id),
            "ipc_refs": self.ipc_ref_count(block_id),
            "total": self.total_ref_count(block_id),
        }

    def stream_refs_for_streams(self, stream_ids: List[str]) -> List[StreamRef]:
        with self._lock:
            return [
                ref for ref in self.stream_refs.values()
                if ref.stream_id in stream_ids
            ]

    def ipc_leases_held_by(self, pid: str) -> List[IpcLease]:
        with self._lock:
            return [lease for lease in self.ipc_leases.values()
                    if lease.holder_pid == pid]

    def all_stream_refs(self) -> List[StreamRef]:
        with self._lock:
            return list(self.stream_refs.values())

    def all_ipc_leases(self) -> List[IpcLease]:
        with self._lock:
            return list(self.ipc_leases.values())

    def counts(self) -> Dict[str, int]:
        with self._lock:
            return {
                "stream_refs": len(self.stream_refs),
                "ipc_leases": len(self.ipc_leases),
            }

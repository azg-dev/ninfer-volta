"""CPU reference contract for a two-rank, single-owner PLE window.

A serialized state machine, not IPC, CUDA events, or the engine implementation.
Opaque BF16 words are copied unchanged; the producer is the only decoder.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Ticket:
    slot: int
    generation: int


@dataclass
class Slot:
    generation: int = 0
    words: tuple[int, ...] | None = None
    readers: set[int] = field(default_factory=set)
    consumed: set[int] = field(default_factory=set)
    cancelled: bool = False


class Handoff:
    def __init__(self, width: int, capacity: int):
        if any(type(n) is not int or n <= 0 for n in (width, capacity)):
            raise ValueError("invalid envelope")
        self.width = width
        self.capacity = capacity
        self._slots = (Slot(), Slot())

    def publish(self, slot: int, lengths: tuple[int, ...], columns: int, decode) -> Ticket:
        target = self._slot(slot)
        if target.words is not None:
            raise RuntimeError("slot busy")
        if (type(columns) is not int or columns <= 0 or not lengths
                or len(lengths) * columns > self.capacity
                or any(type(n) is not int or not 0 <= n <= columns for n in lengths)
                or not any(lengths)):
            raise ValueError("invalid window geometry")
        words = []
        zero = (0,) * self.width
        for row, valid in enumerate(lengths):
            for column in range(columns):
                values = tuple(decode(row, column)) if column < valid else zero
                if len(values) != self.width or any(type(v) is not int or not 0 <= v <= 65535
                                                    for v in values):
                    raise ValueError("invalid BF16 payload")
                words.extend(values)
        # Publish atomically after all decoding/validation succeeds.
        target.generation += 1
        target.words = tuple(words)
        target.cancelled = False
        return Ticket(slot, target.generation)

    def acquire(self, ticket: Ticket, rank: int) -> tuple[int, ...]:
        target = self._live(ticket, rank)
        if target.cancelled or rank in (target.readers | target.consumed):
            raise RuntimeError("rank not eligible to acquire")
        target.readers.add(rank)
        return target.words

    def finish(self, ticket: Ticket, rank: int) -> None:
        target = self._live(ticket, rank)
        if rank not in target.readers:
            raise RuntimeError("rank does not own this window")
        target.readers.remove(rank)
        target.consumed.add(rank)
        self._retire(target)

    def cancel(self, ticket: Ticket) -> None:
        target = self._live(ticket)
        target.cancelled = True
        self._retire(target)

    def _slot(self, slot: int) -> Slot:
        if type(slot) is not int or slot not in (0, 1):
            raise ValueError("invalid slot")
        return self._slots[slot]

    def _live(self, ticket: Ticket, rank: int | None = None) -> Slot:
        if rank is not None and (type(rank) is not int or rank not in (0, 1)):
            raise ValueError("invalid rank")
        target = self._slot(ticket.slot)
        if target.words is None or ticket.generation != target.generation:
            raise RuntimeError("stale ticket")
        return target

    @staticmethod
    def _retire(target: Slot) -> None:
        if not target.readers and (target.cancelled or len(target.consumed) == 2):
            target.words = None
            target.consumed.clear()

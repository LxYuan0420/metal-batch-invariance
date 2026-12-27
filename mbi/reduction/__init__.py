"""Check ordered reduction trees for one probe output as the row count changes."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import zip_longest


@dataclass(frozen=True, slots=True)
class Leaf:
    """One indexed scalar of the fixed probe, or a named constant."""

    name: str
    index: int | None = None


@dataclass(frozen=True, slots=True)
class Op:
    """A primitive with ordered operands. A fused multiply-add is one primitive."""

    name: str
    operands: tuple[Tree, ...]


Tree = Leaf | Op
ZERO = Leaf("zero")


def add(left: Tree, right: Tree) -> Op:
    """Build one ordered binary addition."""
    return Op("add", (left, right))


def fma(left: Tree, right: Tree, accumulator: Tree) -> Op:
    """Build one fused multiply-add with its explicit accumulator."""
    return Op("fma", (left, right, accumulator))


def fold(terms: Iterable[Tree]) -> Tree:
    """Add terms from left to right, starting from positive zero."""
    total: Tree = ZERO
    for term in terms:
        total = add(total, term)
    return total


def _instructions(root: Tree) -> Iterator[tuple[str, str, int | None]]:
    # Preorder plus arity uniquely identifies the tree. Use a stack because
    # a sequential K reduction routinely exceeds Python's recursion limit.
    pending = [root]
    while pending:
        node = pending.pop()
        if isinstance(node, Leaf):
            yield ("leaf", node.name, node.index)
        else:
            yield ("op", node.name, len(node.operands))
            pending.extend(reversed(node.operands))


@dataclass(frozen=True, slots=True)
class RowModel:
    """Piecewise-constant trees indexed by inclusive lower bounds on M.

    Each case lasts until the next case. An absent upper bound covers all
    positive integers. The only dependence on M in this language is dispatch.
    """

    cases: tuple[tuple[int, Tree], ...]
    max_rows: int | None = None

    def __post_init__(self) -> None:
        starts = [start for start, _ in self.cases]
        if not starts or starts[0] != 1 or starts != sorted(set(starts)):
            raise ValueError("row ranges must start at one and increase strictly")
        if self.max_rows is not None and self.max_rows < starts[-1]:
            raise ValueError("max_rows precedes the last case")

    def at(self, rows: int) -> Tree:
        """Return the expression selected by a positive in-domain row count."""
        if rows < 1 or (self.max_rows is not None and rows > self.max_rows):
            raise ValueError(f"row count {rows} is outside the model")
        return next(tree for start, tree in reversed(self.cases) if rows >= start)

    def first_difference(self, samples: Iterable[int] | None = None) -> int | None:
        """Return the smallest differing sampled M, or check every symbolic range."""
        baseline = self.cases[0][1]
        cases = self.cases
        if samples is not None:
            cases = tuple((m, self.at(m)) for m in sorted(set(samples)))
        for m, tree in cases:
            if tree is not baseline and any(
                a != b for a, b in zip_longest(_instructions(baseline), _instructions(tree))
            ):
                return m
        return None

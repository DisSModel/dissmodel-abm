"""
Spatial prisoner's dilemma: cooperators and defectors imitating the most
successful neighbor.

Port of ``SpatialPD`` from TerraME's ``logo`` package (version 0.5.6,
``lua/SpatialPD.lua``). The file is in ``logo`` 0.5.6 but missing from its
``load.lua``, so ``import("logo")`` does not define the model; load it with
``dofile`` to run the original.

The model draws no random numbers: two runs give the same grids.

Space and agents
----------------
One agent per cell of a ``dim`` x ``dim`` grid (``createPlacement{strategy =
"uniform"}``), all cooperating except the one at ``(dim // 2, dim // 2)``.
Moore neighborhood that includes the cell itself (``self = true``), without
wrap. Since every cell holds exactly one agent and the agents never move,
the port keeps the strategies and payoffs in arrays instead of agent objects.

One step, as in the original
----------------------------
Each phase runs for every agent before the next one starts:

1. ``newRound``: ``newcooperate`` becomes ``cooperate``, ``newnoncooperate``
   becomes ``noncooperate``; payoffs go back to 0.
2. ``play``: each agent adds, for every neighbor (itself included, in
   TerraME's order), the payoff of its strategy against the neighbor's:
   cooperate/cooperate 1, cooperate/noncooperate 0,
   noncooperate/cooperate 1.88, noncooperate/noncooperate 0.
3. ``findBestStrategy``: starting from its own payoff, each agent visits its
   neighbors in order and takes the strategy of each one whose payoff is
   strictly greater than the best seen so far.
4. ``updateStrategy``: an agent whose best strategy differs from its own
   marks the change as ``newcooperate`` or ``newnoncooperate``.

The payoffs are summed in TerraME's neighbor order, so ties between payoffs
are decided on the same doubles.

Defaults: ``dim = 101``, ``finalTime = 200``.
"""
from __future__ import annotations

from enum import IntEnum

import numpy as np

from dissmodel.core import Model
from dissmodel.geo.raster.backend import RasterBackend


class Strategy(IntEnum):
    """Strategies, with the two transitional ones that mark a change."""

    COOPERATE = 0
    NONCOOPERATE = 1
    NEWCOOPERATE = 2
    NEWNONCOOPERATE = 3


COOPERATE, NONCOOPERATE, NEWCOOPERATE, NEWNONCOOPERATE = (
    Strategy.COOPERATE, Strategy.NONCOOPERATE, Strategy.NEWCOOPERATE, Strategy.NEWNONCOOPERATE,
)
COLORS = {COOPERATE: "blue", NONCOOPERATE: "red", NEWCOOPERATE: "yellow", NEWNONCOOPERATE: "green"}
LABELS = {COOPERATE: "cooperate", NONCOOPERATE: "noncooperate",
          NEWCOOPERATE: "newcooperate", NEWNONCOOPERATE: "newnoncooperate"}

#: ``PAYOFF[mine, theirs]`` for the plain strategies.
PAYOFF = np.array([[1.0, 0.0], [1.88, 0.0]])

#: Moore offsets with the cell itself, in TerraME's order.
_OFFSETS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1))


def _shifted(a: np.ndarray, dy: int, dx: int, fill: float | int) -> tuple[np.ndarray, np.ndarray]:
    """Value of the neighbor at ``(dy, dx)`` of every cell, and whether it exists (no wrap)."""
    ny, nx = a.shape
    out = np.full_like(a, fill)
    valid = np.zeros(a.shape, dtype=bool)
    ys = slice(max(0, -dy), ny - max(0, dy))
    xs = slice(max(0, -dx), nx - max(0, dx))
    yn = slice(max(0, dy), ny - max(0, -dy))
    xn = slice(max(0, dx), nx - max(0, -dx))
    out[ys, xs] = a[yn, xn]
    valid[ys, xs] = True
    return out, valid


class SpatialPD(Model):
    """
    Parameters (``setup``)
    ----------------------
    dim : int
        Width and height of the space. Default 101.
    seed : any
        Accepted for the same interface as the other models and not used:
        the model draws no random numbers.

    Bands: ``strategy`` (:class:`Strategy`) and ``payoff``.
    """

    def setup(self, dim: int = 101, seed: object = None) -> None:
        self.dim = dim
        self.backend = RasterBackend(shape=(dim, dim))
        strategy = np.full((dim, dim), COOPERATE, dtype=np.int8)
        middle = dim // 2
        strategy[middle, middle] = NONCOOPERATE
        self.backend.set("strategy", strategy)
        self.backend.set("payoff", np.zeros((dim, dim)))

    def execute(self) -> None:
        arrays = self.backend.arrays
        s = arrays["strategy"]

        # newRound
        s[s == NEWCOOPERATE] = COOPERATE
        s[s == NEWNONCOOPERATE] = NONCOOPERATE
        payoff = np.zeros(s.shape)

        # play, summed in TerraME's neighbor order
        for dy, dx in _OFFSETS:
            other, valid = _shifted(s, dy, dx, COOPERATE)
            payoff = np.where(valid, payoff + PAYOFF[s, other], payoff)

        # findBestStrategy
        best_payoff = payoff.copy()
        best = s.copy()
        for dy, dx in _OFFSETS:
            p_n, valid = _shifted(payoff, dy, dx, -np.inf)
            s_n, _ = _shifted(s, dy, dx, COOPERATE)
            better = valid & (p_n > best_payoff)
            best_payoff = np.where(better, p_n, best_payoff)
            best = np.where(better, s_n, best)

        # updateStrategy
        changed = best != s
        arrays["strategy"] = np.where(
            changed, np.where(best == COOPERATE, NEWCOOPERATE, NEWNONCOOPERATE), s
        ).astype(np.int8)
        arrays["payoff"] = payoff

    def count(self, strategy: Strategy) -> int:
        """Number of agents with that strategy."""
        return int((self.backend.arrays["strategy"] == strategy).sum())


__all__ = [
    "SpatialPD", "Strategy", "PAYOFF", "COLORS", "LABELS",
    "COOPERATE", "NONCOOPERATE", "NEWCOOPERATE", "NEWNONCOOPERATE",
]

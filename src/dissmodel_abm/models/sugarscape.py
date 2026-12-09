"""
Sugarscape: agents that see, move, collect sugar, mate and inherit.

Port of ``Sugarscape`` from TerraME's ``logo`` package (version 0.5.6,
``lua/Sugarscape.lua``), after Epstein and Axtell (1996).

Space
-----
The 50 x 50 sugar map of ``logo`` (``data/default.pgm``, transcribed in
:data:`SUGAR_MAP`: maximum sugar 0 to 4 per cell, row ``y`` of the file is
row ``y`` of the grid). Each cell starts full and regrows 1 unit a step up to
its maximum. Neighborhood: TerraME's ``mxn`` with ``m = 13`` filtered to the
same row or column, so the cells up to 6 away in the four directions and the
cell itself, without wrap; an agent only uses the ones within its
``vision``.

Agents
------
400 agents placed at random, one per cell, each with ``metabolism`` 1-4,
``vision`` 1-6, ``sex``, ``sugar`` 5-25, ``dieby`` 60-100, a fertile period
from 12-15 to 40-50 (+10 for males), age 0, and ``init_sugar`` equal to the
sugar drawn.

One step, as in the original
----------------------------
The cells regrow first (a ``CellularSpace`` Event has priority -5). Then
every agent, in a new random order each step (``Group{random = true}``):

1. lists the empty cells and the fertile partners of the other sex within
   its vision (fertile: age strictly between the period's start and end,
   and more than twice its initial sugar);
2. for each partner, takes the first empty cell left (or, when none is
   left, the last empty cell within its own vision in the partner's
   neighborhood) and, if there is one, has a child there. The child gets the
   floor of the parents' mean vision and metabolism and their mean sugar;
   each parent keeps half of its sugar. Its other attributes are drawn as for
   any agent, ``init_sugar`` included;
3. moves to the cell with the most sugar among its own cell and the empty
   cells within its vision (a random one on a tie), collects that sugar,
   burns its metabolism and ages by one;
4. dies if its sugar is negative or, at age ``dieby``, after sharing its
   sugar among all its children, dead ones included (in TerraME a dead
   agent keeps its attributes).

Children born in a step act from the next one on.

Defaults: ``init_pop = 400``, ``finalTime = 50``.
"""
from __future__ import annotations

import numpy as np

from dissmodel.visualization import track_plot
from dissmodel_abm.core import Agent, AgentModel, CellSpace, Society

#: Maximum sugar of each cell, ``logo`` 0.5.6 ``data/default.pgm`` (one string per row).
SUGAR_MAP: list[str] = [
    "00000000000000000011111111122222222233333322222222",
    "00000000000000000011111111222222223333333333222222",
    "00000000000000000111111112222222333333333333332222",
    "00000000000000000111111112222223333333333333333222",
    "00000000000000000111111122222233333333333333333322",
    "00000000000000001111111122222233333334444333333322",
    "00000000000000011111111122222333333444444443333332",
    "00000000000000011111111222222333334444444444333332",
    "00000000000000111111111222223333334444444444333333",
    "00000000000001111111111222223333344444444444433333",
    "00000000000011111111112222223333344444444444433333",
    "00000000000111111111112222223333344444444444433333",
    "00000000001111111111112222223333344444444444433333",
    "00000000011111111111112222223333334444444444333333",
    "00000001111111111111122222223333334444444444333332",
    "00000111111111111111222222223333333444444443333332",
    "11111111111111111112222222223333333334444333333322",
    "11111111111111111122222222222333333333333333333322",
    "11111111111111122222222222222333333333333333333222",
    "11111111112222222222222222222233333333333333332222",
    "11111111222222222222222222222223333333333333222222",
    "11111122222222222222222222222222233333333322222222",
    "11112222222222222222222222222222222222222222222221",
    "11122222222222222222222222222222222222222222222211",
    "11222222222233333333322222222222222222222222222111",
    "12222222223333333333333222222222222222222222211111",
    "12222222333333333333333322222222222222222211111111",
    "22222223333333333333333332222222222222111111111111",
    "22222233333333333333333332222222222221111111111111",
    "22222233333334444333333333222222222211111111111111",
    "22222333333444444443333333222222222211111111111000",
    "22222333334444444444333333222222221111111111110000",
    "22223333334444444444333333222222221111111111000000",
    "22223333344444444444433333222222111111111100000000",
    "22223333344444444444433333222222111111111100000000",
    "22223333344444444444433333222222111111111000000000",
    "22223333344444444444433333222221111111110000000000",
    "22223333334444444444333333222221111111100000000000",
    "22222333334444444444333332222221111111100000000000",
    "22222333333444444443333332222211111111000000000000",
    "22222233333334444333333322222211111110000000000000",
    "22222233333333333333333322222211111110000000000000",
    "22222223333333333333333222222111111110000000000000",
    "12222222333333333333332222221111111110000000000000",
    "12222222223333333333222222221111111110000000000000",
    "11222222222233333322222222211111111110000000000000",
    "11122222222222222222222222111111111100000000000000",
    "11112222222222222222222221111111111100000000000000",
    "11111122222222222222222111111111111100000000000000",
    "11111111222222222222211111111111111000000000000000",
]

#: Offsets ``(dy, dx)`` of the neighborhood, in TerraME's order: rows from
#: ``-6`` to ``6``, and in each row the columns from ``-6`` to ``6`` that pass
#: the filter (same row or same column).
_CROSS = tuple(
    (dy, dx) for dy in range(-6, 7) for dx in range(-6, 7) if dy == 0 or dx == 0
)


def sugar_map() -> np.ndarray:
    """:data:`SUGAR_MAP` as a ``(50, 50)`` integer array."""
    return np.array([[int(ch) for ch in row] for row in SUGAR_MAP], dtype=np.int64)


class Sugarer(Agent):
    def init(self) -> None:
        rng = self.rng
        self.age = 0
        self.metabolism = int(rng.integers(1, 5))
        self.vision = int(rng.integers(1, 7))
        self.sex = "female" if rng.random() < 0.5 else "male"
        self.sugar = float(rng.integers(5, 26))
        self.dieby = int(rng.integers(60, 101))
        self.fertile_start = int(rng.integers(12, 16))
        self.fertile_end = int(rng.integers(40, 51))
        self.init_sugar = self.sugar
        self.kids: list[Sugarer] = []
        if self.sex == "male":
            self.fertile_end += 10

    def is_fertile(self) -> bool:
        return (self.fertile_start < self.age < self.fertile_end
                and self.sugar > 2 * self.init_sugar)

    def within_vision(self, cell) -> bool:
        here = self.cell
        return max(abs(cell.x - here.x), abs(cell.y - here.y)) <= self.vision

    def execute(self) -> None:
        model = self.model
        mates: list[Sugarer] = []
        empty = []
        for neigh in model.cross(self.cell):
            if not self.within_vision(neigh):
                continue
            if neigh.is_empty():
                empty.append(neigh)
            else:
                other = neigh.agent
                if self.is_fertile() and other.is_fertile() and self.sex != other.sex:
                    mates.append(other)

        for partner in mates:
            nest = None
            if empty:
                nest = empty.pop(0)
            else:
                for n in model.cross(partner.cell):
                    if self.within_vision(n) and n.is_empty():
                        nest = n
            if nest is not None:
                child = self.reproduce()
                child.move(nest)
                child.vision = (self.vision + partner.vision) // 2
                child.metabolism = (self.metabolism + partner.metabolism) // 2
                child.sugar = (self.sugar + partner.sugar) / 2
                self.sugar = self.sugar / 2
                partner.sugar = partner.sugar / 2
                self.kids.append(child)
                partner.kids.append(child)

        cell = self.cell
        options = [cell]
        for n in model.cross(cell):
            if not self.within_vision(n):
                continue
            if n.sugar > options[0].sugar and n.is_empty():
                options = [n]
            elif n.sugar == options[0].sugar and n.is_empty():
                options.append(n)
        self.move(options[int(self.rng.integers(len(options)))])
        self.sugar = self.sugar + self.cell.sugar
        self.cell.sugar = 0
        self.sugar = self.sugar - self.metabolism
        self.age += 1
        if self.sugar < 0:
            self.die()
        elif self.age >= self.dieby:
            if self.kids:
                share = self.sugar / len(self.kids)
                for kid in self.kids:
                    kid.sugar = kid.sugar + share
            self.die()


@track_plot("Population", "tab:blue")
class Sugarscape(AgentModel):
    """
    Parameters (``setup``)
    ----------------------
    init_pop : int
        Initial number of agents. Default 400.

    Bands: ``sugar``, ``max_sugar`` and ``n_agents``.
    """

    population: int = 0

    def setup(self, init_pop: int = 400) -> None:
        maximum = sugar_map()
        ny, nx = maximum.shape
        self.cs = CellSpace.grid(nx, ny)
        self.cs.add_band("max_sugar", 0, dtype=np.int64)[:] = maximum
        self.cs.add_band("sugar", 0, dtype=np.float64)[:] = maximum
        self._cross: dict[int, list] = {}
        self.society = Society(Sugarer, quantity=init_pop)
        self.place(self.society, cellspace=self.cs)
        self.population = len(self.society)

    def cross(self, cell) -> list:
        """The neighbors of ``cell`` (itself included), in TerraME's order."""
        found = self._cross.get(cell.id)
        if found is None:
            found = [c for dy, dx in _CROSS
                     if (c := self.cs.get(cell.x + dx, cell.y + dy)) is not None]
            self._cross[cell.id] = found
        return found

    def execute(self) -> None:
        arrays = self.cs.backend.arrays
        arrays["sugar"] = np.minimum(arrays["sugar"] + 1, arrays["max_sugar"])
        agents = self.society.agents
        for i in self.rng.permutation(len(agents)):
            ag = agents[int(i)]
            if ag.is_alive:
                ag.execute()
        self.population = len(self.society)

    @property
    def wealth(self) -> float:
        """Mean sugar of the agents (TerraME's ``wealth``)."""
        return float(np.mean([a.sugar for a in self.society])) if len(self.society) else 0.0

    @property
    def fit(self) -> float:
        """Mean ``vision / metabolism`` of the agents (TerraME's ``fit``)."""
        if not len(self.society):
            return 0.0
        return float(np.mean([a.vision / a.metabolism for a in self.society]))


__all__ = ["Sugarscape", "Sugarer", "SUGAR_MAP", "sugar_map"]

"""
Agents that reproduce and die when their neighborhood is crowded.

Port of ``Overpopulation`` from TerraME's ``logo`` package (version 0.5.6,
``lua/Overpopulation.lua``).

Rules, as in the original
-------------------------
Every step, each agent:

1. reproduces with probability 0.3 (the child starts in the parent's cell);
2. moves to a random empty neighbor, if there is one;
3. counts the neighboring cells (Moore, without the cell itself) that have
   at least one agent, and dies if there are more than three.

Children born in a step act only from the next step on. Since a child stays
in its parent's cell until it moves, a cell may hold two or more agents.

Defaults: ``quantity = 10``, ``dim = 10``, ``finalTime = 60``.
"""
from __future__ import annotations

import numpy as np

from dissmodel.visualization import track_plot
from dissmodel_abm.core import Agent, AgentModel, CellSpace, Society

#: Codes of the ``state`` band (TerraME's ``"empty"`` and ``"full"``).
EMPTY, FULL = 0, 1
COLORS = {EMPTY: "#1a9850", FULL: "#000000"}
LABELS = {EMPTY: "empty", FULL: "full"}


class Crowded(Agent):
    def execute(self) -> None:
        if self.rng.random() < 0.3:
            self.reproduce()

        self.walk_to_empty()

        count = len([neigh for neigh in self.cell.neighborhood if not neigh.is_empty()])
        if count > 3:
            self.die()


@track_plot("Agents", "tab:blue")
class Overpopulation(AgentModel):
    """
    Parameters (``setup``)
    ----------------------
    dim : int
        Width and height of the space. Default 10.
    quantity : int
        Initial number of agents. Default 10.

    Bands: ``state`` (:data:`EMPTY`, :data:`FULL`) and ``n_agents``.
    """

    agents: int = 0
    full: int = 0

    def setup(self, dim: int = 10, quantity: int = 10) -> None:
        self.dim = dim
        self.society = Society(Crowded, quantity=quantity)
        self.cs = CellSpace.grid(dim)
        self.cs.create_neighborhood()
        self.place(self.society, cellspace=self.cs)
        self.cs.add_agent_band("state", lambda cell: FULL, empty=EMPTY, dtype=np.int8)
        self._count()

    def _count(self) -> None:
        self.agents = len(self.society)
        self.full = int((self.cs.occupancy > 0).sum())

    def execute(self) -> None:
        self.society.execute()
        self._count()


__all__ = ["Overpopulation", "Crowded", "EMPTY", "FULL", "COLORS", "LABELS"]

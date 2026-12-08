"""
A society that grows by random reproduction.

Port of ``GrowingSociety`` from TerraME's ``logo`` package (version 0.5.6,
``lua/GrowingSociety.lua``).

Rules, as in the original
-------------------------
Every step, each agent reproduces with probability 0.2 (the child starts in
the parent's cell) and then moves to a random empty neighbor, if there is
one. Agents never die, and a cell may hold several agents when there is no
empty neighbor to move to, so the population is not limited by the number of
cells. Children born in a step act only from the next step on.

Defaults: ``quantity = 1``, ``dim = 20``, ``finalTime = 60``.
"""
from __future__ import annotations

import numpy as np

from dissmodel.visualization import track_plot
from dissmodel_abm.core import Agent, AgentModel, CellSpace, Society

#: Codes of the ``state`` band.
EMPTY, FULL = 0, 1
COLORS = {EMPTY: "#1a9850", FULL: "#000000"}
LABELS = {EMPTY: "empty", FULL: "full"}


class Grower(Agent):
    def execute(self) -> None:
        if self.rng.random() < 0.2:
            self.reproduce()
        self.walk_to_empty()


@track_plot("Agents", "tab:blue")
class GrowingSociety(AgentModel):
    """
    Parameters (``setup``)
    ----------------------
    dim : int
        Width and height of the space. Default 20.
    quantity : int
        Initial number of agents. Default 1.

    Bands: ``state`` (:data:`EMPTY`, :data:`FULL`) and ``n_agents``.
    """

    agents: int = 0

    def setup(self, dim: int = 20, quantity: int = 1) -> None:
        self.dim = dim
        self.society = Society(Grower, quantity=quantity)
        self.cs = CellSpace.grid(dim)
        self.cs.create_neighborhood()
        self.place(self.society, cellspace=self.cs)
        self.cs.add_agent_band("state", lambda cell: FULL, empty=EMPTY, dtype=np.int8)
        self.agents = len(self.society)

    def execute(self) -> None:
        self.society.execute()
        self.agents = len(self.society)


__all__ = ["GrowingSociety", "Grower", "EMPTY", "FULL", "COLORS", "LABELS"]

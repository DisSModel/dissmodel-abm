"""
An agent looking for the exit of a labyrinth by random walk.

Port of ``Labyrinth`` from TerraME's ``logo`` package (version 0.5.6,
``lua/Labyrinth.lua`` and ``getLabyrinth`` in ``lua/Utils.lua``).

Rules, as in the original
-------------------------
The space is read from a map in which every cell is a wall, the exit or
empty. Agents are placed at random on any cell, walls included (TerraME's
``createPlacement`` does not look at the cell's state). Every step, each
agent looks at its eight neighbors: if one of them is the exit, the exit is
marked as found and the agent leaves the space and stops; otherwise the agent
moves to a random empty neighbor (moving diagonally between two walls is
allowed, as in the original). As in TerraME, an agent with no empty neighbor
and no exit around stops the run with an error.

Maps
----
:data:`LABYRINTHS` has the three maps of ``logo`` 0.5.6 (``room``,
``crossRoom`` and ``maze``), transcribed from ``data/*.labyrinth``: ``W`` is a
wall, ``E`` the exit and a space an empty cell. Pass ``labyrinth=`` a name or
a list of strings in the same format.

Defaults: ``quantity = 1``, ``labyrinth = "room"``, ``finalTime = 1000``.
"""
from __future__ import annotations

import numpy as np

from dissmodel_abm.core import Agent, AgentModel, CellSpace, Society

#: Codes of the ``state`` band.
WALL, EXIT, EMPTY, FOUND = 0, 1, 2, 3
COLORS = {WALL: "#000000", EXIT: "#d73027", EMPTY: "#ffffff", FOUND: "#1a9850"}
LABELS = {WALL: "wall", EXIT: "exit", EMPTY: "empty", FOUND: "found"}

_CODES = {"W": WALL, "E": EXIT, " ": EMPTY}

#: The maps of TerraME's ``logo`` 0.5.6 (``data/<name>.labyrinth``).
LABYRINTHS: dict[str, list[str]] = {
    "room": [
        "WWWWWWWWWWWWW",
        "W           W",
        "W           W",
        "W           W",
        "W           W",
        "W           E",
        "W           W",
        "W           W",
        "W           W",
        "W           W",
        "WWWWWWWWWWWWW",
    ],
    "crossRoom": [
        "WWWWWWWWWWWWW",
        "W           W",
        "W           W",
        "W     W     W",
        "W     W     W",
        "W   WWWWW   E",
        "W     W     W",
        "W     W     W",
        "W           W",
        "W           W",
        "WWWWWWWWWWWWW",
    ],
    "maze": [
        "WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW",
        "W           W            W          W",
        "W  WWWWWW   W            W          W",
        "W  W        W     WWW    W    WWWWWWW",
        "W  WWWWWWWWWWWW     WW        W     W",
        "W       W     W      WWW      W     W",
        "WWWWW   W   WWW        WWWW   W     W",
        "W           W      W      W         W",
        "W           W      WW     W         W",
        "W  WWWWWWWWWW       WWWWWWW   WWWWWWW",
        "W                W     W            W",
        "W                W     W            W",
        "WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWEWW",
    ],
}


def labyrinth_grid(lines: list[str]) -> np.ndarray:
    """``(ydim, xdim)`` array of state codes from a map (TerraME ``getLabyrinth``)."""
    xdim = len(lines[0])
    for y, line in enumerate(lines, start=1):
        if len(line) != xdim:
            raise ValueError(
                f"Line {y} does not have the same length ({len(line)}) of the first line ({xdim})."
            )
        for x, ch in enumerate(line, start=1):
            if ch not in _CODES:
                raise ValueError(f"Invalid character {ch!r} (line {y}, column {x}).")
    return np.array([[_CODES[ch] for ch in line] for line in lines], dtype=np.int8)


class Explorer(Agent):
    done: bool = False

    def execute(self) -> None:
        if self.done:
            return
        empty = []
        exit_cell = None
        for neigh in self.cell.neighborhood:
            if neigh.state == EXIT:
                exit_cell = neigh
            elif neigh.state == EMPTY:
                empty.append(neigh)

        if exit_cell is not None:
            exit_cell.state = FOUND
            self.leave()
            self.done = True
        else:
            if not empty:
                raise RuntimeError(
                    f"Agent at ({self.cell.x}, {self.cell.y}) has no empty neighbor and no exit."
                )
            self.move(empty[int(self.rng.integers(len(empty)))])


class Labyrinth(AgentModel):
    """
    Parameters (``setup``)
    ----------------------
    labyrinth : str or list of str
        Name of a map in :data:`LABYRINTHS` or the map itself. Default ``"room"``.
    quantity : int
        Number of agents. Default 1.

    Bands: ``state`` (:data:`WALL`, :data:`EXIT`, :data:`EMPTY`,
    :data:`FOUND`) and ``n_agents``.
    """

    found: int = 0

    def setup(self, labyrinth: str | list[str] = "room", quantity: int = 1) -> None:
        lines = LABYRINTHS[labyrinth] if isinstance(labyrinth, str) else labyrinth
        grid = labyrinth_grid(lines)
        ydim, xdim = grid.shape
        self.cs = CellSpace.grid(xdim, ydim)
        self.cs.add_band("state", 0, dtype=np.int8)[:] = grid
        self.cs.create_neighborhood()
        self.society = Society(Explorer, quantity=quantity)
        self.place(self.society, cellspace=self.cs)
        self.found = 0

    def execute(self) -> None:
        self.society.execute()
        self.found = int((self.cs.backend.arrays["state"] == FOUND).sum())


__all__ = [
    "Labyrinth", "Explorer", "LABYRINTHS", "labyrinth_grid",
    "WALL", "EXIT", "EMPTY", "FOUND", "COLORS", "LABELS",
]

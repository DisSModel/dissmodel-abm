"""
Heatbugs: agents that heat their cell and move to be at their ideal
temperature.

Port of ``Heatbugs`` from TerraME's ``logo`` package (version 0.5.6,
``lua/Heatbugs.lua``), itself after the NetLogo model.

Space
-----
A ``dim`` x ``dim`` grid, every cell starting at ``initial_cell_temperature``,
Moore neighborhood without wrap.

One step, as in the original
----------------------------
The cells act first (a ``CellularSpace`` Event has priority -5): each loses
``evaporation_rate`` of its heat. Then each bug, in the society's order:

1. ``diffuse``: adds ``temp * diffusion_rate / 8`` to each neighbor of its
   cell. Its own cell keeps its heat, and the amount is divided by 8 even on
   the border, where a cell has fewer neighbors: diffusion creates heat, as
   in the Lua code.
2. ``step``: its unhappiness is ``|ideal_temp - temp|`` of its cell. If it
   is unhappy at all, with probability ``random_move_chance`` it goes to the
   best cell (``decideBestCell``) and otherwise to a random neighbor, empty
   or not. The names of the original are kept, although the random move is
   the one taken with probability ``1 - random_move_chance``.
3. ``heatCell``: adds its ``output_heat`` to the cell it is in.

``decideBestCell``: a cold bug (cell below its ideal) looks for the warmest
empty neighbors, a hot one for the coolest, comparing with its own cell;
cells as warm (or as cool) as the best so far join it, and one of them,
its own cell included, is drawn at random.

Each bug draws ``ideal_temp`` in [45, 60) and ``output_heat`` in [10, 20).

Defaults: ``quantity = 50``, ``dim = 100``, ``finalTime = 100``,
``evaporation_rate = 0.04``, ``initial_cell_temperature = 10``,
``diffusion_rate = 0.9``, ``random_move_chance = 0.5``.
"""
from __future__ import annotations

import numpy as np

from dissmodel.visualization import track_plot
from dissmodel_abm.core import Agent, AgentModel, CellSpace, Society


class Bug(Agent):
    ideal_temp: float = 0.0
    output_heat: float = 0.0
    unhappiness: float = 1.0

    def init(self) -> None:
        m = self.model
        lo, hi = m.ideal_temperature
        self.ideal_temp = lo + self.rng.random() * (hi - lo)
        lo, hi = m.output_heat
        self.output_heat = lo + self.rng.random() * (hi - lo)
        self.unhappiness = 1.0

    def diffuse(self) -> None:
        cell = self.cell
        amount = (cell.temp * self.model.diffusion_rate) / 8
        for n in cell.neighborhood:
            n.temp = n.temp + amount

    def decide_best_cell(self):
        curr = self.cell
        best = [curr]
        diff = curr.temp
        cold = curr.temp < self.ideal_temp
        for n in curr.neighborhood:
            if not n.is_empty():
                continue
            t = n.temp
            if (t > diff) if cold else (t < diff):
                diff = t
                best = [n]
            elif t == diff:
                best.append(n)
        return best[int(self.rng.integers(len(best)))]

    def step(self) -> None:
        self.unhappiness = abs(self.ideal_temp - self.cell.temp)
        if self.unhappiness > 0:
            if self.rng.random() < self.model.random_move_chance:
                target = self.decide_best_cell()
            else:
                target = self.cell.neighborhood.sample()
            self.move(target)

    def execute(self) -> None:
        self.diffuse()
        self.step()
        self.cell.temp = self.cell.temp + self.output_heat


@track_plot("Unhappiness", "tab:red")
class Heatbugs(AgentModel):
    """
    Parameters (``setup``)
    ----------------------
    See the module docstring. ``ideal_temperature`` and ``output_heat`` are
    ``(min, max)`` pairs; ``max_temperature`` only caps the ``color`` band.

    Bands: ``temp``, ``color`` and ``n_agents``.
    """

    unhappiness: float = 0.0

    def setup(
        self,
        quantity: int = 50,
        dim: int = 100,
        evaporation_rate: float = 0.04,
        initial_cell_temperature: float = 10.0,
        max_temperature: float = 150.0,
        ideal_temperature: tuple[float, float] = (45.0, 60.0),
        output_heat: tuple[float, float] = (10.0, 20.0),
        diffusion_rate: float = 0.9,
        random_move_chance: float = 0.5,
    ) -> None:
        self.dim = dim
        self.evaporation_rate = evaporation_rate
        self.max_temperature = max_temperature
        self.ideal_temperature = ideal_temperature
        self.output_heat = output_heat
        self.diffusion_rate = diffusion_rate
        self.random_move_chance = random_move_chance
        self.cs = CellSpace.grid(dim)
        self.cs.add_band("temp", float(initial_cell_temperature), dtype=np.float64)
        self.cs.add_band("color", 0.0, dtype=np.float64)
        self.cs.create_neighborhood()
        self.society = Society(Bug, quantity=quantity)
        self.place(self.society, cellspace=self.cs)
        self.unhappiness = float(sum(b.unhappiness for b in self.society))

    def execute(self) -> None:
        arrays = self.cs.backend.arrays
        arrays["temp"] *= 1 - self.evaporation_rate
        arrays["color"] = np.minimum(arrays["temp"], self.max_temperature)
        self.society.execute()
        self.unhappiness = float(sum(b.unhappiness for b in self.society))

    @property
    def mean_temperature(self) -> float:
        return float(self.cs.backend.arrays["temp"].mean())


__all__ = ["Heatbugs", "Bug"]

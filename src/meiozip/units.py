"""Reduced units: inside the engine, sigma = kT = D = 1."""

from typing import NamedTuple


class Units(NamedTuple):
    """The three values that set all the units (section `units`)."""
    b: float    # bead size, nm: the length unit, sigma
    kT: float   # thermal energy, pN nm: the energy unit
    D: float    # diffusion of a free bead, nm^2/s

    @property
    def tau(self):
        """The time unit, s: a free bead diffuses its own size, b^2 / D."""
        return self.b ** 2 / self.D

    # Physical -> reduced
    def length(self, nm):
        return nm / self.b

    def time(self, s):
        return s / self.tau

    def rate(self, per_s):
        return per_s * self.tau

    def force(self, pN):
        return pN * self.b / self.kT

    def stiffness(self, pN_per_nm):
        return pN_per_nm * self.b ** 2 / self.kT

    # Reduced -> physical
    def nm(self, length):
        return length * self.b

    def seconds(self, time):
        return time * self.tau

    def pN(self, force):
        return force * self.kT / self.b


def make_units(config):
    u = config["units"]
    return Units(b=float(u["b"]), kT=float(u["kT"]), D=float(u["D"]))

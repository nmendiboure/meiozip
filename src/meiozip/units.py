"""Reduced units: the engine computes with sigma = kT = D = 1.

Three physical values, in the `units` section of the config, set them:
    sigma = b         size of a bead, nm
    energy = kT       thermal energy, pN nm
    tau = b^2 / D     time for a free bead to diffuse its own size, s
(D: diffusion coefficient of a free bead, nm^2/s)
Every other unit follows: force kT / b (pN), stiffness kT / b^2 (pN/nm),
rate 1 / tau (1/s). A Brownian engine has no mass, so these three are all.

The config gives the polymer (axis, physics.dt) in reduced units and the
biology (nucleus, telomeres, SC, durations) in nm, s and pN. All the
conversions go through this file, in and out.
"""

from typing import NamedTuple


class Units(NamedTuple):
    b: float    # nm
    kT: float   # pN nm
    D: float    # nm^2/s

    @property
    def tau(self):
        """Time unit, s."""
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

"""Absorbed dose, from a closed-form model, and the dose limits a plan spends up to.

The dose is the energy the crystal absorbs per unit mass. For a beam of photon energy E
whose fluence over the irradiated part of the crystal is Φ photons per unit area, in a
crystal of thickness t along the beam:

    D = Φ · E · (μ_abs / ρ) · (1 − exp(−μ t)) / (μ t)

``μ_abs / ρ`` is the crystal's photoelectric mass absorption coefficient, from its
elements' f'' (σ = 2 r_e λ f'', Cromer & Liberman, as gemmi computes it); all of the
photoelectron's energy is taken to stay in the crystal. ``μ t`` is the attenuation
through the crystal. At 12.4 keV this gives about 2000 photons/µm² per Gy for a protein
crystal, Holton's (2009) rule of thumb.

Left out, so the dose is an estimate (marked ``source: analytic``): Compton scattering
(a few per cent at these energies), photoelectrons escaping small crystals, fluorescence
escape from heavy atoms, and the change of the irradiated volume with rotation.
RADDOSE-3D (Zeldin, Gerstel & Garman 2013) models all of these; it is a later step.

The average dose over the irradiated volume is reported, which for a beam matched to the
crystal is the dose the whole crystal receives.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, sqrt

import gemmi

HC = 12.398419843  # keV Å
R_E = 2.8179403262e-13  # classical electron radius, cm
N_A = 6.02214076e23
KEV = 1.602176634e-16  # J
FWHM_SIGMA = 2.0 * sqrt(2.0 * 0.6931471805599453)

# An average residue (protein.py's H8 C5 N1.5 O1.2) with the sulfur of methionine and
# cysteine, about 4% of residues together.
RESIDUE = {"H": 8.0, "C": 5.0, "N": 1.5, "O": 1.2, "S": 0.04}
WATER = {"H": 2.0, "O": 1.0}
PROTEIN_DENSITY = 1.35  # g/cm³ (Fischer et al. 2004)
WATER_DENSITY = 1.0


@dataclass(frozen=True)
class Composition:
    """A crystal of protein and water: the solvent's fraction of the volume."""

    solvent_fraction: float = 0.5

    def density(self) -> float:
        s = self.solvent_fraction
        return (1.0 - s) * PROTEIN_DENSITY + s * WATER_DENSITY

    def mass_fractions(self) -> dict[str, float]:
        s = self.solvent_fraction
        out: dict[str, float] = {}
        for formula, mass in ((RESIDUE, (1 - s) * PROTEIN_DENSITY), (WATER, s * WATER_DENSITY)):
            weight = sum(n * gemmi.Element(el).weight for el, n in formula.items())
            for el, n in formula.items():
                share = mass * n * gemmi.Element(el).weight / weight
                out[el] = out.get(el, 0.0) + share
        total = sum(out.values())
        return {el: v / total for el, v in out.items()}


def mass_absorption(fractions: dict[str, float], energy_kev: float) -> float:
    """Photoelectric mass absorption coefficient, cm²/g, of a mixture by mass fraction."""
    wavelength_cm = HC / energy_kev * 1e-8
    mu = 0.0
    for el, w in fractions.items():
        e = gemmi.Element(el)
        _, fpp = gemmi.cromer_liberman(z=e.atomic_number, energy=energy_kev * 1000.0)
        sigma = 2.0 * R_E * wavelength_cm * fpp  # cm² per atom
        mu += w * sigma * N_A / e.weight
    return mu


@dataclass(frozen=True)
class Beam:
    flux: float  # photons per second at the sample, at full transmission
    size_um: tuple[float, float]  # along the spindle, across it: full widths (FWHM if Gaussian)
    profile: str = "tophat"  # or "gaussian"


@dataclass(frozen=True)
class Crystal:
    size_um: tuple[float, float, float]  # along the spindle, across it, along the beam
    composition: Composition = Composition()


def fluence_rate(beam: Beam, crystal: Crystal) -> float:
    """Photons per second per µm², averaged over the irradiated part of the crystal's face:
    the crystal within the beam's full width."""
    w, h = beam.size_um
    cw, ch = min(w, crystal.size_um[0]), min(h, crystal.size_um[1])
    if beam.profile == "tophat":
        return beam.flux / (w * h)
    if beam.profile == "gaussian":
        fx = erf(cw / (2.0 * sqrt(2.0) * w / FWHM_SIGMA))
        fy = erf(ch / (2.0 * sqrt(2.0) * h / FWHM_SIGMA))
        return beam.flux * fx * fy / (cw * ch)
    raise ValueError(f"beam profile must be tophat or gaussian, not {beam.profile}")


def gray_per_fluence(energy_kev: float, crystal: Crystal) -> float:
    """Gy per photon/µm², with the attenuation through the crystal's depth."""
    comp = crystal.composition
    mu_rho = mass_absorption(comp.mass_fractions(), energy_kev)
    mu_t = mu_rho * comp.density() * crystal.size_um[2] * 1e-4
    attenuation = (1.0 - exp(-mu_t)) / mu_t if mu_t > 1e-9 else 1.0
    # photons/µm² -> /cm² (1e8); J/g -> J/kg (1e3)
    return 1e8 * energy_kev * KEV * mu_rho * 1e3 * attenuation


def dose_rate(beam: Beam, crystal: Crystal, energy_kev: float) -> float:
    """Gy per second at full transmission."""
    return fluence_rate(beam, crystal) * gray_per_fluence(energy_kev, crystal)


# Dose limits, MGy. Each is a setting; see docs/plan.md for the basis.
NATIVE_CAP = 30.0  # Owen, Rudiño-Piñera & Garman (2006)
NATIVE_PER_ANGSTROM = 10.0  # Howells et al. (2009); Holton & Frankel (2010)
ANOMALOUS = 5.0  # sulfur SAD: 4-5 MGy keeps specific damage tolerable
ROOM_TEMPERATURE = 0.2  # about half the 0.1-0.4 MGy half-doses at room temperature


@dataclass(frozen=True)
class DoseLimits:
    native_cap: float = NATIVE_CAP
    native_per_angstrom: float = NATIVE_PER_ANGSTROM
    anomalous: float = ANOMALOUS
    room_temperature: float = ROOM_TEMPERATURE
    override: float | None = None  # one limit for every plan, MGy

    def limit(self, d: float, mode: str, temperature: str) -> tuple[float, str]:
        """The dose limit, MGy, for data to ``d`` Å, and what it is."""
        if self.override is not None:
            return self.override, "given"
        native = min(self.native_cap, self.native_per_angstrom * d)
        basis = (
            f"{self.native_cap:g} MGy"
            if native == self.native_cap
            else f"{self.native_per_angstrom:g} MGy per Å"
        )
        if temperature == "room":
            if self.room_temperature < native:
                return self.room_temperature, "room temperature"
            return native, basis
        if mode == "anomalous" and self.anomalous < native:
            return self.anomalous, "anomalous"
        return native, basis

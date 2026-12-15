"""Electron-optics and sampling-physics helpers for the CNT agent.

Scope and honesty notes
-----------------------
This module implements a *forward-model* CTF width inversion in the same
conventions as the organiser simulator (cab-ucf/tem_sim):

* relativistic electron wavelength (same constants as ``tem_optics``);
* Krivanek aberration phase, negative defocus = underfocus;
* default spherical aberration Cs = 1.0 mm (the simulator's lab6 scope)
  and accelerating voltage 80 kV (the agent sets ``ht = 80_000``);
* extended Scherzer defocus  -1.2*sqrt(Cs*lambda)  (≈ -77.5 nm at 80 kV, Cs=1 mm).

A hollow tube is modelled as a projected cylindrical shell (0.34 nm walls).
Its weak-phase exit wave is propagated through the aberration function
``exp(-i*chi)`` with a mild spatial-frequency envelope, and the same
difference-of-Gaussians feature used by ``measure.measure`` is applied to
locate the two wall peaks.  Repeating this for a grid of true diameters
gives a forward map ``apparent = F(true; defocus, Cs, V)`` which is
numerically inverted (monotone interpolation).

Two inversion modes are provided:

``absolute``
    ``physical = F^{-1}(apparent)`` directly.  Use only after the forward
    model has been validated/fitted against the training audit for the
    instrument in question; the simulator's multislice image formation is
    richer than this 1-D weak-phase model.

``relative`` (default)
    ``physical = apparent + F^{-1}_{df}(apparent) - F^{-1}_{df_ref}(apparent)``.
    This keeps whatever constant/geometric bias was already absorbed by
    the legacy empirical width calibration at the reference defocus, and
    only removes the *change* in fringe spacing caused by defocus away
    from that reference.  It therefore composes safely with the existing
    ``correct_width`` ramp instead of double-counting it.  At
    ``df == df_ref`` the correction is exactly zero, so legacy behaviour
    at the reference optics is preserved.

Visibility model
----------------
``VisibilityModel`` is a bounded, monotone, physics-informed prior for the
probability that a tube of a given diameter is detected at a given pixel
size / exposure.  It is deliberately *not* presented as fitted truth:
its parameters should be refitted on the training audit (matched
detections vs. accessible simulator truth) before being trusted
 quantitatively.  The CDF update uses it only through clipped relative
weights ``p_ref/p``, so a mis-scaled absolute probability has limited
effect, while the thin-tube up-weighting is robust.

Length bias: ``length_bias_weight`` optionally down-weights long
(intersected-more-often) tubes.  Censored (edge-truncated) tubes get a
neutral factor because their true contour length is unknown.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d

# Physical constants (identical values to tem_sim crates/optics).
H = 6.626_070_15e-34
ME = 9.109_383_7e-31
QE = 1.602_176_634e-19
CL = 299_792_458.0

WALL_NM = 0.34          # graphene wall thickness / inter-wall spacing (nm)
DEFAULT_VOLTAGE_V = 80_000.0
DEFAULT_CS_MM = 1.0     # tem_sim lab6 scope Cs = 1.0e-3 m


# ------------------------------------------------------------------ CTF basics
def electron_wavelength_nm(voltage_v: float) -> float:
    """Relativistic de Broglie wavelength in nm."""
    v = float(voltage_v)
    if v <= 0:
        raise ValueError("voltage must be positive")
    lam_m = H / np.sqrt(2.0 * ME * QE * v * (1.0 + QE * v / (2.0 * ME * CL * CL)))
    return float(lam_m * 1e9)


def scherzer_defocus_nm(cs_mm: float = DEFAULT_CS_MM,
                        voltage_v: float = DEFAULT_VOLTAGE_V) -> float:
    """Extended Scherzer defocus (nm), Krivanek sign (negative = underfocus)."""
    lam = electron_wavelength_nm(voltage_v)
    return float(-1.2 * np.sqrt(float(cs_mm) * 1e6 * lam))


def aberration_phase(q_per_nm, defocus_nm: float, cs_mm: float = DEFAULT_CS_MM,
                     voltage_v: float = DEFAULT_VOLTAGE_V):
    """chi(q) in radians for spatial frequency q (cycles/nm).

    chi = pi*lambda*q^2 * (C1 + 0.5*Cs*lambda^2*q^2),  with C1 = defocus_nm
    (Krivanek sign convention used by tem_sim: negative = underfocus).
    """
    lam = electron_wavelength_nm(voltage_v)
    q = np.asarray(q_per_nm, dtype=float)
    cs_nm = float(cs_mm) * 1e6
    return np.pi * lam * q * q * (float(defocus_nm) + 0.5 * cs_nm * (lam * q) ** 2)


def ctf(q_per_nm, defocus_nm: float, cs_mm: float = DEFAULT_CS_MM,
        voltage_v: float = DEFAULT_VOLTAGE_V):
    """Weak-phase contrast transfer function, sin(chi) (sign convention aside)."""
    return np.sin(aberration_phase(q_per_nm, defocus_nm, cs_mm, voltage_v))


def _projected_shell_thickness(x: np.ndarray, diameter_nm: float,
                               n_walls: int = 1) -> np.ndarray:
    """Projected material path length (nm) through a hollow tube along the beam.

    ``n_walls`` nested 0.34 nm shells separated by 0.34 nm gaps are summed;
    the outermost shell defines ``diameter_nm``.
    """
    r_out0 = float(diameter_nm) / 2.0
    t = np.zeros_like(x, dtype=float)
    for k in range(max(1, int(n_walls))):
        r_out = r_out0 - k * 2.0 * WALL_NM
        r_in = r_out - WALL_NM
        if r_out <= 0:
            break
        ax = np.abs(x)
        seg = np.zeros_like(x)
        inside = ax < max(r_in, 0.0)
        inwall = (ax >= max(r_in, 0.0)) & (ax < r_out)
        if r_in > 0:
            seg[inside] = 2.0 * (np.sqrt(np.maximum(r_out**2 - x[inside] ** 2, 0.0))
                                 - np.sqrt(np.maximum(r_in**2 - x[inside] ** 2, 0.0)))
        else:
            seg[inside] = 2.0 * np.sqrt(np.maximum(r_out**2 - x[inside] ** 2, 0.0))
        seg[inwall] = 2.0 * np.sqrt(np.maximum(r_out**2 - x[inwall] ** 2, 0.0))
        t += seg
    return t


def _parabolic_vertex(x, f, j):
    if j <= 0 or j >= len(f) - 1:
        return float(x[j])
    den = f[j - 1] - 2.0 * f[j] + f[j + 1]
    if den == 0:
        return float(x[j])
    off = np.clip(0.5 * (f[j - 1] - f[j + 1]) / den, -1.0, 1.0)
    return float(x[j] + off * (x[1] - x[0]))


class CTFWidthInverter:
    """Forward-simulate apparent fringe spacing and invert it.

    Parameters mirror the simulator optics.  ``mode="relative"`` (default)
    only corrects for defocus *changes* relative to ``reference_defocus_nm``;
    ``mode="absolute"`` returns the full forward-model inversion.
    """

    def __init__(self, cs_mm: float = DEFAULT_CS_MM,
                 voltage_v: float = DEFAULT_VOLTAGE_V,
                 reference_defocus_nm: float = -42.0,
                 mode: str = "relative",
                 phase_per_nm: float = 0.25,
                 dx_nm: float = 0.025,
                 envelope_q_per_nm: float = 3.0,
                 max_correction_nm: float = 2.0):
        if mode not in ("relative", "absolute"):
            raise ValueError("mode must be 'relative' or 'absolute'")
        self.cs_mm = float(cs_mm)
        self.voltage_v = float(voltage_v)
        self.reference_defocus_nm = float(reference_defocus_nm)
        self.mode = mode
        self.phase_per_nm = float(phase_per_nm)
        self.dx_nm = float(dx_nm)
        self.envelope_q = float(envelope_q_per_nm)
        self.max_correction_nm = float(max_correction_nm)
        self._cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    # -- forward model ----------------------------------------------------
    def apparent_spacing(self, true_diameter_nm: float, defocus_nm: float,
                         n_walls: int = 1) -> float:
        """Simulated apparent fringe spacing for a true outer diameter."""
        d = float(true_diameter_nm)
        if d <= 0:
            return float("nan")
        dx = self.dx_nm
        width = max(160.0, 10.0 * d)
        n = int(round(width / dx))
        x = (np.arange(n) - n / 2) * dx
        thick = _projected_shell_thickness(x, d, n_walls=n_walls)
        psi = np.exp(1j * self.phase_per_nm * thick)
        q = np.fft.fftfreq(n, d=dx)
        chi = aberration_phase(q, float(defocus_nm), self.cs_mm, self.voltage_v)
        env = np.exp(-0.5 * (q / self.envelope_q) ** 4)
        img = np.abs(np.fft.ifft(np.fft.fft(psi) * np.exp(-1j * chi) * env)) ** 2
        # Detector feature used by measure.measure (inverted image, DoG).
        neg = -img
        feat = (gaussian_filter1d(neg, 0.105 / dx, mode="nearest")
                - gaussian_filter1d(neg, 0.8 / dx, mode="nearest"))
        peaks = []
        window = min(1.2, 0.45 * d)
        for centre in (-d / 2.0, d / 2.0):
            cand = np.where(np.abs(x - centre) <= max(window, 2 * dx))[0]
            if len(cand) == 0:
                return float("nan")
            j = cand[np.argmax(feat[cand])]
            peaks.append(_parabolic_vertex(x, feat, int(j)))
        spacing = peaks[1] - peaks[0]
        # Unresolved tubes merge into one central maximum: not invertible.
        if not np.isfinite(spacing) or spacing < 0.3:
            return float("nan")
        return float(spacing)

    def _lookup(self, defocus_nm: float):
        key = round(float(defocus_nm), 3)
        if key in self._cache:
            return self._cache[key]
        true_grid = np.geomspace(0.5, 32.0, 140)
        apparent = np.array([self.apparent_spacing(d, float(defocus_nm))
                             for d in true_grid])
        ok = np.isfinite(apparent) & (apparent > 0.3)
        true_grid, apparent = true_grid[ok], apparent[ok]
        if len(true_grid) < 5:  # fall back to identity
            true_grid = np.array([0.4, 32.0]); apparent = true_grid.copy()
        # Enforce a monotone forward map for interpolation/inversion.
        apparent = np.maximum.accumulate(apparent)
        keep = np.r_[True, np.diff(apparent) > 1e-9]
        out = (true_grid[keep], apparent[keep])
        self._cache[key] = out
        return out

    def invert(self, apparent_nm: float, defocus_nm: float) -> float:
        """Absolute forward-model inversion apparent -> true (nm)."""
        true_grid, app_grid = self._lookup(float(defocus_nm))
        return float(np.interp(float(apparent_nm), app_grid, true_grid))

    def model_bias_nm(self, true_diameter_nm: float, defocus_nm: float) -> float:
        """Forward-model bias apparent-true at this defocus (nm)."""
        return float(self.apparent_spacing(true_diameter_nm, float(defocus_nm))
                     - float(true_diameter_nm))

    def physical_diameter(self, apparent_nm: float, defocus_nm: float) -> float:
        """Physics-corrected diameter (nm) under the configured mode."""
        app = float(apparent_nm)
        df = float(defocus_nm)
        if self.mode == "absolute":
            phys = self.invert(app, df)
        else:  # relative: remove only the defocus-induced change in bias
            phys = app + self.invert(app, df) - self.invert(app, self.reference_defocus_nm)
        corr = float(np.clip(phys - app, -self.max_correction_nm, self.max_correction_nm))
        return float(max(0.4, app + corr))

    def correction(self, apparent_nm: float, defocus_nm: float) -> float:
        return float(self.physical_diameter(apparent_nm, defocus_nm) - float(apparent_nm))


# ------------------------------------------------------------------ visibility
@dataclass
class VisibilityModel:
    """Bounded monotone detection-probability prior (to be fitted on audit data).

    p(d) rises with diameter (more projected material / walls), falls when
    the diameter is sampled by too few pixels, and rises weakly with dose
    (exposure).  All effects are deliberately gentle; ``weight`` returns a
    clipped ratio relative to a reference diameter so the CDF update can
    use it without trusting the absolute probability scale.
    """

    intercept: float = 0.2
    diameter_slope: float = 1.15
    reference_diameter_nm: float = 1.4
    pixel_penalty: float = 1.4
    dose_weight: float = 0.25
    reference_exposure_s: float = 1.5
    min_probability: float = 0.03
    max_probability: float = 0.985
    max_weight: float = 4.0
    min_weight: float = 0.5

    def probability(self, diameter_nm: float, pixel_nm: float = 0.0,
                    exposure_s: float | None = None) -> float:
        d = max(float(diameter_nm), 0.1)
        z = self.intercept + self.diameter_slope * np.log(d / self.reference_diameter_nm)
        if pixel_nm and float(pixel_nm) > 0:
            samples_across = d / float(pixel_nm)
            z -= self.pixel_penalty * np.exp(-samples_across / 4.0)
        if exposure_s:
            z += self.dose_weight * np.log(max(float(exposure_s), 1e-6)
                                            / self.reference_exposure_s)
        p = 1.0 / (1.0 + np.exp(-float(z)))
        return float(np.clip(p, self.min_probability, self.max_probability))

    def reference_probability(self, pixel_nm: float = 0.0,
                              exposure_s: float | None = None,
                              reference_diameter_nm: float = 2.5) -> float:
        return self.probability(reference_diameter_nm, pixel_nm, exposure_s)

    def weight(self, diameter_nm: float, pixel_nm: float = 0.0,
               exposure_s: float | None = None) -> float:
        """Inverse-visibility weight relative to the reference diameter, clipped."""
        p = self.probability(diameter_nm, pixel_nm, exposure_s)
        p_ref = self.reference_probability(pixel_nm, exposure_s)
        return float(np.clip(p_ref / max(p, 1e-9), self.min_weight, self.max_weight))


DEFAULT_VISIBILITY_MODEL = VisibilityModel()


def length_bias_weight(visible_length_nm: float, censored: bool,
                       reference_length_nm: float,
                       min_weight: float = 0.5, max_weight: float = 2.0) -> float:
    """Inverse-visible-length weight (inspection-paradox correction).

    Neutral (1.0) for censored tubes, whose true contour length is unknown,
    and when no usable reference length is available.
    """
    if censored or not reference_length_nm or float(reference_length_nm) <= 0 \
            or float(visible_length_nm) <= 0:
        return 1.0
    return float(np.clip(float(reference_length_nm) / float(visible_length_nm),
                         min_weight, max_weight))

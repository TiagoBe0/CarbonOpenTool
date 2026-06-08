"""Static structure factor S(k) from the radial distribution function g(r).

S(k) is computed via the sine Fourier transform of [g(r) − 1]:

    S(k) = 1 + 4πρ ∫₀^∞ [g(r) − 1] r sin(kr) / k  dr

This is exact for a monatomic isotropic system and allows direct comparison
with X-ray or neutron diffraction experiments.

Reference: Frenkel & Smit, "Understanding Molecular Simulation", Ch. 4.
"""

from __future__ import annotations

import numpy as np

from ..core.atoms import AtomicSystem
from .rdf import rdf_from_frame


def calculate_structure_factor(
    r: np.ndarray,
    g_r: np.ndarray,
    density: float,
    k_max: float = 20.0,
    n_k: int = 500,
    k_min: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute S(k) from g(r) via sine Fourier transform.

    Parameters
    ----------
    r : (n_bins,) bin centers in Å  (must start near 0 or from r_min)
    g_r : (n_bins,) radial distribution function
    density : number density in atoms/Å³
    k_max : maximum wavevector in Å⁻¹
    n_k : number of k-points
    k_min : minimum wavevector in Å⁻¹ (avoid k≈0 divergence)

    Returns
    -------
    k : (n_k,) wavevector in Å⁻¹
    S_k : (n_k,) static structure factor
    """
    dr = r[1] - r[0]
    k = np.linspace(k_min, k_max, n_k)

    # Integrand: [g(r) − 1] * r  — shape (n_r,)
    h_r = (g_r - 1.0) * r  # (n_r,)

    # Vectorized sine transform: (n_k, n_r) @ (n_r,) → (n_k,)
    # sin(k r) matrix: (n_k, n_r)
    sin_mat = np.sin(np.outer(k, r))  # (n_k, n_r)

    integral = (sin_mat @ h_r) * dr  # (n_k,)

    # S(k) = 1 + 4πρ/k * ∫ [g(r)-1] r sin(kr) dr
    S_k = 1.0 + (4.0 * np.pi * density / k) * integral

    return k, S_k


def structure_factor_from_frame(
    frame: AtomicSystem,
    r_max: float = 6.0,
    n_bins: int = 300,
    r_min: float = 0.5,
    k_max: float = 20.0,
    n_k: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute S(k) directly from an AtomicSystem frame.

    Parameters
    ----------
    frame : AtomicSystem
    r_max : max distance for internal g(r) calculation in Å
    n_bins : bins for g(r) (higher resolution → better S(k))
    r_min : lower bound for g(r) bins
    k_max : maximum wavevector in Å⁻¹
    n_k : number of k-points in S(k)

    Returns
    -------
    k, S_k
    """
    r, g_r, _ = rdf_from_frame(frame, r_max=r_max, n_bins=n_bins, r_min=r_min)
    density = frame.density
    return calculate_structure_factor(r, g_r, density, k_max=k_max, n_k=n_k)

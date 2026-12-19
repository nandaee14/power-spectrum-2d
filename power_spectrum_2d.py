"""
Power spectrum of a 2D Gaussian random field
============================================

Goal: understand the main statistical test used to check generated mock
data in cosmology (for example in CosmoGLINT, Moriwaki et al. 2025):
a generated field is only useful if its power spectrum and its one-point
(pixel value) distribution match those of the original data.

What this script does:
1. Builds a 2D random field with a KNOWN power spectrum, P(k) ~ k^(-n).
2. Measures the power spectrum of that field (FFT + averaging in rings of k).
3. Checks that the measured P(k) matches the input P(k).
4. Plots the field, its pixel-value histogram (one-point statistic)
   and its power spectrum (two-point statistic).

Run:  python power_spectrum_2d.py
Needs: numpy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt

N = 256            # grid size: N x N pixels
SLOPE = 2.0        # input spectrum P(k) ~ k^(-SLOPE)
SEED = 42          # fixed seed so results are reproducible
rng = np.random.default_rng(SEED)


def wavenumber_grid(n):
    """Return |k| for every Fourier mode of an n x n grid (units: cycles per box)."""
    k1d = np.fft.fftfreq(n) * n
    kx, ky = np.meshgrid(k1d, k1d, indexing="ij")
    return np.sqrt(kx**2 + ky**2)


def input_spectrum(k, slope=SLOPE):
    """The power spectrum we put into the field. P(0) is set to 0 (zero mean)."""
    p = np.zeros_like(k)
    p[k > 0] = k[k > 0] ** (-slope)
    return p


def make_gaussian_field(n, slope=SLOPE):
    """
    Make a Gaussian random field with power spectrum P(k).
    Idea: start with white noise (equal power at every k), go to Fourier
    space, multiply each mode by sqrt(P(k)), and come back.
    """
    white = rng.normal(size=(n, n))
    white_k = np.fft.fft2(white)
    k = wavenumber_grid(n)
    field_k = white_k * np.sqrt(input_spectrum(k, slope))
    return np.fft.ifft2(field_k).real


def measure_power_spectrum(field, n_bins=40):
    """
    Measure P(k): Fourier transform, take |delta_k|^2, then average the
    modes inside rings of similar |k| (the field is isotropic, so only
    the length of k matters, not its direction).
    """
    n = field.shape[0]
    delta_k = np.fft.fft2(field)
    power = np.abs(delta_k) ** 2 / n**2          # normalised so white noise gives ~1
    k = wavenumber_grid(n)

    bins = np.logspace(0, np.log10(n / 2), n_bins + 1)
    k_centres, p_means, counts = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        in_ring = (k >= lo) & (k < hi)
        if in_ring.sum() == 0:
            continue
        k_centres.append(k[in_ring].mean())
        p_means.append(power[in_ring].mean())
        counts.append(in_ring.sum())
    return np.array(k_centres), np.array(p_means), np.array(counts)


def main():
    field = make_gaussian_field(N)
    k, p_measured, counts = measure_power_spectrum(field)
    p_expected = input_spectrum(k)

    # Check: measured / expected should be close to 1.
    # Scatter is larger at small k because there are only a few modes there
    # ("cosmic variance"): the error on a ring average is about 1/sqrt(modes).
    ratio = p_measured / p_expected
    print(f"Grid: {N} x {N}, input slope: {SLOPE}")
    print(f"{'k':>8} {'modes':>7} {'P_meas/P_in':>12} {'expected scatter':>17}")
    for ki, ci, ri in zip(k, counts, ratio):
        print(f"{ki:8.2f} {ci:7d} {ri:12.3f} {1/np.sqrt(ci):17.3f}")
    good = counts > 50
    print(f"\nMean ratio for rings with >50 modes: {ratio[good].mean():.3f} (ideal: 1.000)")

    # Fit the slope in log-log space as a second check
    fit_slope = -np.polyfit(np.log(k[good]), np.log(p_measured[good]), 1)[0]
    print(f"Fitted slope: {fit_slope:.3f} (input: {SLOPE})")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    im = ax[0].imshow(field, cmap="magma")
    ax[0].set_title("2D Gaussian random field")
    fig.colorbar(im, ax=ax[0], fraction=0.046)

    ax[1].hist(field.ravel(), bins=60, density=True, color="tab:blue", alpha=0.7)
    x = np.linspace(field.min(), field.max(), 200)
    s = field.std()
    ax[1].plot(x, np.exp(-x**2 / (2 * s**2)) / np.sqrt(2 * np.pi * s**2), "k--",
               label="Gaussian, same std")
    ax[1].set_title("One-point statistic: pixel histogram")
    ax[1].set_xlabel("pixel value")
    ax[1].legend()

    ax[2].loglog(k, p_measured, "o", label="measured")
    ax[2].loglog(k, p_expected, "k--", label=f"input  P(k) ~ k^-{SLOPE:g}")
    ax[2].set_title("Two-point statistic: power spectrum")
    ax[2].set_xlabel("k  (cycles per box)")
    ax[2].set_ylabel("P(k)")
    ax[2].legend()

    plt.tight_layout()
    plt.savefig("power_spectrum_2d.png", dpi=130)
    print("\nSaved figure: power_spectrum_2d.png")


if __name__ == "__main__":
    main()

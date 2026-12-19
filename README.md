# Power spectrum of a 2D Gaussian random field
This is a learning example. I wrote it with the help of AI tool combined with my own understanding of training, testing models and ran it to study how power spectrum tests work.

A small learning project on the statistics used to check generated mock data in cosmology.

Generative models in cosmology (for example CosmoGLINT, Moriwaki et al. 2025) are tested by checking that the generated maps reproduce the **one-point statistic** (the distribution of pixel or voxel values) and the **two-point statistic** (the power spectrum) of the original simulation. This project builds both tests from scratch on a field where the correct answer is known.

## What it does

1. Builds a 2D Gaussian random field with a known power spectrum, P(k) ∝ k⁻².
2. Measures the power spectrum with an FFT, averaging the modes in rings of equal |k|.
3. Compares the measured spectrum with the input spectrum.
4. Plots the field, its pixel histogram and its power spectrum.

## Result

![result](power_spectrum_2d.png)

- Fitted slope: **2.001** (input 2.0).
- Measured/input ratio for well-sampled rings: **1.014** (ideal 1.000).
- At small k there are only a few modes per ring, so the scatter is larger (about 1/√modes). This is the same "cosmic variance" limit that affects real surveys.

## Run

```
pip install numpy matplotlib
python power_spectrum_2d.py
```

## What I want to learn next

The power spectrum fully describes a Gaussian field, but real cosmic structure is non-Gaussian. Next I want to understand which higher-order statistics (for example the bispectrum) are used to check that generated maps also reproduce non-Gaussian features.

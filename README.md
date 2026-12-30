# Obstructed beam fidelity

Habib Hamam · v1.3.0 · MIT

Replication software for *Where does the damage go? Intensity and coherence in the self-healing of obstructed beams*. All inputs are synthetic. No external data or network access is needed after installation.

## Run

Use Python 3.12 in a fresh environment. Install the numerical dependencies with `python -m pip install -r requirements.txt`. Run `python reproduce.py` for groups A–D `python receiver.py` for the receiver tests and `python limit.py` for the low-coherence limit from this folder or open the executed notebook in Jupyter and run all cells. Allow about 6 GB of memory and one hour. Reference PDFs and results.json are supplied at the top level. Regenerated copies go to outputs/ (on Colab, /content/outputs). Run `python validate.py` to check reference data and, if available, regenerated data.

## Reading results.json

- law_coherent and law_gsm give distance scans in Gaussian Rayleigh ranges. Compare the transmitted fraction on each grid with its own intensity floor.
- full_field_fidelity uses a separate 384 by 384 grid. The finite mask edge changes the sampled transmission slightly.
- exchange_table uses mask keys 1 and 1.5 for half and three-quarter blockage. The reference is at the brightest point of the quarter opening. exchange_sweep uses eight weighted reference points per setting. Cmin and Cmax describe variation across those points.
- position uses 0.03 mm as a sensitivity case. width_check contains both peak displacements and the 0.20 mm results at 0, 70 and 200 mm. These simulations do not establish the settings used by another laboratory.
- link gives the focal-plane scores of a cross-phase image link (doi 10.1103/PhysRevApplied.17.024043) with a half-plane obstacle at four positions, with and without the cross-phase. The coherence score is a mean over 64 weighted reference points. wider_window repeats two cases on a larger grid.
- zeros and phase give radial transmission integrals and a phase-only example.

B is squared intensity affinity. C compares squared coherence moduli over lit points. Neither captures all phase information. Values near unity depend on the chosen measurement. Random sampling uses a fixed seed, but near ties and numerical libraries may change sampled references. The checks use tolerances.

## Low-coherence limit

limit.json contains the limit computed from source-intensity autocorrelations (predictions), a sweep of the obstructed vortex over eleven coherence widths, two observation rules and four relative intensity thresholds (sweep), and repeats on finer grids at the two experimental widths (finer). Fig5_limit.pdf shows the sweep.

## Receiver checks

Use Obstructed_Beam_Damage_v5.ipynb. Sections 6 and 7 run independently of the others.

- interference.json contains 192 field and mask pairs evaluated at two planes. The modal and phase terms sum to sqrt(B) − sqrt(F).
- controls.json reports 5,000 Poisson trials for each of ten settings and a missing-power bound checked on 200 apertures. Independent arms or arbitrary phase masks do not generally measure fidelity.
- robustness.json contains all 512 draws for each setting. The letter-shaped spectrum models Y. Liu et al. (2022), doi 10.1103/PhysRevApplied.17.024043. We chose a bold DejaVu Sans S, a coherence-area convention and the opening orientations.
- vortex.json uses Eq. (3) of X. Liu et al. (2017), doi 10.1063/1.4982786, with two widths, two sectors and three grids. No published images or experimental data are included.
- Fig4_receiver.pdf shows the estimator comparison, gap decomposition and empirical score distributions. Use the default random seeds to reproduce the reference outputs. For headless plotting set MPLBACKEND=Agg.

The visibility inversion V/(2−V) assumes equal arm powers before insertion of a binary mask, complete collection, common unitary propagation and a shared realization. If arm powers are balanced after insertion, use V². These are simulations, not experimental observations.

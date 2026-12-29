# Obstructed beam fidelity

Habib Hamam · v1.0.0 · MIT · [Zenodo](https://doi.org/10.5281/zenodo.25760111)

Replication software for *Where does the damage go? Intensity and coherence in the self-healing of obstructed beams*. All inputs are synthetic. No external data or network access is needed after installation.

## Run

Use Python 3.12 in a fresh environment. Install the numerical dependencies with `python -m pip install -r requirements.txt`. Run `python reproduce.py` from this folder or open the executed notebook in Jupyter and run all cells. Allow several GB of memory for the double-precision mode matrices. Reference PDFs and results.json are supplied at the top level. Regenerated copies go to outputs/ (on Colab, /content/outputs). Run `python validate.py` to check reference data and, if available, regenerated data.

## Reading results.json

- law_coherent and law_gsm give distance scans in Gaussian Rayleigh ranges. Compare the transmitted fraction on each grid with its own intensity floor.
- full_field_fidelity uses a separate 384 by 384 grid. The finite mask edge changes the sampled transmission slightly.
- exchange_table uses mask keys 1 and 1.5 for half and three-quarter blockage. The reference is at the brightest point of the quarter opening. exchange_sweep uses eight weighted reference points per setting. Cmin and Cmax describe variation across those points.
- position uses 0.03 mm as a sensitivity case. width_check contains both peak displacements and the 0.20 mm results at 0, 70 and 200 mm. These simulations do not establish the settings used by another laboratory.
- zeros and phase give radial transmission integrals and a phase-only example.

B is squared intensity affinity. C compares squared coherence moduli over lit points. Neither captures all phase information. Values near unity depend on the chosen measurement. Random sampling uses a fixed seed, but near ties and numerical libraries may change sampled references. The checks use tolerances.

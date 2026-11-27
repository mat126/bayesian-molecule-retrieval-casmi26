# Bayesian Molecule Retrieval from MS/MS Spectra · Enveda CASMI 2026

**Identifying small molecules from tandem mass spectra as a probabilistic retrieval problem.**

Work for the Kaggle competition [Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra), developed as a research project with a public codebase and an accompanying technical report.

> **Status: work in progress.** The repository is being built during the competition (Nov–Dec 2026). Sections marked *planned* describe the intended method and will be updated with results.

---

## Table of contents

- [The problem](#the-problem)
- [Approach](#approach)
- [Validation protocol](#validation-protocol)
- [Repository structure](#repository-structure)
- [Running on Kaggle](#running-on-kaggle)
- [Results](#results)
- [Roadmap](#roadmap)
- [Data and licences](#data-and-licences)
- [Citation](#citation)
- [Author](#author)

---

## The problem

Mass spectrometry detects thousands of small molecules in biological samples, but most of them remain structurally unidentified. Given the LC-MS/MS spectra of an unknown molecule (fragment m/z values and intensities, precursor m/z, adduct, collision energy), the task is to predict its **2D chemical structure**.

| | |
|---|---|
| **Input** | 1–16 MS/MS spectra per molecule (Bruker timsTOF, different collision energies and adducts) |
| **Output** | up to 25 candidate structures (SMILES) per molecule, ranked best first |
| **Metric** | MRR@25 at molecule level; a match is the same InChIKey first block after RDKit tautomer canonicalisation |
| **Training data** | about 2.5M labelled spectra of about 275k structures from 9 libraries, dominated by Enveda-180 (synthetic, drug-like compounds) |
| **Hidden test** | about 400 natural-product-like molecules with unpublished spectra |

The test molecules fall into three **novelty classes** of increasing difficulty:

1. the structure has reference spectra in public libraries;
2. the structure is known (e.g. in PubChem or COCONUT) but has no public spectra;
3. the structure is novel.

Two features make the problem statistically interesting:

- **It is an open-world retrieval problem.** Ranking quality is bounded by whether the correct structure is in the candidate set at all.
- **There is a strong distribution shift.** Training structures are mostly synthetic drug-like compounds, while test structures are natural products. This is primarily a *prior shift* over structures, measured on the same instrument platform.

## Approach

*Planned. Details will be updated as components are implemented and evaluated.*

The identification of a molecule from its spectra $x_{1:k}$ is framed as posterior inference over a candidate set $\mathcal{C}$:

$$
p(s \mid x_{1:k}) \;\propto\; p(x_{1:k} \mid s)\; p(s), \qquad s \in \mathcal{C}
$$

The pipeline has four stages:

1. **Candidate generation.** Neutral mass from precursor m/z and adduct; candidate structures within a ppm window from the training structures and COCONUT. The recall of this stage is measured separately, since it caps the achievable MRR.
2. **Likelihood sources.**
   - *Library matching*: spectral similarity (spectral entropy, modified cosine) to reference spectra of each candidate, when available (class 1).
   - *Fingerprint prediction*: a neural network maps spectra to molecular fingerprint bit probabilities; candidates are scored by the likelihood of their fingerprint (classes 1–2).
3. **Structure prior.** Plausibility of each candidate (natural-product database membership, natural-product-likeness), with an explicit correction for the train/test prior shift:
   $p_{\text{test}}(s \mid x) \propto p_{\text{train}}(s \mid x)\, p_{\text{test}}(s) / p_{\text{train}}(s)$.
4. **Combination by empirical Bayes.** A log-linear posterior with a few hyperparameters (likelihood temperature to account for dependence between spectra of the same molecule, prior strength, source weights), estimated on a validation set that resembles the test distribution, followed by calibration.

The empirical Bayes model is compared with two fusion baselines on the same inputs:

- **Reciprocal Rank Fusion** (unsupervised, rank-based);
- **LambdaMART** (supervised learning-to-rank with out-of-fold features).

The research question is whether a low-dimensional, interpretable probabilistic model can match a flexible ranker under distribution shift, and how each signal contributes across novelty classes.

## Validation protocol

The visible `test.parquet` is a dummy file (all its spectra are also in the training set), so it cannot be used to estimate performance. Validation therefore relies on splits **grouped by structure** that simulate the three novelty classes:

| Simulated class | Construction |
|---|---|
| Class 1 | the structure's spectra from one library are held out; spectra from other libraries stay in the reference set |
| Class 2 | all spectra of the structure are removed from training; the structure stays in the candidate pool |
| Class 3 | as class 2, and structures sharing its Murcko scaffold are removed as well |

Further rules:

- Grouping uses the **same key as the metric** (InChIKey first block recomputed with RDKit after tautomer canonicalisation), not the provided column, to avoid subtle leakage.
- A natural-product subset is used as the main validation set; a final hold-out is kept untouched until the end.
- Results are reported **per novelty class**, with bootstrap confidence intervals over molecules and paired tests between methods.

## Repository structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── configs/                  # YAML configs: mass windows, sample sizes, hyperparameters
├── notebooks/                # Kaggle notebooks, run in order
│   ├── 01_eda.ipynb
│   ├── 02_validation_split.ipynb
│   ├── 03_candidates.ipynb
│   ├── 04_library_matching.ipynb
│   ├── 05_fingerprint_model.ipynb
│   ├── 06_empirical_bayes.ipynb
│   ├── 07_fusion_baselines.ipynb
│   └── 99_submission.ipynb
├── src/casmi26/              # reusable package, imported by the notebooks
│   ├── data.py               # loading and streaming of the Parquet files
│   ├── chem.py               # adducts, masses, metric key
│   ├── metric.py             # MRR@25 (port of the official metric)
│   ├── splits.py             # novelty-class splits
│   ├── candidates.py         # candidate pool and mass window
│   ├── spectra.py            # spectrum cleaning and similarity
│   ├── models/               # fingerprint model
│   ├── scoring/              # empirical Bayes, fusion, learning to rank
│   └── evaluation.py         # bootstrap, per-class metrics
├── tests/                    # unit tests (metric, adduct masses)
├── results/                  # small outputs: metrics, tables, figures
│   └── submissions.csv       # log of Kaggle submissions and scores
├── docs/                     # methodological notes
└── paper/                    # technical report (LaTeX)
```

Not every folder exists yet; the structure is filled in as the project progresses.

## Running on Kaggle

All notebooks are designed to run on Kaggle, where the competition data and GPUs are available.

1. **Competition data.** Add *Enveda CASMI 2026 – Molecule ID From Mass Spectra* as input to the notebook. The data are not redistributed in this repository.
2. **Source code.** The `src/` package is published as a Kaggle Dataset (`casmi26-src`). Add it as input and import it:
   ```python
   import sys
   sys.path.insert(0, "/kaggle/input/casmi26-src")
   import casmi26
   ```
3. **External data.** COCONUT and trained model weights are attached as separate Kaggle Datasets or notebook outputs.
4. **Submission.** `99_submission.ipynb` runs with internet disabled, as required by the competition, and writes `submission.csv`.

The metric requires `rdkit==2026.3.3`; see `requirements.txt`.

## Results

*To be added.* Results will be reported per novelty class on the validation splits, together with public and private leaderboard scores.

| Method | Class 1 | Class 2 | Class 3 | Overall (val) | Public LB | Private LB |
|---|---|---|---|---|---|---|
| Reciprocal Rank Fusion | | | | | | |
| Empirical Bayes | | | | | | |
| LambdaMART | | | | | | |

## Roadmap

- [x] Problem analysis and method design
- [ ] Exploratory data analysis (`01_eda`)
- [ ] Novelty-class validation splits and local metric
- [ ] Candidate generation and recall analysis
- [ ] Library matching baseline
- [ ] Fingerprint prediction model
- [ ] Structure prior and prior-shift correction
- [ ] Empirical Bayes combination and calibration
- [ ] Fusion baselines (RRF, LambdaMART)
- [ ] Offline submission notebook
- [ ] Technical report and Zenodo release

## Data and licences

- Competition data are provided by Enveda through Kaggle and are subject to the competition rules; they are not included in this repository.
- Training spectra combine Enveda-180 and public spectral libraries (e.g. MassBank, MoNA, GNPS, MSnLib, MS-DIAL collections), each under its own licence.
- COCONUT is used as an external candidate database under its own terms.

The code in this repository is released under the MIT licence (see `LICENSE`).

## Citation

A citable release with DOI will be published on Zenodo at the end of the project.

## Author

**Matteo Morella** · MSc in Statistical and Actuarial Sciences
[GitHub](https://github.com/mat126) · [LinkedIn](https://www.linkedin.com/in/matteo-morella) · [ORCID](https://orcid.org/0009-0008-6243-429X)
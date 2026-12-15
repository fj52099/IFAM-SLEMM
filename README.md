# IFAM-SLEMM

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25218945.svg)](https://doi.org/10.5281/zenodo.25218945)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

**Integrating functional annotations and window-based SNP weighting for single-trait and bivariate genomic prediction**

## Overview

IFAM-SLEMM is a genomic prediction framework that integrates window-based SNP weighting in SLEMM with functional annotations and genome-wide association study (GWAS) information using the annotation grouping and variance component estimation strategy of IFAM.

The method retains the genome-wide polygenic background estimated by SLEMM while incorporating additional information from trait-relevant functional annotations and GWAS. Its bivariate extension uses trait-specific SNP weights to jointly predict genetically correlated traits.

This repository provides the core implementation of IFAM-SLEMM, including single-trait and bivariate prediction, SNP weight estimation, cross-validation, and predictive performance evaluation.

## Features

- Window-based SNP weighting using SLEMM
- Integration of functional annotations and training-set GWAS information
- Variance-based grouping of functional annotations
- Single-trait and bivariate genomic prediction
- Trait-specific SNP weighting for bivariate models
- Repeated fivefold cross-validation
- Synthetic example datasets and reference predictions

## Repository structure

| File or directory | Description |
|---|---|
| `src/` | Core Python implementation of IFAM-SLEMM |
| `native/` | Modified SLEMM C++ source code and build script |
| `examples/` | Synthetic datasets, example configuration, and reference outputs |
| `run.py` | Single-trait and bivariate prediction workflow |
| `evaluate.py` | Evaluation of predictive performance |
| `check.py` | Numerical validation of model components |
| `B_line_tissue_configuration.tsv` | Trait-specific tissue configurations for broiler line B |
| `VALIDATION.md` | Numerical and computational validation |
| `requirements.txt` | Python dependencies |
| `CITATION.cff` | Software citation metadata |
| `LICENSE` | GNU General Public License v3.0 |

## Requirements

The complete prediction workflow runs on Linux (x86-64). Python-based numerical validation can also be performed on Windows.

### Python dependencies

The original analyses were performed using the following environment.

| Software | Version |
|---|---|
| Python | 3.9.23 |
| NumPy | 1.26.4 |
| SciPy | 1.13.1 |
| pandas | 2.2.2 |

### External software

| Software | Version | Purpose |
|---|---|---|
| SLEMM | 0.90.1 | Window-based SNP weighting and genomic prediction |
| HIBLUP | 1.7.0 | Multi-kernel variance component estimation |
| GEMMA | 0.98.5 | Genome-wide association analysis |
| PLINK | 1.90b7.2 | Genotype extraction and preparation |

Modified SLEMM source code is included in `native/`. External executables must be obtained separately under their respective licenses.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/fj52099/IFAM-SLEMM.git
cd IFAM-SLEMM
```

### 2. Install Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 3. Perform numerical validation

```bash
python check.py
```

This command checks variance component conversion, SNP weight estimation, annotation grouping, covariance kernel construction, bivariate prediction, and cross-validation metrics.

External executables are not required for this step.

### 4. Compile the modified SLEMM source code

The compilation requires GCC, OpenMP, Eigen, and Intel oneMKL.

Set the following environment variables according to your local installation.

```bash
export EIGEN_INCLUDE=/path/to/eigen3
export MKL_INCLUDE=/path/to/mkl/include
export MKL_LIB=/path/to/mkl/lib

bash native/build.sh
```

The build script generates two executables.

- `native/bin/slemm_window` — window-based SNP weighting and weight export
- `native/bin/slemm_fixed` — genomic prediction using fixed SNP weights

The build requires `libmkl_rt.so.2`. The `IFAM_FIRSTFIT` macro should remain undefined to preserve the post-window integration strategy.

## Input data

| Input | Format | Description |
|---|---|---|
| Genotypes | BED/BIM/FAM | Quality-controlled PLINK binary files |
| Phenotypes | TSV | Individual IDs and adjusted phenotypic values |
| Cross-validation assignments | TSV | Trait, repeat, fold, and individual ID |
| Functional annotations | NPZ | SNP identifiers, annotation names, and binary annotation matrix |
| Configuration | JSON | Input paths, software paths, and model parameters |

SNP identifiers and their order must be consistent between genotype and annotation files. Individual identifiers must be unique.

Missing genotypes are imputed using the genotype mode estimated from the corresponding training set.

### Functional annotations

The implementation supports overlapping binary annotation categories. Seven functional annotation categories were used in the associated study.

| Annotation | Description |
|---|---|
| `FAANG_PROMOTER` | Promoters |
| `FAANG_TSS_PROXIMAL` | Regions proximal to transcription start sites |
| `FAANG_ENHANCER` | Enhancers |
| `FAANG_ACCESSIBLE` | Open chromatin regions |
| `SIGCIS_UNION` | Significant cis-molecular QTL |
| `VEP_FUNCTIONAL_UNION` | Functional variants identified by Ensembl VEP |
| `CONSERVED_ELEMENTS` | Evolutionarily conserved elements |

Trait-specific tissue selection for the 17 economic traits in broiler line B is provided in [B_line_tissue_configuration.tsv](B_line_tissue_configuration.tsv).

## Example analysis

The repository includes a synthetic dataset containing:

- 400 individuals
- 1,600 SNPs
- Seven functional annotation categories
- 360 target-trait phenotypes
- 380 auxiliary-trait phenotypes
- Five repeats of fivefold cross-validation

### Generate synthetic data

```bash
python examples/make_example.py
```

Pre-generated synthetic data are also available in `examples/data/`.

### Configure executable paths

Edit the `software` section of `examples/data/config.json` to specify the executable paths.

```json
"software": {
    "slemm_window": "../../native/bin/slemm_window",
    "slemm_fixed": "../../native/bin/slemm_fixed",
    "slemm_predict": "/path/to/original/slemm",
    "hiblup": "/path/to/hiblup",
    "gemma": "/path/to/gemma",
    "plink": "/path/to/plink"
}
```

Relative paths are resolved from the directory containing the configuration file. Replace the example absolute paths with the actual executable locations.

### Run a single validation fold

```bash
python run.py examples/data/config.json --rep 1 --fold 1
```

The default configuration performs single-trait and bivariate prediction using SLEMM and IFAM-SLEMM at window sizes of 500 and 1,000 SNPs.

For single-trait prediction only, remove the `auxiliary` entry from the configuration file.

### Run repeated fivefold cross-validation

```bash
python run.py examples/data/config.json --all
```

The workflow supports resuming completed stages when the input data and configuration remain unchanged.

### Evaluate predictive performance

After all 25 validation folds have been completed, run:

```bash
python evaluate.py \
  --root examples/data/results/TARGET__AUXILIARY \
  --phenotypes examples/data/phenotypes.tsv \
  --folds examples/data/folds.tsv \
  --out examples/data/summary
```

Predictive performance is evaluated using:

- Pearson correlation coefficient (PCC)
- Root mean squared error (RMSE)
- Mean absolute error (MAE)

Within each repeat, out-of-fold predictions from all five folds are pooled before calculating the evaluation metrics. Means and sample standard deviations are subsequently calculated across the five repeats.

## Model implementation

### Window-based SNP weighting

SLEMM estimates local SNP weights using information from neighboring markers. The resulting second-fit SNP weights are retained to construct the genome-wide background kernel.

### Functional annotation integration

Functional annotation and GWAS kernels are fitted jointly with the weighted background kernel using average information restricted maximum likelihood (AI-REML).

GWAS is performed exclusively within the corresponding training set. SNPs with a Wald test P-value below 0.001 are included in the GWAS kernel.

Annotation categories are grouped according to their estimated variance components using the original tenfold grouping strategy. The grouped kernels and background kernel are subsequently refitted to derive the final SNP weights.

The final SNP weights retain contributions from overlapping annotation groups and are normalized to a mean of one.

### Bivariate genomic prediction

The target and auxiliary traits are assigned separately estimated SNP weights. The cross-trait genomic covariance kernel is constructed using the geometric mean of the corresponding SNP variance coefficients.

Individuals in the target validation set are excluded from both training sets. Eligible individuals with auxiliary-trait phenotypes alone can contribute to model fitting.

Genetic and residual covariance parameters are estimated using exact REML with the L-BFGS-B optimizer.

## Validation

The implementation has undergone numerical validation, native Linux workflow testing, and restart testing using synthetic data.

Reference predictions and model diagnostics are available in [examples/expected](examples/expected/).

Detailed validation procedures and results are provided in [VALIDATION.md](VALIDATION.md).

## Data availability

All individual-level genotype and phenotype data distributed with this repository are synthetic.

The original individual-level genotypes and phenotypes of broiler lines B, M, and K are not included because permission for public distribution has not yet been confirmed.

This repository provides the core IFAM-SLEMM implementation and its bivariate extension. It does not include the complete training pipelines for all baseline models evaluated in the associated study.

## Citation

If you use IFAM-SLEMM in your research, please cite the corresponding software version.

Citation metadata are available in [CITATION.cff](CITATION.cff).

The underlying methods are described in the following publications.

- Cheng et al. (2023). SLEMM: million-scale genomic predictions with window-based SNP weighting. *Bioinformatics*, 39, btad127. https://doi.org/10.1093/bioinformatics/btad127

- Tang et al. (2026). Improving genomic prediction accuracy of complex traits by integrating massive types of functional annotation information. *Nature Communications*. https://doi.org/10.1038/s41467-026-72470-0

## License

IFAM-SLEMM is distributed under the GNU General Public License, version 3.0 only (GPL-3.0-only).

The modified SLEMM source code retains its original copyright and license notices. The upstream license is available in [native/LICENSE-SLEMM](native/LICENSE-SLEMM).

External software dependencies remain subject to their respective licenses.

## Acknowledgments

We acknowledge the developers of SLEMM, IFAM, HIBLUP, GEMMA, and PLINK for their contributions to genomic prediction and quantitative genetics.

## Contact

For questions, bug reports, or suggestions, please open an [issue](https://github.com/fj52099/IFAM-SLEMM/issues).

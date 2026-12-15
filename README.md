# IFAM–SLEMM

Runnable code for post-window IFAM–SLEMM and its bivariate extension. The numerical functions are taken from the completed chicken analyses. File handling and configuration have been made portable. This repository contains synthetic example data only.

## Environment

The native workflow runs on Linux x86-64. The Python-only numerical check also runs on Windows.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check.py
```

The formal analysis environment was Python 3.9.23, NumPy 1.26.4, SciPy 1.13.1 and pandas 2.2.2. `requirements.txt` pins these numerical libraries. Python 3.9–3.12 is supported by the supplied code; the numerical check was additionally run on Python 3.12.

Required external executables:

| Configuration key | Program | Purpose |
|---|---|---|
| `slemm_window` | SLEMM 0.90.1, study export build | Native window weighting and actual second-fit SNP weights |
| `slemm_fixed` | SLEMM 0.90.1, study fixed-weight build | Single-trait prediction with IFAM weights |
| `slemm_predict` | SLEMM 0.90.1 | Prediction from saved SNP effects |
| `hiblup` | HIBLUP 1.7.0 | Initial and grouped multi-kernel AI-REML |
| `gemma` | GEMMA 0.98.5 | Training-set GWAS |
| `plink` | PLINK 1.90b7.2 | Extract raw TRAIN genotypes for GEMMA |

The two study SLEMM source trees and their upstream GPL-3.0 license are in `native/`. They include the historical score-equation safeguard used in the analyses. `native/build.sh` builds them using GCC, OpenMP, Eigen and MKL. Set `EIGEN_INCLUDE`, `MKL_INCLUDE`, and `MKL_LIB` before running the build. Do not define `IFAM_FIRSTFIT`: this is the post-window model. Set `slemm_predict` to the original SLEMM executable used for prediction. Obtain HIBLUP, GEMMA and PLINK separately under their respective licenses. The accompanying **local** runtime folder, if supplied, is separate from the source archive.

## Inputs

All paths in a JSON configuration are relative to that configuration file, or absolute. Inputs are:

* `bfile`: a quality-controlled PLINK BED/BIM/FAM prefix, with the same SNP order for both traits. Individual IID and SNP ID must be unique. Allele order is retained. Missing genotypes are mode-imputed from the corresponding TRAIN set; that mode also imputes validation genotypes. A TRAIN-monomorphic marker is reported instead of silently removing it.
* `phenotypes`: tab-separated `IID` and trait columns, already adjusted according to the study's chosen phenotype convention. Missing trait records are empty or `NA`. This program does not refit environmental correction.
* `folds`: tab-separated `Trait`, `Rep`, `Fold`, `IID`. Each row assigns one individual to its validation fold. Each target individual occurs once per repeat, with repeats and folds numbered 1–5. Supply the original frozen splits for study reproduction; the example generator makes simulated splits only.
* `annotations`: a mapping from trait name to an NPZ file containing `SNP` (strings, length m), `FEATURES` (unique annotation names) and `M` (m × k, binary 0/1). The SNP IDs/order must exactly match BIM. Overlap is allowed. Use the annotation matrix appropriate to the target or auxiliary trait.
* `software`: paths to the six executables above.
* `target`; optional `auxiliary`; `windows` (normally `[500,1000]`); `threads`; `output`; `include_gwas`.

The original seven annotation columns are `FAANG_PROMOTER`, `FAANG_TSS_PROXIMAL`, `FAANG_ENHANCER`, `FAANG_ACCESSIBLE`, `SIGCIS_UNION`, `VEP_FUNCTIONAL_UNION`, and `CONSERVED_ELEMENTS`. Original FAANG state groups are E1/E2/E12, E3–E5, E6–E10, and E11, respectively. VEP combines missense, splice and UTR annotations; SIGCIS combines the five significant cis-molQTL collections; conserved elements use phastConsElements77way. Tissue choice is expressed by the supplied matrix, not inferred from a trait label.

`B_line_tissue_configuration.tsv` records the 17 selected B-line tissue combinations and maps the original trait codes to manuscript abbreviations. Resource-specific tissue availability remains encoded in the actual input matrices.

By default, GEMMA runs on the current TRAIN set (`-gk 1`, `-lmm 1`, `-miss 1 -maf 0 -hwe 0 -r2 1`). The GWAS kernel uses `p_wald < 0.001`, with no flanking expansion. An optional `gwas_results` mapping can instead supply existing GEMMA association files (`rs`, `p_wald`). Paths may contain `{target}`, `{auxiliary}`, `{rep}`, `{fold}`. Those files must be from exactly the current training individuals and phenotype convention. In particular, an auxiliary trait's ordinary CV GWAS is not interchangeable with GWAS on the auxiliary training set formed for a different target.

## Run

Generate the small synthetic input set:

```bash
python examples/make_example.py
```

Edit the six executable paths in `examples/data/config.json`. The generated default paths point to a sibling `runtime_linux` directory supplied with the local handoff. Submit the native run to a compute node when using a cluster:

```bash
python run.py examples/data/config.json --rep 1 --fold 1
```

This fits TARGET and AUXILIARY window weights, their IFAM weights, and bivariate SLEMM and IFAM–SLEMM at W500 and W1000. Remove `auxiliary` from the configuration for single-trait analysis only. Set `include_gwas` to `false` for annotation-only integration.

For a full configured 5 × 5 evaluation:

```bash
python run.py your_config.json --all
python evaluate.py --root results/TARGET__AUXILIARY \
  --phenotypes phenotypes.tsv --folds folds.tsv --out summary
```

Alternatively, submit one `--rep R --fold F` command per scheduler task. Never run the same output fold concurrently. The program resumes completed stages if the input/configuration signature matches. Changed inputs require a new output directory. An interrupted stage can be retried by the same command; historical study outputs are not required or modified.

`evaluate.py` also accepts `--manifest` for existing predictions. Its TSV columns are `Trait`, `Auxiliary`, `Model`, `Window`, `Rep`, `Fold`, `File`, `SHA256`; prediction files contain `IID` and `prediction`. Relative prediction paths are resolved against the manifest. This enables evaluation of existing GBLUP or other baselines without refitting them.

## Preserved statistical implementation

1. Native SLEMM starts with equal SNP weights and applies its original window operation. Use the actual `Q_SECONDFIT.SOLVER_Q.f32` vector, not a column of ones from the effect table. The SLEMM random seed is **20261008**; **20261016** is the study CV seed. They serve different purposes.
2. For centered dosage matrix D, h = 2p(1−p) from TRAIN and m markers, the background is `D diag(s/(m*h)) D'`. Each annotation/GWAS kernel is `D_A D_A' / sum(h_A)`.
3. HIBLUP fits background plus candidates with AI-REML and maximum 100 iterations. Its native convergence flag is retained. The background is excluded from grouping. For largest positive candidate variance vmax, group k is `(vmax/10^k, vmax/10^(k−1)]`, k = 1,…,5. The original implementation omits components at or below `vmax/10^5`, including zero estimates.
4. Each group takes a deduplicated union of its SNP members. Group kernels plus background are jointly refitted. An SNP in multiple final groups receives all of those contributions. The formal auxiliary-weight implementation also aliases identical candidate SNP sets; this behavior is preserved.
5. The final weights are `t = b*s/m + sum_g(v_g*a_g*h/sum(h_g))`, then `q = t/mean(t)`. The combined covariance equals `sum(t) * D diag(q/(m*h)) D'`. Final relative weights retain overlapping contributions; the background is included once. A fixed-weight SLEMM fit estimates the overall genetic and residual variance, without another window smoothing step.
6. The bivariate model keeps every eligible target individual. Auxiliary TRAIN includes eligible auxiliary-only individuals, excludes all target validation individuals, and may partly overlap target TRAIN. Each trait uses its own frequencies, centering and weights. The cross-kernel uses the geometric mean of the two per-marker variance coefficients. Shared-individual residual covariance is represented separately.
7. Bivariate exact REML uses the original SciPy L-BFGS-B implementation: 100 maximum iterations, 150 evaluations, `gtol=1e-5`, `ftol=1e-10`, one start (four standardized variances 0.5, both correlations 0). Optimizer status, gradient, objective and covariance estimates are saved. Predictions are restored to target phenotype units.
8. Evaluation pools all five OOF folds within each repeat, computes PCC/RMSE/MAE, then reports mean and sample SD across five repeats. Fold metrics are provided separately and are not averaged for the main summaries.

## Outputs and checks

Each fold contains window weights, initial/final variance components, 10× group membership, final SNP weights, fit status, unlabelled predictions, and a prediction manifest. Bivariate output includes fitted covariance parameters. `check.py` checks the weight-to-kernel identity, overlap handling, group boundaries, bivariate gradients/prediction, PLINK preparation, and pooled-repeat evaluation.

`VALIDATION.md` records the actual tests performed on this packaged code. Synthetic output is an installation example, not a reproduction of the study's prediction accuracy. Reproducing the study estimates requires the study inputs and frozen splits, whose individual-level sharing permission has not yet been confirmed.

No public repository URL or DOI has been assigned. An author-selected license for the project's Python code should be added when public release is approved; the bundled upstream SLEMM source remains under its existing license.

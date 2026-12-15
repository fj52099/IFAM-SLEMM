# Validation of the packaged implementation

Date: December 7, 2026.

## Numerical checks

`python check.py` passed on Linux (Python 3.9.23, NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.2) and Windows (Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1).

- Original 10× interval boundaries and deduplicated overlapping SNP unions passed.
- Relative Frobenius error for the combined covariance versus the converted weighted kernel: **1.7359 × 10⁻¹⁶**.
- Cross-trait kernel agreed with the product of the two weighted feature matrices; the full genetic kernel was positive semidefinite within floating-point precision.
- The largest difference between the analytic REML gradient and centered finite differences was **4.38 × 10⁻¹⁰** on Linux.
- The REML objective agreed with the direct-inverse expression; the prediction equation check passed.
- PLINK SNP/sample order and TRAIN-derived genotype means passed.
- Saved GWAS SNP IDs are Unicode arrays and reload without enabling pickle; the cache round-trip is checked explicitly.
- An unequal-fold-size example reproduced the five pooled-repeat PCC/RMSE/MAE means and sample SD. It does not use a mean of 25 fold metrics.

The original solver reports optimizer success and gradient convergence separately. The small numerical example terminated on the relative-objective criterion; its maximum gradient was about 2.08 × 10⁻⁵, above `gtol=10⁻⁵`. This original stopping behavior was retained.

## Native end-to-end example

The native run used 400 synthetic individuals and 1,600 synthetic SNPs with seven overlapping annotation sets. There were 360 target phenotypes and 380 auxiliary phenotypes. One target fold held out 72 individuals. No study individual data were used.

Both traits completed training-set GEMMA GWAS, SLEMM window fitting at W500 and W1000, and initial/final IFAM AI-REML. Target single-trait fixed-weight SLEMM and the four bivariate model/window combinations completed. All eight AI stages reported convergence, all six relevant SLEMM fits completed without failure warnings, and all four bivariate fits reported optimizer success. Detailed status and gradient values are in `examples/expected/fit_status.json`.

The example produced eight target prediction configurations, each with 72 predictions. Their full-precision predictions and descriptive metrics are in `examples/expected/`. They demonstrate executable behavior, not study-level prediction performance. Native runtime for this synthetic fold was about 24 seconds with two requested CPUs; this is not a runtime estimate for the full chicken dataset.

The final packaged workflow was then run from a fresh output directory and immediately resumed. The resumed run reused completed GWAS, SLEMM, IFAM and bivariate stages; all prediction-file SHA256 values were unchanged. The final run and resume check passed.

## Source identity

`src/bivariate.py` and `src/ifam_math.py` are byte-identical to the archived formal implementation. The grouping, final SNP-weight conversion, annotation kernel, and cross-kernel functions in `src/kernels.py` have identical syntax trees to the original functions. Portable file handling and configuration are in separate modules.

The 18 fixed-weight SLEMM source files were recovered by replaying the saved patches and matched the archived SHA256 values exactly. The window source and original runtime executables were copied from the formal analysis records. The compiler command is provided for rebuilding; binary-for-binary identity across compilers is not assumed.

The original real-data experiments were not rerun. Private source locations and local execution logs are retained outside the code archive.

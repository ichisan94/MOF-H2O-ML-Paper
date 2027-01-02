# Water affinity at 298 K | Review analyses

This supplement to the initial study contains the development-only analysis for 1,726 frameworks. Original test records informed the choice of experiments and are excluded. No model binaries or coordinates are included.

## Matched budgets and Figure 11

Run within_family.py to reproduce Table S101 and its refcode audit. The nonlanthanide budgets count nominations within 1,543 records against 19 leaders from the global reference list. Run coverage_figure.py to regenerate coverage.png from within_family.csv and allocation_curve.csv.

## Reading the results

* `tune` uses 1,164 original source groups. The lowest pooled RMSE among 24 procedures identified Expanded_stack retrospectively. Its R² is an internal estimate.
* `strict` uses 1,129 connected components for all outer and inner splits. This sensitivity analysis repeats all 40 searches with the original study budgets. Both schemes use the same records. Each scheme has one assignment to five folds.
* `partition_comparison.csv` reports fold and pooled accuracy, retrieval and family counts. Local top lists use the ceiling of 5% of each fold and differ from the pooled list of 87. Other_n and Ln_n count the leaders in the corresponding family.
* Each folder contains predictions_tuned.csv, metrics_by_fold.csv, H2O_Tuning_Comparison.csv, group_audit.csv, trials.csv, best_parameters.csv and stack_weights.csv. The reference for delta_R2 is Nested_stack. The intervals resample groups with predictions held fixed. The compressed inner predictions, outer predictions and results directory support reevaluation of weights.
* families.csv, policies.csv and selections.csv in each folder map to Tables S94 and S95. Counts of nominated groups always use original source groups. Balanced scores are percentages. allocation_curve.csv covers all 88 exact quotas for the 87 places. No prospective policy was selected from this curve.
* errors.csv maps to Table S96. The original OMS column defines the site strata. The flag file is joined by refcode and used for reporting only. Reported high-loading values cannot certify converged zero-pressure slopes.
* ablation.csv contains predictions for Table S97. The four-model diagnostic average uses a matched radial basis kernel, different from the main composite-kernel average. Each FP block changes only the kernel. The parsing flag enters all four regressors.
* tune/penalty.csv contains five penalty sensitivities evaluated on identical candidate predictions. No tuning across this grid entered the main ensemble.
* Tables S98 through S100 describe computational work and fold-level variation. No independent dataset or low-pressure calculations are included.

## Reproduction

Use Python 3.12 with the versions listed in tune/requirements.txt. RDKit is only needed to rebuild the included chemistry arrays. The source files data.csv, features.csv and splits.csv and the aligned chem.npy and bits.npy arrays contain development data only. Use separate working copies for fresh runs, keeping the supplied results unchanged.

Run these commands from the 10_Regression directory to reproduce the analyses with the saved predictions. The descriptor control refits some learners. Limit BLAS threading to avoid oversubscription.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python analysis.py
python compare_folds.py
python ablate.py
(cd tune && python sensitivity.py)
python plot_review.py
python parity.py
python companion.py
python within_family.py
python coverage_figure.py
```

For a full refit, work in a fresh directory for each scheme. Copy only the Python scripts, requirements.txt, features.csv, splits.csv, data.csv, bits.npy and chem.npy from that scheme. Do not carry over the fits or results directories because completed jobs are reused. Run the following inside each fresh directory.

```bash
python fit.py
python analyze.py
python specialists.py
python search.py
python evaluate.py
```

To rebuild the component assignment separately, run related.py in tune. The component and strict_fold columns of component_predictions.csv become group and split in strict/splits.csv, with the fold prefix restored. Linkage uses common source groups, known fragment strings, six-character refcode prefixes and identical original descriptor rows. No response enters the component graph. The supplied arrays can be regenerated with chemistry.py inside each scheme. The search uses eight workers, and software or hardware changes may alter floating-point results. Prediction caches are numeric arrays.

## Data sources

[1] Y. G. Chung et al., J. Chem. Eng. Data, vol. 64, pp. 5985–5998, 2019, doi: 10.1021/acs.jced.9b00835.

[2] G. Zhao et al., Matter, vol. 8, Art. no. 102140, 2025, doi: 10.1016/j.matt.2025.102140.

[3] S. Yoon, J. Noh, and Y. G. Chung, “CMoNet,” GitHub. [Online]. Available: https://github.com/Chung-Research-Group/CMoNet

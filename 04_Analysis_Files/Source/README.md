# Improved prediction of water affinity can narrow chemical coverage in metal–organic framework screening

## Reproduction

This archive contains tabular inputs, source code, row-level outputs, summaries and publication figures. No coordinates or trained model weights are distributed. Python 3.12 was used. Create a fresh directory for a rerun. Keep the original numerical files for comparison. Install the packages with python -m pip install -r requirements.txt. Run the following commands from this directory.

    python run.py
    python analyze.py
    python interpret.py
    python audit.py
    python depth.py
    python uncertainty.py
    python alternatives.py
    python synthesis.py
    python summarize.py
    python matched.py
    python within.py
    python family.py
    python audit_final.py

Before running depth.py for a fresh calculation, move the supplied extra directory to another location. By design that script resumes from existing files and creates a missing output directory. For a fresh run starting with only the input and scripts, uncertainty.py creates stats, matched.py creates matched, and figures.py creates figures. To regenerate the publication figures from the supplied numerical outputs, run figures.py, family.py and diagnostics.py. The first script calls graphical.py for the graphical abstract, family.py produces Figure 2 and diagnostics.py produces Figure 4. Scripts use relative paths. Estimator settings, seeds and installed versions control reproducibility. Training uses up to four parallel workers. Machine-dependent floating-point differences can change near-tied positions.

## Data lineage

The file data.csv contains the original matched CoRE MOF 2019 and CMoNet dataset used in this study, before response eligibility filtering. It combines CoRE MOF 2019 geometry with CoRE MOF 2024 and CMoNet records. Original sources and conditions are documented in the manuscript. Consult the parent data providers for terms before public redistribution. The table alone cannot verify complete structural identity or per-record simulation methodology. All predictions refer to simulations at the source temperature of 298 K. No laboratory or new molecular simulation data were added.

The three records without numerical coefficients are FEQSIF, GITPIK and IQOJEF. After excluding them, row numbers start at zero in source order. Predictions and features use that order. The first 11 features are the original geometry fields. The field ending in cm3_g acts numerically as a density. OMS is the CMoNet open-metal-site flag. A fixed vocabulary gives 42 metal indicators. Nine approximate fragment fractions and one missingness flag bring the total to 64. The two targets are y, the base-ten logarithm of the water Henry coefficient in mmol g⁻¹ Pa⁻¹, and its binary label at y ≥ −3.

## File map

- benchmark.csv includes apparent fit, withheld fold, pooled out-of-fold (OOF) and held-out test results. C_ marks direct classifiers. Other models supply scores on the log scale. Undefined metrics are blank. Columns hits1, hits5 and hits10 count upper-tail overlap for equally sized lists with sizes rounded up.
- predictions.csv includes one evaluation score per model per eligible record and the shared group assignment. Training rows carry fold predictions. Test rows carry final-fit predictions. The training data contain 1,726 rows and the test set contains 416.
- screening.csv gives the held-out comparison. The first-stage transfer.csv contains the initial five topology tests. Use stats/experiments.csv for the expanded comparisons.
- The two importance files contain permutation means and sample standard deviations. ALL_ denotes a jointly shuffled block. intervals.csv contains 1,000-resample group percentile limits. validation.txt records independent prediction and metric checks.
- extra contains row-level outputs of 107 paired refits. The p field is predicted affinity and q is direct probability. Keys repeat0 to repeat19 refer to seeds 100 through 119. G, O, M and F mark geometry, site status, metal indicators and fragment information. The uniform file repeats GOM without fragments as a consistency check. The unions file records the 1,400 connected group labels. The pooled crossAll and unionAll rows in stats/experiments.csv are summaries of five folds each.
- stats contains sample counts, variables, metal and topology contrasts, local SHAP values, errors, calibrated probabilities, cost curves, interval assessment, resampling, sensitivity trials, learning curves, alternative losses and list recovery. Cases are arranged by partition and then source order. Join using the refcode. The low and high values in budgets.csv denote bootstrap quantiles only for the matching standard equal-budget rows. The probability policy ranks Extra Trees scores.
- stats/alt0.csv through alt4.csv contain held-out training predictions for alternative CatBoost settings. alt5.csv contains test predictions. The taillow score estimates membership in the lower tail. Its sign is reversed for common ascending affinity comparisons in the summary.
- matched contains 20 additional group shuffles numbered 0 through 19, the primary split numbered 20, a lanthanide holdout numbered 21 and the nonlanthanide restriction numbered 22. The lan field denotes any La through Lu indicator. stats/family.csv gives the expected number of hits for random draws matching the observed lanthanide composition. This control was devised after the initial rankings were observed.
- stats/within.csv compares fits restricted to the corresponding site class with pooled training on the same primary test rows.
- figures contains 55 PNG files including the graphical abstract. Tables in the manuscript and supplement are drawn from the supplied CSV outputs. Standalone Word files are distributed separately.

## Interpretation

The binary label is derived from the numerical target. Results across the two endpoints are paired and should not be treated as independent confirmations. Additional splits, conditional checks and changes of objective reuse the same source population. The 20 assignments overlap. Prediction bands and group resampling quantify conditional variability. No result establishes water stability, saturation capacity or process performance.

## Sources

[1] Y. G. Chung et al., J. Chem. Eng. Data, vol. 64, pp. 5985–5998, 2019, doi: 10.1021/acs.jced.9b00835.

[2] G. Zhao et al., Matter, vol. 8, Art. no. 102140, 2025, doi: 10.1016/j.matt.2025.102140.

[3] S. Yoon, J. Noh, and Y. G. Chung, “CMoNet,” GitHub. [Online]. Available: https://github.com/Chung-Research-Group/CMoNet. Accessed Dec. 31, 2026.

## Reproducing the extended analyses

Start with the supplied benchmark files or complete the original run above. Run these scripts from the archive root in order.

    python refits.py
    python elements.py
    python paired.py
    python report.py
    python interaction.py
    python revision_checks.py
    python discovery.py
    python scandium.py
    python figures.py

The new folder holds the added results. Run report.py again to print the primary cross-tabulations, selection criteria, conditional coverage, rank spacings and repeated medians. The refits use CatBoost 1.2.10. Atomic properties come from ase.data (ASE 3.30.0). The property table uses atomic mass in u and covalent radius in Å. The SHAP interaction calculation can take several minutes.

- full0 through full20 contain metal and OMS predictions and lower-tail probabilities. other0 through other20 exclude lanthanides. clean20 excludes high-loading rows.
- repeats.csv contains recall fractions. The s column uses the matched file index and f is the evaluation fraction. Reg, Hyd, Upper and OM denote regression, hydrophilicity, upper-tail classification and metal plus OMS regression. Weak and Lower refer to weak-end ranking by regression and lower-tail probability. NR, NH and NU use the three objectives after lanthanide removal. Ln is expected recall for a lanthanide-first random rule.
- selection.csv reports pooled development criteria. paired.csv contains primary differences. shifts.csv reports medians and percentile ranges. prevalence.csv, elements.csv and interactions.csv describe chemical coverage, holdouts and mean absolute pair contributions.
- The group resampling and perturbation stream starts at seed 130. Run paired.py as a unit to preserve the sequence.
- Main Figures 1 to 8 use flow, family, parity, loading, blocks, budget, top and bands. Supplementary Figures S1 to S15 use loss, null, metal, cost, noise, population, chem, roc, cutoff, ranking, shap, learn, repeat, cal and miss. The graphical abstract is available as figures/abstract.png and figures/abstract.pdf. The allocation diagram compares 87 places under connected-component grouping. The SVG can be rendered by graphical.py with Inkscape. For Figures 1 and 9 to 11 see 10_Regression/README.md.

## Population restriction and tied scores

Run these scripts after refits.py. The outputs for these tests are also included.

    python strata.py
    python shortlists.py
    python ties.py
    python diagnostics.py
    python parity_atlas.py
    python extended_checks.py

The new/strata.csv file compares unrestricted scores with separate within-family rankings, evaluation-only filtering of high-loading rows and full exclusion with refitting. The clean0 to clean20 files contain predictions after training and evaluation exclusions. The primary_ranks.csv file lists source cases and ranks. All ranks use the strong end except weakRank and lowerRank, which start at the weakest end. Run ties.py to generate new/ties.csv for five scores at 1%, 2%, 5% and 10% of each test set. Each row gives source-order hits, feasible hit bounds and expected hits under uniform tie breaking. The reference set is fixed for each fraction and seed. The new/ties_summary.csv file gives median recalls as fractions for seeds 0 through 19, excluding primary seed 20. Multiply by 100 for Table S84. The expected column takes the median after calculating each partition’s expected recall. The affected and largest_change columns count sensitive splits and the largest feasible hit spread. Seeds, counts and unrounded results are retained for Tables S82 to S84. A repeated appearance is counted once per assignment.


## Shortlist checks and simulation provenance

The last two rows of new/paired.csv report the upper-tail classifier minus the matched hydrophilicity classifier and full regression minus metal and OMS regression, respectively. The first 17 rows report full regression minus the named comparator. The paired.py script reads the metal and OMS scores generated by refits.py.

The discovery.py script joins records by the original row index. It reports distinct recovery in new/distinct.csv (Table S85), interval coverage counts in new/shortlist_coverage.csv (Table S74) and paired changes across partitions. The scandium.py script reruns both Sc holdouts and checks them against Table S80. Its predictions are in new/scandium.csv. The figures.py script requires new/repeats.csv from report.py for Figure 6c.

The high-loading label follows Zhao et al., Matter, vol. 8, Art. no. 102140, 2025, doi: 10.1016/j.matt.2025.102140, Fig. 6 and Supplemental Note S7.2, Figs. S69 to S71. The tag and the numerical values originate from related simulation information. This archive preserves the merged source values, with no independent certification of limiting-slope convergence.

H₂O parity atlas (Section S19, Figures S16 to S38)
Run python parity_atlas.py from workspace to regenerate 23 PNG files and a plot-only PDF from predictions.csv. The supplied PDF reproduces the pages of the supplement with the original typeset captions. The script writes a compact caption for each regenerated PDF page. No refitting is required.
Each figure compares pooled out-of-fold validation (1,726 rows) and held-out test predictions (416 rows) for one regressor. Both axes use the base-ten logarithm of the water Henry coefficient expressed in mmol g⁻¹ Pa⁻¹ at 298 K. Dashed lines show equality. Color encodes the count per hexagon on a logarithmic scale.
parity_reference.csv holds the rounded values from Tables S14 and S15. The script checks R², RMSE and MAE to three decimal places and exports the unrounded results to parity_metrics.csv. The six direct classifiers predict class probabilities and are excluded from the regression atlas.

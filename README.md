# Water affinity at 298 K

**Improved prediction of water affinity can narrow chemical coverage in metal–organic framework screening**  
Edgar Clyde R. Lopez

Use [START_HERE.txt](START_HERE.txt) for the short guide and [MANIFEST.xlsx](MANIFEST.xlsx) to locate files by path or publication caption. Extract the entire ZIP before running the scripts.

## Study design

The original benchmark compared 23 regressors and six classifiers on 2,142 eligible frameworks. The original test set contained 416 frameworks. Its results informed later model design. The follow-up analysis compared 24 procedures on the remaining 1,726 records using source groups and connected components. Each scheme used one five-fold assignment. Model selection was retrospective.

| Grouping | Lowest pooled RMSE | R² | RMSE | MAE | Leaders recovered |
|---|---|---:|---:|---:|---:|
| Source groups | Expanded stack | 0.6246 | 1.3485 | 0.9886 | 62/87 |
| Connected components | CatBoost residual correction | 0.6424 | 1.3162 | 0.9587 | 62/87 |

On component folds, reserving 20 expanded-stack nominations for nonlanthanide frameworks raised their recovery from two to five. Both lists recovered 61 leaders. On source folds, total recovery fell from 62 to 61. These comparisons describe simulated reference rankings. Extreme simulated values require independent confirmation.

## Folder guide

| Folder | Files to open first |
|---|---|
| 01_Results | inventory.csv, leaders.csv, Screening_Policies.csv, Shortlist_Exchange.csv and Tables/MS and Tables/SI |
| 02_Figures | MS and SI figure indexes, graphical abstract and SI/H2O_Parity_Atlas.pdf |
| 03_Benchmark | comparison.csv, R2.csv, methods.csv, scores.csv, holdout.csv and Validation/H2O_validation.csv |
| 04_Analysis_Files | Verification scripts, source code, dependencies, workspace mapping and checksums |
| 05_Analysis | Feature importance and regression analyses. Regression/tune uses source groups and Regression/strict uses connected components |
| 06_Data | Data_dictionary.txt, data.csv, IDs_targets_splits.csv and features.csv |
| 07_Sensitivity | Alternative screening rules, ties and sensitivity tests |
| 08_Engineering | Screening budgets and workload estimates |
| 09_Scenarios | Transfer tests and scenario comparisons |

## Data and interpretation

The matched input has 2,145 rows. Three lack H2O_log10_KH. The 2,142 retained rows in IDs_targets_splits.csv follow the order of the 64 descriptors in features.csv. IDs.csv and targets.csv share the zero-based row key. H2O_log10_KH is the base-10 logarithm of the numerical Henry coefficient in mmol g⁻¹ Pa⁻¹ at 298 K. CMoNet_hydrophilic equals one at or above −3 on this scale.

Use CSD_refcode to match predictions across grouping schemes. Fold numbers are specific to each scheme. The top 21 test frameworks and top 87 development frameworks are ranked separately. The 94 values in R2.csv cover two evaluations for 23 original regressors and two groupings for 24 follow-up procedures. Publication tables preserve displayed precision. Use the benchmark CSVs for calculations.

## Verify and reproduce

Run from the extracted folder using Python 3.12. The verification commands use the standard library.

```sh
python 04_Analysis_Files/setup_workspace.py --verify-only
python 04_Analysis_Files/evaluate.py
python 04_Analysis_Files/setup_workspace.py
cd workspace
python check_release.py
```

The setup script creates a working copy with the paths expected by the original analysis scripts. For another run, pass --output followed by a new directory name. Follow workspace/README.md for the original benchmark and workspace/10_Regression/README.md for the follow-up analysis. Run within_family.py and coverage_figure.py from workspace/10_Regression for Table S101 and Figure 11.

For optional reruns, return to the extracted root and run the following commands.

```sh
python -m pip install -r 04_Analysis_Files/requirements.txt
python 04_Analysis_Files/build_atlas.py
```

The rebuilt 27-page atlas is saved as Rebuilt_Parity_Atlas.pdf. The export_library.py script in 04_Analysis_Files regenerates the ID, target, inventory, leader, holdout and fold-level validation files. Use a separate copy for changes to preserve checksum verification.

## Provenance

Table S102 lists historical source archives. The current checksums are in 04_Analysis_Files/SHA256SUMS.txt. The consolidated ZIP includes prediction arrays and code. It excludes trained models and crystal coordinates. See 04_Analysis_Files/source/README.md for original sources and provider terms.

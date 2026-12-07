# Extended heredity

Simulation code and comparative results for *An Information Theory of Extended Heredity* by Nayely Vélez-Cruz and Manfred D. Laubichler.

- `src/` contains the C13 simulator and information estimators, including Gaussian-deficiency PID.
- `comparative/` contains the regression, classification, KWII, and benchmark analyses.
- `results/` contains the saved replicates, parameters, seeds, and summary tables.

## View the results

| Analysis | Output |
| --- | --- |
| Hereditary factor identification | [Classification rates](results/final/classification_performance.csv) |
| Parent–offspring regressions | [Slopes and held-out R²](results/final/quantitative_summary.csv), [incremental R²](results/final/incremental_r2_summary.csv) |
| PID and KWII | [Summary](results/final/pid_kwii_summary.csv), [replicate estimates](results/final/pid_kwii_by_replicate.csv) |
| Information accuracy | [Bias, SD, and RMSE](results/final/information_accuracy.csv), [reference values](results/final/references.csv) |
| Manuscript sample size | [92,000-observation comparisons](results/final/publication_sample_size_summary.csv) |
| Reproducibility | [Seeds](results/final/seeds.csv), [C13 parameters](results/classification_50/settings.csv), [conditioning variables](results/final/conditioning_design.csv) |

The main comparison uses 50 independent replicates of 23,000 observations. Each has 1,000 lineages with source generations 8–30. The numerical references use 32 separate seeds and target the Gaussian projection. The exact conditional mutual information for reverse background dependence is zero. The sample-size check uses five independent datasets, each pooling four seeds. The pilot, additional-parent, and intervention analyses are listed separately.

## Run the code

Use Python 3.11. Run commands from the repository root.

```sh
python -m pip install -r requirements.txt
```

Rebuild the tables from the included replicate files:

```sh
python -m comparative.final_results results/classification_50 results/pilot results/publication_sample_size results/final --no-figures
```

Omit `--no-figures` to render plots. Figure generation uses `latex`, `dvipng`, New TX fonts, `type1cm`, and `cm-super`.

To regenerate the simulations and estimates in a fresh directory:

```sh
python -m comparative.run --output runs/pilot --reference 32 --additional-parent
python -m comparative.robustness runs/pilot
python -m comparative.robustness runs/pilot --phenotype-only
python -m comparative.interventions runs/pilot --contexts-per-generation 5 --training-draws 24 --reference-draws 128
python -m comparative.summarize runs/pilot
python -m comparative.run --output runs/classification_50 --replicates 50 --workers 6 --permutations 99 --bootstrap 0 --classification-only
python -m comparative.summarize runs/classification_50 --classification-only --references runs/pilot
python -m comparative.robustness runs/publication_sample_size --publication-sample-size
python -m comparative.finalize_replicates runs/classification_50 runs/final/pid_replicates --workers 6
python -m comparative.final_results runs/classification_50 runs/pilot runs/publication_sample_size runs/final
```

Regression predictions are evaluated on held-out lineages. Classification compares the original within-generation row permutations with phase-matched whole-lineage permutations. The continuous KWII comparison uses Gaussian log scores. The binary comparison for `(0,0)` uses logistic log scores. The matched Gaussian identity uses the same residuals as the PID.

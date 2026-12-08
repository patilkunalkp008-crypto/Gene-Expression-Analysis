# Gene-Expression-Analysis

Renal cell carcinoma vs normal kidney tissue microarray analysis in Python: exploratory analysis, paired differential expression, and a leakage-free machine learning classifier.

## Dataset

- Source: NCBI GEO, accession *GSE781* (normal and renal cell carcinoma kidney tissue, human)
- Platform: *GPL97* (Affymetrix HG-U133B; GSE781 also has a GPL96 / HG-U133A series matrix, which this analysis does not use)
- 17 samples (8 Normal, 9 Tumor) from 10 patients
- 7 patients have a matched tumor/normal pair (used for the paired test)
- 22,645 probes tested after preprocessing (log2 expression)

Raw data is not stored in this repo. Download it from the GEO accession above.

## Methods

1. *Preprocessing and QC* (inspect_geo.py, preprocess_geo.py, exploratory_analysis.py): sample metadata, log2 expression matrix, sample-level boxplots.
2. *Differential expression* (differential_expression.py): paired t-test on the 7 matched pairs, log2 fold change, Benjamini-Hochberg FDR correction. Significant = FDR < 0.05 and |log2FC| >= 1. Outputs a volcano plot, a top-50 heatmap and boxplots of the top probes.
3. *Classification* (classification.py): logistic regression with standardization and SelectKBest (k = 50) inside a scikit-learn Pipeline, so feature selection is refit in every fold. Validation is *leave-one-patient-out* cross-validation, so both samples from one patient are never split between train and test. Also reports how often each probe is selected across folds.

## Results

- *281 significant probes*: 110 up in tumor, 171 down in tumor.
- Top probes include 231358_at, 227450_at, 228581_at, 231623_at and 233183_at (all down in tumor).
- Classifier (leave-one-patient-out, pooled out-of-fold): accuracy 1.0, ROC AUC 1.0, sensitivity 1.0, specificity 1.0 (8 normal and 9 tumor samples all correct).
- Many probes were selected in all 10 folds (for example 222405_at, 225817_at, 228581_at, 233183_at), so the selected features are stable.

### Figures

| Volcano plot | Heatmap (top 50 probes) |
|---|---|
| ![Volcano plot](results/volcano_plot.png) | ![Heatmap](results/heatmap_top50.png) |

Top probe boxplots: results/top_probes_boxplots.png. Tables: results/differential_expression_results.csv, results/significant_probes.csv, results/classification_predictions.csv, results/gene_selection_frequency.csv.

## Limitations

- Only *7 matched pairs* and 17 samples in total, so statistical power is low and p-values are less stable.
- A perfect score on 17 samples from a single dataset shows the groups are separable in this cohort. It does *not* show the model works on new patients. External validation on an independent GEO dataset is needed.
- Results are at *probe level*. Probe IDs have not yet been mapped to gene symbols.
- Treat these findings as hypothesis-generating, not clinical claims.

## How to run


pip install numpy pandas scipy scikit-learn matplotlib
python src/inspect_geo.py
python src/preprocess_geo.py
python src/exploratory_analysis.py
python src/differential_expression.py
python src/classification.py


Each script has a PROJECT_DIR path near the top. Change it to the location of this folder on your computer before running.

## Next steps

- Map probe IDs to gene symbols using the platform annotation file.
- Run pathway / enrichment analysis on the significant genes.
- Validate the classifier on an independent GEO dataset.

## License

MIT

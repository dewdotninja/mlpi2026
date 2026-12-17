# Merge report: chapter 7 (.md → .ipynb)

`ch07_honest_evaluation_and_tuning.ipynb` is the chapter text of `../ch07_honest_evaluation_and_tuning.md`
merged with the code of its companion notebook, `lectures/lect06/supplement/mlpi26_lect06_nbsup1.ipynb`
(mlpi2026 repo). The same rules as chapters 1–6 (see `../MERGE_REPORT_ch01-06.md`) were applied.
The original `.md` is untouched.

* Cells: 69 (21 code, 48 markdown). All 21 code cells of the companion notebook are kept, in their original order.
* Executed top to bottom in a fresh kernel (Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.10.0, about 15 s on CPU).
  Every printed number and table matches the companion notebook's stored outputs and the numbers in the chapter text.
* Figures are written to `figures/` by a `savefig()` helper added to the Setup cell, as in chapters 1–6.

## Code edits
* Setup cell: `import os`, `os.makedirs("figures")` and the shared `savefig()` helper.
* `savefig("ch07_…")` added before `plt.show()` in the nine figure cells.
* Comments: `§3.2 explains why` → `Section 7.3.2 explains why`; `the test set stays closed until §10` → `until Section 7.8`.

## Figures renumbered
The `.md` captioned four figures; the companion notebook draws nine. All nine are now numbered in order,
and the two in-text references were updated (learning curves "Figure 7.1" → 7.2, grid heat map "Figure 7.3" → 7.4).

| fig | file | origin |
|---|---|---|
| 7.1 | ch07_class_balance.png | notebook only (new caption) |
| 7.2 | ch07_learning_curves.png | .md Figure 7.1 |
| 7.3 | ch07_validation_curves.png | .md Figure 7.2 |
| 7.4 | ch07_grid_heatmap.png | .md Figure 7.3 |
| 7.5 | ch07_grid_vs_random.png | notebook only (new caption) |
| 7.6 | ch07_confusion_cv.png | notebook only (new caption) |
| 7.7 | ch07_pr_threshold.png | .md Figure 7.4 |
| 7.8 | ch07_roc.png | notebook only (new caption) |
| 7.9 | ch07_test_eval.png | notebook only (new caption) |

Captions lost their "Generated in the companion notebook, Section N." tail.

## Dropped from the `.md` (duplicates of code cells or their outputs)
* Code listings: `train_test_split` (7.1.2), `cross_val_score` (7.3.1), `GridSearchCV` (7.6.1), `RandomizedSearchCV` (7.6.2).
* Tables of printed results: 60-split spread (7.2), KFold vs StratifiedKFold fold rates (7.3), `cross_validate` metrics (7.3.1),
  final learning-curve AUCs (7.4), confusion-matrix counts (7.7.1), three-model metrics (7.7.4), CV vs test (7.8).
* Kept: the WRONG/RIGHT leakage listing (illustrative, not a cell), the k-fold and protocol diagrams, all prose, equations, Summary, Exercises (9) and Further reading.

## Wording
* Opening box: the "Companion notebook" and "Built from" lines became the usual note that the code cells produce every number; the Lab line is kept.
* "the notebook runs anywhere" → "the chapter runs anywhere"; "The notebook fits / draws / puts" → "The cell below …"; "The notebook asks" → "The cell above asks".
* Small lead-ins pointing at the cell below (7.1 generator, 7.3 fold table, 7.7.1 confusion matrix).

## Kept from the companion notebook only
* "The rules that make the number trustworthy" list, appended to Section 7.8.1.
* Its other markdown cells (shorter versions of the chapter text, old section numbering), exercises (a subset of the .md's) and references were dropped.

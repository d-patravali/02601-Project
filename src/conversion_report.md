# Notebook-to-Python conversion review

**Scripts 01, 02, 03, and 06 appear runnable from inside `src/` only. Script 05 is blocked from both directories in this checkout.** Moving the three helper modules into `src/` resolved the local import issue. All five scripts still use paths tied to the working directory.

| Script | From the repository root | From inside `src/` | Verdict |
| --- | --- | --- | --- |
| 01 | `python src/01a_preprocessing.py` fails at the FASTA read | `python 01a_preprocessing.py` | Runnable only from `src/` |
| 02 | `python src/02_dataset.py` fails at the first CSV read | `python 02_dataset.py` | Runnable only from `src/` |
| 03 | `python src/03_cnn_bilstm.py` fails at the first CSV read | `python 03_cnn_bilstm.py` | Runnable only from `src/` |
| 05 | `python src/05_model_training.py` fails at the first CSV read | `python 05_model_training.py` stops at the existing curriculum checkpoint if baseline training completes | Blocked |
| 06 | `python src/06_model_evaluation.py` fails at the validation pickle read | `python 06_model_evaluation.py` | Runnable only from `src/` |

These are static verdicts for a fresh Python process with the project dependencies installed. The 01 and 06 commands can overwrite existing outputs.

## Common fix for both launch directories

In each script, derive the repository directory from the script's location. Add the `Path` import where needed and build every repository input and output from this base.

```python
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
```

For example, replace `"../data/clean/deeploc_train.csv"` with `repo_root / "data" / "clean" / "deeploc_train.csv"`. From the repository root, the current `../` paths point one directory above the checkout. From inside `src/`, they point into the checkout.

Direct filename launch makes `src/` available for imports in both cases. I verified that the new helper files define the imported names. The `sys.path.append("../src")` lines in [03](03_cnn_bilstm.py#L9), [05](05_model_training.py#L9), and [06](06_model_evaluation.py#L12) are redundant for these launch commands and can be removed with their unused `sys` imports.

## 01 — Preprocessing

- **Path issue, [lines 12–25](01a_preprocessing.py#L12).** Set `project_root = Path(__file__).resolve().parents[1]`. The existing path definitions will then find `data/raw/deeploc_data.fasta` and target the repository's `configs/` and `data/clean/` directories from either launch directory. All are present.
- **Display change, [line 266](01a_preprocessing.py#L266).** The bare expression for the `Cytoplasm-Nucleus` count evaluates silently in Python. Use `print(...)` if the count should appear in the terminal.
- **Existing side effects, [line 263](01a_preprocessing.py#L263) and [lines 301–310](01a_preprocessing.py#L301).** An interactive plot can pause the script before it overwrites two JSON mappings and three split CSVs. Move `plt.show()` after the writes if you want output files saved before the window opens. For unattended execution, omit the display call.

## 02 — Dataset preparation

- **Path issue, [lines 17–25](02_dataset.py#L17).** Anchor the three split CSV paths and `configs/aa_to_idx.json` to `repo_root`. All four inputs are present. The `OneHotEncoder` import at [line 8](02_dataset.py#L8) now resolves to the sibling helper.
- **Display change, [line 162](02_dataset.py#L162).** Use `print(one_hot_inputs.shape)` if you want the notebook's shape diagnostic in the terminal. The script has no output-file writes.

## 03 — CNN–BiLSTM

- **Path issue, [lines 19–23](03_cnn_bilstm.py#L19).** Anchor the train and validation CSVs and the amino-acid mapping to `repo_root`. All three inputs are present. Both helper imports at [lines 11–12](03_cnn_bilstm.py#L11) now resolve.
- The forward-pass diagnostics and short training demonstration are preserved. This script has no checkpoint writes.

## 05 — Model training

- **Path issue, [lines 38–41](05_model_training.py#L38), [65–69](05_model_training.py#L65), [299](05_model_training.py#L299), [383–384](05_model_training.py#L383), and [588–589](05_model_training.py#L588).** Anchor the train and validation CSVs, amino-acid mapping, and processed-data, checkpoint, and results directories to `repo_root`. The input files and all three local helpers are present.
- **Notebook dependency, [lines 558–577](05_model_training.py#L558).** Both launch directories lack a local `04_training_schema.ipynb`. Open `repo_root / "notebooks" / "04_training_schema.ipynb"`. The saved notebook's cell 14 contains the selected class and the `individual_losses` text checked by the assertion. Script 05 can load that class directly from the saved cell without running notebook 04.
- **Existing checkpoint guards and writes, [lines 69](05_model_training.py#L69), [348–351](05_model_training.py#L348), [389–393](05_model_training.py#L389), and [588–594](05_model_training.py#L588).** Both the curriculum and dynamic checkpoints already exist. From inside `src/`, the curriculum guard stops the script before it reaches the notebook loader. By that point the script has overwritten the validation pickle and can have overwritten the baseline checkpoint. If the curriculum guard is cleared, the dynamic guard can stop the run later. The safest fix is to choose a fresh run directory before training and place the validation pickle, all three checkpoints, and results beneath it. Keep the guards and reuse the same run directory throughout the script. Point 06 to the corresponding pickle and checkpoints when evaluating the new run.

## 06 — Model evaluation

- **Path issue, [line 25](06_model_evaluation.py#L25), [lines 48–59](06_model_evaluation.py#L48), [168](06_model_evaluation.py#L168), [219–221](06_model_evaluation.py#L219), and [370](06_model_evaluation.py#L370).** Anchor the validation pickle, all checkpoint paths, and both results-directory assignments to `repo_root`. The existing pickle and all three checkpoints are present. All local imports at [lines 14–16](06_model_evaluation.py#L14) now resolve.
- **Existing labeling mismatch, [line 48](06_model_evaluation.py#L48), [157](06_model_evaluation.py#L157), and [181–201](06_model_evaluation.py#L181).** The single-model section loads the dynamic checkpoint and saves outputs with baseline labels. If the section is meant to report baseline performance, use `experiment_name = "cnn_bilstm_baseline"`. If it is meant to report dynamic performance, change the title and filenames to match. The comparison section already maps each name to its corresponding checkpoint.
- **Existing plots and writes, [lines 162–201](06_model_evaluation.py#L162) and [373–388](06_model_evaluation.py#L373).** The first interactive plot can pause execution before the CSV and PNG saves. Save the figure and metrics before calling `plt.show()`, or omit the display calls for unattended evaluation. Use a separate results directory to preserve existing CSVs and PNGs.

## What was verified

Each script has the same Python syntax tree as its original notebook's code cells in order. The Markdown headings and notes are comments in the exports. I found no notebook-only syntax or dependence on earlier kernel state. Static inspection verified path destinations, local helper definitions, artifact presence, and checkpoint guard conditions. Notebook 04 was inspected only for the class that script 05 loads.

End-to-end completion, dependency and device compatibility, and successful pickle and checkpoint deserialization still require a runtime test. This review executed no scripts or notebooks and changed only this report.

# Protein Subcellular Localization Prediction

A deep-learning pipeline for predicting the subcellular location of a eukaryotic protein from its amino acid sequence.

This project was developed by Josh Chen and Dhruv Patravali for **02-601: Programming for Scientists** at Carnegie Mellon University.

## Overview

Proteins must reach the correct cellular compartment to perform their biological functions. Experimental localization can be time-consuming, so computational methods can help predict localization directly from amino acid sequences.

Our project investigates the following question:

> How effectively can local and long-distance amino acid sequence patterns be used to predict protein subcellular localization?

We implement a simplified convolutional neural network and bidirectional long short-term memory model inspired by DeepLoc. The CNN identifies short sequence motifs, while the BiLSTM models relationships across longer sections of the protein sequence.

## Features

The codebase includes:

- Parsing of labeled protein sequences from FASTA files
- Removal of sequences containing unsupported amino acid codes
- One-hot encoding of the 20 standard amino acids
- Length-based sorting and batching
- Within-batch sequence padding
- A combined CNN-BiLSTM classification model
- Alternative CNN-only and BiLSTM-only models for ablation experiments
- Training and validation utilities
- Class-imbalance handling
- Per-class and overall performance evaluation
- Generation of plots and summary metrics

## Dataset

We use the dataset released with the original DeepLoc study. Each FASTA record contains:

- A protein identifier
- An amino acid sequence
- A subcellular-location label
- A membrane or soluble label
- The original DeepLoc train/test designation

This project predicts only the subcellular-location label.

The original DeepLoc train/test split is retained to support comparison with published results. A portion of the training set is reserved for validation.

### Obtaining the data

1. Download the DeepLoc dataset from `<DATASET URL>`.
2. Place the FASTA file in the following directory:

```text
data/raw/deeploc_data.fasta
```

The dataset is not stored directly in this repository because `<state the reason, if applicable>`.

## Repository Structure

```text
02601-Project/
├── data/
│   ├── raw/                  # Original FASTA data
│   └── processed/            # Cleaned and encoded data
├── docs/                     # Project documentation
├── figures/                  # Generated plots and figures
├── models/                   # Saved model checkpoints
├── notebooks/                # Exploratory analysis
├── src/
│   ├── preprocessing.py      # FASTA parsing and data cleaning
│   ├── encoding.py           # Amino-acid encoding
│   ├── batching.py           # Length sorting, batching, and padding
│   ├── dataset.py            # PyTorch dataset and data loaders
│   ├── models.py             # CNN, BiLSTM, and combined models
│   ├── train.py              # Training and validation loops
│   ├── evaluate.py           # Metrics and test-set evaluation
│   └── visualization.py      # Performance plots
├── tests/                    # Automated tests
├── requirements.txt          # Python dependencies
└── README.md
```

Update this tree so it matches the actual repository.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/d-patravali/02601-Project.git
cd 02601-Project
```

### 2. Create a virtual environment

Using Conda:

```bash
conda create --name protein-localization python=3.11
conda activate protein-localization
```

Alternatively, using `venv`:

```bash
python -m venv .venv
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Important dependencies include:

- PyTorch
- Biopython
- pandas
- NumPy
- scikit-learn
- Matplotlib
- seaborn

## Quick Start

The following example runs the complete pipeline.

### 1. Preprocess the data

```bash
python -m src.preprocessing \
    --input data/raw/deeploc_data.fasta \
    --output data/processed/
```

This step:

1. Parses the FASTA headers.
2. extracts the protein sequences and labels.
3. removes unsupported sequences.
4. preserves the original train/test designation.
5. creates the training, validation, and test partitions.

### 2. Train the baseline model

```bash
python -m src.train \
    --config configs/baseline.yaml
```

During training, the program reports the training and validation loss and accuracy for each epoch. The best model checkpoint is saved in `models/`.

### 3. Evaluate the trained model

```bash
python -m src.evaluate \
    --checkpoint models/best_model.pt \
    --data data/processed/test.csv
```

The evaluation script reports:

- Overall accuracy
- Macro-averaged precision, recall, and F1 score
- Per-class precision, recall, and F1 score
- Confusion matrix
- Test loss

### 4. Run a prediction

```bash
python -m src.predict \
    --checkpoint models/best_model.pt \
    --sequence "MALWMRLLPLLALLALWGPGPG..."
```

Example output:

```text
Predicted location: Mitochondrion
Confidence: 0.81
```

Replace these commands with the exact commands supported by the final codebase.

## Data Processing

### One-Hot Encoding

Each of the 20 standard amino acids is represented by a 20-dimensional one-hot vector. A protein of length \(L\) is therefore represented by a matrix with shape:

```text
L × 20
```

### Length-Based Batching

Protein sequences vary substantially in length. Padding every protein to the length of the longest protein would waste memory and computation.

To reduce unnecessary padding, the pipeline:

1. sorts proteins by sequence length;
2. groups similarly sized proteins into batches;
3. pads sequences only to the longest sequence within each batch; and
4. creates a mask so the model can distinguish sequence values from padding.

The default batch size is 32.

## Model Architecture

Our primary model combines a CNN and a BiLSTM.

```text
Protein sequence
      ↓
One-hot encoding
      ↓
Convolutional layers
      ↓
Bidirectional LSTM
      ↓
Classification layer
      ↓
Subcellular-location probabilities
```

### CNN

The CNN learns local patterns such as short amino acid motifs that may be associated with targeting or localization signals.

### BiLSTM

The BiLSTM processes the sequence in both directions and learns relationships between amino acids that are separated by longer distances.

### Output Layer

The final layer produces one score for each possible subcellular location. A softmax operation converts these scores into class probabilities.

## Class Imbalance

The dataset contains an unequal number of proteins from each localization class. For example, nuclear proteins are much more common than proteins assigned to several rare classes.

Because overall accuracy may hide poor minority-class performance, we compare the following approaches:

- Standard training using the observed class distribution
- Class-weighted loss
- `<curriculum learning, dynamic weighting, or hard-example mining if implemented>`

We evaluate these approaches using macro F1 and per-class recall in addition to overall accuracy.

## Experiments

The final experiments compare:

| Experiment | Purpose |
|---|---|
| CNN-BiLSTM baseline | Evaluate the complete architecture |
| CNN only | Measure the contribution of local sequence patterns |
| BiLSTM only | Measure the contribution of long-range dependencies |
| Class-weighted model | Evaluate whether weighting improves rare-class performance |
| `<additional experiment>` | `<purpose>` |

## Results

> Update this section after the final training runs.

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| CNN-BiLSTM baseline | TBD | TBD | TBD |
| CNN only | TBD | TBD | TBD |
| BiLSTM only | TBD | TBD | TBD |
| Best imbalance-aware model | TBD | TBD | TBD |

The final version should include:

- The best validation and test results
- A confusion matrix
- Per-class performance
- A comparison of the model architectures
- A short interpretation of the results

Do not report only the training accuracy. The held-out test set should be evaluated after model development is complete.

## Testing

Run the automated tests with:

```bash
pytest tests/
```

The tests verify:

- Correct FASTA parsing
- Removal of unsupported amino acid codes
- Correct one-hot encoding
- Proper batch construction
- Correct tensor padding and masking
- Expected model-output dimensions
- Successful completion of a small training step

## Reproducibility

To improve reproducibility, the project:

- records package versions in `requirements.txt`;
- uses fixed random seeds where possible;
- preserves the original DeepLoc test partition;
- stores training parameters in configuration files; and
- saves model checkpoints and evaluation summaries.

Deep-learning results may vary slightly across hardware and PyTorch versions because some GPU operations are nondeterministic.

## Limitations

- One-hot encoding does not include biochemical similarities between amino acids.
- The model is simpler than the original DeepLoc architecture.
- Rare localization classes contain relatively few examples.
- Sequence-based prediction cannot capture every biological factor that determines localization.
- The model predicts one localization label per protein and may not adequately represent proteins that function in multiple compartments.

## Authorship and AI Use

Every function includes an author and reviewer designation in accordance with the course policy.

Example:

```python
# Author: Josh Chen
# Reviewer: Dhruv Patravali
```

For AI-assisted code:

```python
# Generated with assistance from <AI tool>
# Human reviewer: Josh Chen
# Description: <how the tool was used and what was verified>
```

AI-assisted code was reviewed, tested, and understood by the project team. A complete summary of AI use is available in `<AI_USE.md or another location>`.

## Contributors

- **Josh Chen** — `<primary contributions>`
- **Dhruv Patravali** — `<primary contributions>`

Both contributors participated in project planning, code review, scientific interpretation, documentation, and presentation preparation.

## References

1. Almagro Armenteros, J. J., Sønderby, C. K., Sønderby, S. K., Nielsen, H., and Winther, O. “DeepLoc: Prediction of Protein Subcellular Localization Using Deep Learning.” *Bioinformatics*, 33(21), 3387–3395, 2017. https://doi.org/10.1093/bioinformatics/btx431

2. DeepLoc dataset and project resources: `<DATASET URL>`

## License

This repository was developed as an academic course project. See `LICENSE` for the permitted uses of the code and documentation.
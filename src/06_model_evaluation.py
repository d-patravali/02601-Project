# %%
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

sys.path.append("src")

from models import CNNBiLSTM
from dataset_utils import encode_split, prepare_batches, make_batch
from onehotencoding import OneHotEncoder
import pickle

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("available device:", device)

# %%
# Author: Dhruv
with open("data/processed/validation_batches.pkl", "rb") as f:
    saved_data = pickle.load(f)

val_batches = saved_data["val_batches"]
aa_to_idx = saved_data["aa_to_idx"]

one_hot_encoder = OneHotEncoder(aa_to_idx)

print("validation batches loaded:", len(val_batches))
print("validation proteins:", sum(len(batch) for batch in val_batches))

# %%
# same architecture as training module
model = CNNBiLSTM(
    num_classes=10,
    cnn_filters=128,
    kernel_sizes=(3, 5, 7),
    lstm_hidden=256,
    lstm_layers=1,
    dropout=0.3
).to(device)

# best saved model
experiment_name = "cnn_bilstm_baseline"
checkpoint_path = Path(
    f"checkpoints/{experiment_name}_best.pt"
)

# trained weights
model.load_state_dict(
    torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )
)

# evaluation mode
model.eval()

# Author: AI
print("Model loaded successfully!")
print("Model device:", next(model.parameters()).device)

# %%
# Author: Dhruv

# ground truth and prediction labels
y_true = []
y_pred = []

# evaluation mode
model.eval()

# evaluate without gradients
with torch.no_grad():

    for batch in val_batches:

        # batch prep
        inputs, targets, mask = make_batch(
            batch, aa_to_idx, one_hot_encoder
        )

        # move to GPU
        inputs = inputs.to(device)
        mask = mask.to(device)

        # predictions
        logits = model(inputs, mask)
        predictions = logits.argmax(dim=1)

        # labels on CPU
        y_true.extend(targets.cpu().tolist())
        y_pred.extend(predictions.cpu().tolist())

# Author: AI
print("Actual labels collected:", len(y_true))
print("Predicted labels collected:", len(y_pred))

# %%
# Author: AI

# Calculate overall performance
accuracy = accuracy_score(y_true, y_pred)

macro_f1 = f1_score(
    y_true, y_pred,
    labels=list(range(10)),
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_true, y_pred,
    labels=list(range(10)),
    average="weighted",
    zero_division=0
)

print(f"Validation Accuracy: {accuracy:.2%}")
print(f"Macro-F1: {macro_f1:.4f}")
print(f"Weighted-F1: {weighted_f1:.4f}")

# Show performance for each localization class
print("\nPer-class performance:")
print(classification_report(
    y_true,
    y_pred,
    labels=list(range(10)),
    zero_division=0
))

# %%
# Author: AI

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Generate normalized confusion matrix
fig, ax = plt.subplots(figsize=(10, 8))

ConfusionMatrixDisplay.from_predictions(
    y_true,
    y_pred,
    labels=list(range(10)),
    normalize="true",
    values_format=".2f",
    cmap="Blues",
    ax=ax
)

ax.set_title("CNN–BiLSTM Baseline Confusion Matrix")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

plt.tight_layout()
plt.show()

# %%
# Author: Dhruv

# save baseline metrics
results_dir = Path("results")
results_dir.mkdir(parents=True, exist_ok=True)

# classification report
report = classification_report(
    y_true,
    y_pred,
    labels=list(range(10)),
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()
report_df.to_csv(results_dir/"cnn_bilstm_baseline_validation.csv")

# confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(10)),
    normalize="true"
)

pd.DataFrame(cm).to_csv(
    results_dir / "cnn_bilstm_baseline_confusion.csv",
    index=False
)

# Author: AI
# Save confusion matrix figure
fig.savefig(
    results_dir / "cnn_bilstm_baseline_confusion.png",
    dpi=300,
    bbox_inches="tight"
)

print("Baseline evaluation results saved!")

# %% [markdown]
# # Model Comparisons

# %%
# Author: AI

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

# All three trained CNN-BiLSTM models
experiments = {
    "Baseline": "checkpoints/cnn_bilstm_baseline_best.pt",
    "Curriculum": "checkpoints/cnn_bilstm_curriculum_best.pt",
    "Dynamic": "checkpoints/cnn_bilstm_dynamic_best.pt"
}

results = []
recall_results = {}

for name, path in experiments.items():

    # Initialize the same architecture for each checkpoint
    eval_model = CNNBiLSTM(
        num_classes=10,
        cnn_filters=128,
        kernel_sizes=(3, 5, 7),
        lstm_hidden=256,
        lstm_layers=1,
        dropout=0.3
    ).to(device)

    eval_model.load_state_dict(
        torch.load(path, map_location=device, weights_only=True)
    )
    eval_model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for batch in val_batches:

            inputs, targets, mask = make_batch(
                batch, aa_to_idx, one_hot_encoder
            )

            logits = eval_model(
                inputs.to(device), mask.to(device)
            )

            y_true.extend(targets.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(
        y_true, y_pred,
        labels=list(range(10)),
        average="macro",
        zero_division=0
    )

    recalls = recall_score(
        y_true, y_pred,
        labels=list(range(10)),
        average=None,
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro-F1": macro_f1
    })

    recall_results[name] = recalls

# -----------------------------------
# Create comparative figure
# -----------------------------------

results_df = pd.DataFrame(results)
recall_df = pd.DataFrame(
    recall_results,
    index=[f"Class {i}" for i in range(10)]
)

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(16, 6),
    gridspec_kw={"width_ratios": [1, 1.2]}
)

# Figure 1: Accuracy and Macro-F1
x = np.arange(len(results_df))
width = 0.35

bars1 = ax1.bar(
    x - width / 2,
    results_df["Accuracy"] * 100,
    width,
    label="Accuracy"
)

bars2 = ax1.bar(
    x + width / 2,
    results_df["Macro-F1"] * 100,
    width,
    label="Macro-F1"
)

ax1.set_xticks(x)
ax1.set_xticklabels(results_df["Model"])
ax1.set_ylabel("Score (%)")
ax1.set_ylim(0, 100)
ax1.set_title("Overall Validation Performance")
ax1.legend()
ax1.grid(axis="y", alpha=0.2)

for bars in [bars1, bars2]:
    ax1.bar_label(bars, fmt="%.1f", padding=3)

# Figure 2: Per-class recall heatmap
heatmap = ax2.imshow(
    recall_df.values * 100,
    aspect="auto",
    vmin=0,
    vmax=100
)

ax2.set_xticks(np.arange(len(recall_df.columns)))
ax2.set_xticklabels(recall_df.columns)

ax2.set_yticks(np.arange(len(recall_df.index)))
ax2.set_yticklabels(recall_df.index)

ax2.set_title("Per-Class Recall by Training Strategy")
ax2.set_xlabel("Training Strategy")

# Add recall percentages inside cells
for i in range(10):
    for j in range(3):
        value = recall_df.iloc[i, j] * 100
        ax2.text(
            j, i, f"{value:.0f}%",
            ha="center", va="center",
            color="white" if value < 35 or value > 75 else "black"
        )

fig.colorbar(
    heatmap, ax=ax2,
    label="Recall (%)",
    fraction=0.046,
    pad=0.04
)

fig.suptitle(
    "CNN–BiLSTM: Training Strategy Comparison",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

# Save figure and numerical results
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

fig.savefig(
    results_dir / "cnn_bilstm_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

results_df.to_csv(
    results_dir / "cnn_bilstm_comparison.csv",
    index=False
)

recall_df.to_csv(
    results_dir / "cnn_bilstm_class_recall.csv"
)

plt.show()

print("\nOverall results:")
print(results_df.to_string(index=False))

print("\nClass recall comparison:")
print(recall_df.round(3))



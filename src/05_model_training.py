# %%
import sys
import json
import random
import pandas as pd
import torch
import torch.nn as nn

sys.path.append("src")

from models import CNNBiLSTM
from dataset_utils import encode_split, prepare_batches, make_batch
from onehotencoding import OneHotEncoder
import pickle
from pathlib import Path


# %% [markdown]
# Ai also used for function docstrings

# %%
# Author: AI

# which training device available
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Imports successful")
print("Training device:", device)

# %%
# Author: Dhruv

# train/val datasets
train_df = pd.read_csv("data/clean/deeploc_train.csv")
val_df = pd.read_csv("data/clean/deeploc_val.csv")
# a.a. mappings
with open("configs/aa_to_idx.json") as f:
    aa_to_idx = json.load(f)

# encode seqs
train_data = encode_split(train_df, aa_to_idx)
val_data = encode_split(val_df, aa_to_idx)

# length-based batches
train_batches = prepare_batches(train_data)
val_batches = prepare_batches(val_data)

one_hot_encoder = OneHotEncoder(aa_to_idx)

# dataset sizes
print("train proteins:", len(train_data))
print("Val proteins:", len(val_data))
print("train batches:", len(train_batches))
print("Val batches:", len(val_batches))


# %%
# Author: AI

# Create directory for processed data
processed_dir = Path("data/processed")
processed_dir.mkdir(parents=True, exist_ok=True)

# Save validation batches and amino acid mappings
with open(processed_dir / "validation_batches.pkl", "wb") as f:
    pickle.dump({
        "val_batches": val_batches,
        "aa_to_idx": aa_to_idx
    }, f)

print("Processed validation data saved successfully!")

# %%
# Author: Dhruv

# create model
model = CNNBiLSTM(
    num_classes=10,
    cnn_filters=128,
    kernel_sizes=(3, 5, 7),
    lstm_hidden=256,
    lstm_layers=1,
    dropout=0.3
).to(device)

# loss fxn
criterion = nn.CrossEntropyLoss()
# optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3
)

# Author: AI
print("model initialized successfully")
print("training device:", device)
print("trainable parameters:", sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
))


# %%
# Author: Dhruv (and a little AI)
def train_one_epoch(
    model,
    train_batches,
    optimizer,
    criterion,
    device,
    aa_to_idx,
    one_hot_encoder,
    shuffle=True
):
    """Train the model for one pass over the supplied batches.

    Args:
        model: Model that accepts batch inputs and a padding mask.
        train_batches: Iterable of batches of encoded sequences and labels.
        optimizer: Optimizer used to update model parameters.
        criterion: Callable that computes loss from logits and targets.
        device: Device to move inputs, targets, and masks to.
        aa_to_idx: Amino acid token mapping used when preparing batches.
        one_hot_encoder: Encoder used to convert token IDs to one-hot inputs.
        shuffle: Whether to shuffle the batch order before training.

    Returns:
        Tuple of mean loss per sample and accuracy as a fraction.
    """
    model.train()

    total_loss = 0
    total_correct = 0
    total_samples = 0

    epoch_batches = list(train_batches)

    if shuffle:
        random.shuffle(epoch_batches)

    for batch in epoch_batches:

        # prepare batch
        inputs, targets, mask = make_batch(batch, aa_to_idx, one_hot_encoder)

        # move tensors to GPU
        inputs = inputs.to(device)
        targets = targets.to(device).long()
        mask = mask.to(device)

        # forwardprop
        optimizer.zero_grad()
        logits = model(inputs, mask)
        loss = criterion(logits, targets)

        # backprop
        loss.backward()
        optimizer.step()

        # loss and accuracy
        batch_size = targets.size(0)
        total_loss += loss.item()*batch_size

        predictions = logits.argmax(dim=1)
        matches = predictions == targets
        num_correct = matches.sum().item()
        total_correct += num_correct
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return avg_loss, accuracy


# %%
# Author: Dhruv

train_loss, train_acc = train_one_epoch(
    model,
    train_batches[:5],
    optimizer,
    criterion,
    device,
    aa_to_idx,
    one_hot_encoder,
    shuffle=False
)

print(f"Training loss: {train_loss:.4f}")
print(f"Training accuracy: {train_acc:.2%}")


# %%
# Author: Dhruv

def validate_one_epoch(
    model,
    val_batches,
    criterion,
    device,
    aa_to_idx,
    one_hot_encoder
):
    # model in eval mode
    """Evaluate the model over the supplied batches without computing gradients.

    Args:
        model: Model that accepts batch inputs and a padding mask.
        val_batches: Iterable of batches of encoded sequences and labels.
        criterion: Callable that computes loss from logits and targets.
        device: Device to move inputs, targets, and masks to.
        aa_to_idx: Amino acid token mapping used when preparing batches.
        one_hot_encoder: Encoder used to convert token IDs to one-hot inputs.

    Returns:
        Tuple of mean loss per sample and accuracy as a fraction.
    """
    model.eval()

    total_loss = 0
    total_correct = 0
    total_samples = 0

    # no gradient calculations for now (just validating)
    with torch.no_grad():

        for batch in val_batches:

            # make batch
            inputs, targets, mask = make_batch(
                batch, aa_to_idx, one_hot_encoder
            )

            # use GPU
            inputs = inputs.to(device)
            targets = targets.to(device).long()
            mask = mask.to(device)

            # forward prop
            logits = model(inputs, mask)
            loss = criterion(logits, targets)

            # loss, accuraacy
            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size

            predictions = logits.argmax(dim=1)
            total_correct += (predictions == targets).sum().item()
            total_samples += batch_size

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return avg_loss, accuracy


# %%
# Author: Dhruv

val_loss, val_acc = validate_one_epoch(
    model,
    val_batches[:5],
    criterion,
    device,
    aa_to_idx,
    one_hot_encoder
)

print(f"Validation loss: {val_loss:.4f}")
print(f"Validation accuracy: {val_acc:.2%}")


# %%
# Author: Dhruv

# train new model from scratch
model = CNNBiLSTM(
    num_classes=10,
    cnn_filters=128,
    kernel_sizes=(3, 5, 7),
    lstm_hidden=256,
    lstm_layers=1,
    dropout=0.3
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# setup training
num_epochs = 15 # started with one to test
best_val_loss = float("inf")
history = []

checkpoint_dir = Path("checkpoints")
checkpoint_dir.mkdir(parents=True, exist_ok=True)

for epoch in range(num_epochs):

    # train on all training batches
    train_loss, train_acc = train_one_epoch(
        model,
        train_batches,
        optimizer,
        criterion,
        device,
        aa_to_idx,
        one_hot_encoder
    )

    # evaluate on all val batches
    val_loss, val_acc = validate_one_epoch(
        model,
        val_batches,
        criterion,
        device,
        aa_to_idx,
        one_hot_encoder
    )

    # record metrics
    history.append({
        "epoch": epoch + 1, # 0 indexed
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc
    })

    # Author: AI
    print(
        f"Epoch {epoch+1}/{num_epochs} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.2%} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.2%}"
    )

    # Author: Dhruv
    # save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            checkpoint_dir / "cnn_bilstm_baseline_best.pt"
        )

        print("best model saved")


# %%
# Author: AI

print("Training batches:", len(train_batches))
print("Training samples:", sum(len(batch) for batch in train_batches))

print("Validation batches:", len(val_batches))
print("Validation samples:", sum(len(batch) for batch in val_batches))

print("Model device:", next(model.parameters()).device)

print("Checkpoint saved:", (
    checkpoint_dir / "cnn_bilstm_baseline_best.pt"
).exists())

# %% [markdown]
# ## Train the curriculum model

# %%
from collections import defaultdict
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, classification_report
import time

# Author: Dhruv
# put the chekpoints and results separate
experiment_name = "cnn_bilstm_curriculum"
checkpoint_dir = Path("checkpoints")
results_dir = Path("results")

checkpoint_dir.mkdir(exist_ok=True)
results_dir.mkdir(exist_ok=True)

checkpoint_path = checkpoint_dir / f"{experiment_name}_best.pt"

# don't overwrite existing checkpoint
if checkpoint_path.exists():
    raise FileExistsError(f"checkpoint alr exists: {checkpoint_path}")

class_indices = defaultdict(list)

for i, (sequence, label) in enumerate(train_data):
    class_indices[int(label)].append(i)

classes = sorted(class_indices)
natural_probs = [len(class_indices[c]) / len(train_data) for c in classes]

# Author: AI
def make_curriculum_batches(epoch, total_epochs=15, batch_size=32):
    """Build length-sorted batches from the training data for one curriculum epoch.

    The balanced and mixed phases sample with replacement. The natural phase
    uses each training example once.

    Args:
        epoch: Zero-based epoch index used to select the curriculum phase.
        total_epochs: Number of epochs used to calculate phase boundaries.
        batch_size: Maximum number of examples per batch.

    Returns:
        Tuple of the batch list and the phase name.
    """
    phase1_end = int(total_epochs * 0.33)
    phase2_end = int(total_epochs * 0.66)

    if epoch < phase1_end:
        # Phase 1: balanced sampling
        probs = [1 / len(classes)] * len(classes)
        phase = "balanced"

    elif epoch < phase2_end:
        # Phase 2: 50% balanced, 50% natural
        probs = [
            0.5 / len(classes) + 0.5 * p
            for p in natural_probs
        ]
        phase = "mixed"

    else:
        # Phase 3: original dataset, no replacement
        sampled_indices = list(range(len(train_data)))
        phase = "natural"

    if phase != "natural":
        sampled_classes = random.choices(
            classes, weights=probs, k=len(train_data)
        )
        sampled_indices = [
            random.choice(class_indices[c])
            for c in sampled_classes
        ]

    # Length-based batching minimizes padding
    sampled_data = [train_data[i] for i in sampled_indices]
    sampled_data.sort(key=lambda item: len(item[0]))

    batches = [
        sampled_data[i:i + batch_size]
        for i in range(0, len(sampled_data), batch_size)
    ]

    return batches, phase

# Author: Dhruv
# Initialize a fresh CNN–BiLSTM
model = CNNBiLSTM(
    num_classes=10,
    cnn_filters=128,
    kernel_sizes=(3, 5, 7),
    lstm_hidden=256,
    lstm_layers=1,
    dropout=0.3
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

best_val_loss = float("inf")
history = []

# Author: AI
# Run all 15 epochs
for epoch in range(15):
    start = time.perf_counter()

    epoch_batches, phase = make_curriculum_batches(epoch)

    train_loss, train_acc = train_one_epoch(
        model, epoch_batches, optimizer, criterion,
        device, aa_to_idx, one_hot_encoder
    )

    val_loss, val_acc = validate_one_epoch(
        model, val_batches, criterion,
        device, aa_to_idx, one_hot_encoder
    )

    history.append({
        "epoch": epoch + 1,
        "phase": phase,
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc
    })

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), checkpoint_path)

    print(
        f"Epoch {epoch+1}/15 [{phase}] | "
        f"Train: {train_acc:.2%} | Val: {val_acc:.2%} | "
        f"Loss: {val_loss:.4f} | "
        f"Time: {time.perf_counter()-start:.1f}s",
        flush=True
    )

# Author: Dhruv
# Save training history
pd.DataFrame(history).to_csv(results_dir / f"{experiment_name}_history.csv", index=False)
# Restore best checkpoint for final validation evaluation
model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
model.eval()

y_true, y_pred = [], []

with torch.no_grad():
    for batch in val_batches:
        inputs, targets, mask = make_batch(
            batch, aa_to_idx, one_hot_encoder
        )

        logits = model(inputs.to(device), mask.to(device))

        y_true.extend(targets.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())

# Author: AI
print("\nCURRICULUM VALIDATION RESULTS")
print("Accuracy:", f"{accuracy_score(y_true, y_pred):.2%}")
print("Macro-F1:", f"{f1_score(y_true, y_pred, labels=list(range(10)), average='macro', zero_division=0):.4f}")
print(classification_report(y_true, y_pred, labels=list(range(10)), zero_division=0))

pd.DataFrame(
    classification_report(
        y_true, y_pred, labels=list(range(10)),
        output_dict=True, zero_division=0
    )
).T.to_csv(results_dir / f"{experiment_name}_validation.csv")

# %% [markdown]
# ## Dynamic training experiment

# %%
# Author: AI

import json
import numpy as np
from pathlib import Path

# Read the existing class definition from Notebook 04
with open("notebooks/04_training_schema.ipynb") as f:
    notebook04 = json.load(f)

class_code = next(
    "".join(cell["source"])
    for cell in notebook04["cells"]
    if cell["cell_type"] == "code"
    and "class DynamicClassReweightingSchema:" in "".join(cell["source"])
)

# Ensure we're loading the corrected version
assert "individual_losses" in class_code, (
    "Save the corrected update_metrics() function in Notebook 04 first."
)

# Execute only the class definition, not the rest of Notebook 04
namespace = {"torch": torch, "nn": nn, "np": np}
exec(class_code, namespace)

DynamicClassReweightingSchema = namespace["DynamicClassReweightingSchema"]

print("DynamicClassReweightingSchema loaded successfully")

# %%
import time

# Author: Dhruv 

experiment_name = "cnn_bilstm_dynamic"

checkpoint_path = Path("checkpoints") / f"{experiment_name}_best.pt"
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

# don't overwrite
if checkpoint_path.exists():
    raise FileExistsError(f"Checkpoint already exists: {checkpoint_path}")

# fresh model
dynamic_model = CNNBiLSTM(
    num_classes=10,
    cnn_filters=128,
    kernel_sizes=(3, 5, 7),
    lstm_hidden=256,
    lstm_layers=1,
    dropout=0.3
).to(device)

dynamic_optimizer = torch.optim.Adam(
    dynamic_model.parameters(), lr=1e-3
)

# classes from 04_
dynamic_schema = DynamicClassReweightingSchema(
    num_classes=10,
    device=device,
    update_every_epochs=1
)

# loss for validation
val_criterion = nn.CrossEntropyLoss()

best_val_loss = float("inf")
dynamic_history = []

# Author: AI and Dhruv
for epoch in range(15):
    start = time.perf_counter()

    current_weights = dynamic_schema.class_weights.cpu().tolist()

    # Existing training function + Notebook 04 loss calculation
    train_loss, train_acc = train_one_epoch(
        dynamic_model,
        train_batches,
        dynamic_optimizer,
        dynamic_schema.compute_loss,
        device,
        aa_to_idx,
        one_hot_encoder
    )

    # Existing validation function
    val_loss, val_acc = validate_one_epoch(
        dynamic_model,
        val_batches,
        val_criterion,
        device,
        aa_to_idx,
        one_hot_encoder
    )

    dynamic_history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc,
        **{f"class_{i}_weight": w
           for i, w in enumerate(current_weights)}
    })

    # Save best checkpoint
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(dynamic_model.state_dict(), checkpoint_path)

    # Update class weights for the next epoch
    dynamic_schema.update_class_weights(epoch)

    print(
        f"Epoch {epoch+1}/15 | "
        f"Train: {train_acc:.2%} | "
        f"Val: {val_acc:.2%} | "
        f"Loss: {val_loss:.4f} | "
        f"Class 5 weight: {current_weights[5]:.3f} | "
        f"Time: {time.perf_counter()-start:.1f}s",
        flush=True
    )

# Save training history
pd.DataFrame(dynamic_history).to_csv(
    results_dir / f"{experiment_name}_history.csv",
    index=False
)

print("\nDynamic training complete.")
print("Checkpoint:", checkpoint_path)



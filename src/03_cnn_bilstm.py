# %%
import torch
import torch.nn as nn
import pandas as pd
import json
import random

import sys
sys.path.append("src")

from dataset_utils import encode_split, prepare_batches, make_batch
from onehotencoding import OneHotEncoder
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# %%
# Author: Dhruv

# Load datasets for training
train_df = pd.read_csv("data/clean/deeploc_train.csv")
val_df = pd.read_csv("data/clean/deeploc_val.csv")

# Load amino acid mapping
with open("configs/aa_to_idx.json") as map_file:
    aa_to_idx = json.load(map_file)

print("train seqs", len(train_df))
print("vals seqs:", len(val_df))
print("a.a. mappings:", len(aa_to_idx))


# %%
# Author: Dhruv

# encode sequences
train_data = encode_split(train_df, aa_to_idx)
val_data = encode_split(val_df, aa_to_idx)

# Create batches for training
train_batches = prepare_batches(train_data)

# one hot encoder
one_hot_encoder = OneHotEncoder(aa_to_idx)

# sample batch
inputs, targets, mask = make_batch(
    train_batches[0],
    aa_to_idx,
    one_hot_encoder
)

print("input shape:", inputs.shape)
print("target shape:", targets.shape)
print("mask shape:", mask.shape)


# %%
# Author: AI (Josh picked the parameters and architecture)

# Define model

class CNNBiLSTM(nn.Module):
    """Classify one-hot protein sequences with convolutions and a BiLSTM.

    Global max pooling summarizes the sequence before classification.
    """
    def __init__(
        self,
        num_classes=10,
        cnn_filters=128,
        kernel_sizes=(3, 5, 7),
        lstm_hidden=256,
        lstm_layers=1,
        dropout=0.3
    ):
        """Initialize the convolutional, recurrent, and classifier layers.

        Args:
            num_classes: Number of output classes.
            cnn_filters: Number of output channels per convolution.
            kernel_sizes: Odd convolution widths that preserve sequence length.
            lstm_hidden: Hidden size per direction in the LSTM.
            lstm_layers: Number of stacked LSTM layers.
            dropout: Dropout probability in the convolutional blocks and classifier.
        """
        super().__init__()

        # CNN
        convs = []
        for k in kernel_sizes:
            convs.append(
                nn.Sequential(
                    nn.Conv1d(
                        in_channels=22,       # one-hot depth
                        out_channels=cnn_filters,
                        kernel_size=k,
                        padding=k // 2        # keep same length
                    ),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                )
            )
        self.convs = nn.ModuleList(convs)

        # Bilstm
        self.bilstm = nn.LSTM(
            input_size=cnn_filters * len(kernel_sizes),
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(2 * lstm_hidden, lstm_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, num_classes)
        )

    def forward(self, x, mask=None):
        """Compute classification logits for a batch of sequences.

        Args:
            x: One-hot input tensor of shape (batch, seq_len, 22).
            mask: Optional tensor of shape (batch, seq_len), with true values
                for valid tokens followed by false values for right padding.
                If omitted, all positions are used.

        Returns:
            Raw class logits of shape (batch, num_classes).
        """

        # CNN expects (batch, channels, seq_len)
        x = x.transpose(1, 2)  # (batch, 22, seq_len)

        # Apply each convolution
        conv_outputs = []
        for conv in self.convs:
            conv_outputs.append(conv(x))  # each: (batch, filters, seq_len)

        # Concatenate along channel dimension
        x = torch.cat(conv_outputs, dim=1)  # (batch, filters*K, seq_len)

        # Back to (batch, seq_len, channels)
        x = x.transpose(1, 2)

        # BiLSTM
        if mask is not None:
            lengths = mask.sum(dim=1).long().cpu()

            packed_x = pack_padded_sequence(
                x,
                lengths,
                batch_first=True,
                enforce_sorted=False
            )

            packed_out, _ = self.bilstm(packed_x)

            lstm_out, _ = pad_packed_sequence(
                packed_out,
                batch_first=True,
                total_length=x.size(1)
            )

            # Exclude padding from max pooling
            lstm_out = lstm_out.masked_fill(
                ~mask.bool().unsqueeze(-1),
                float("-inf")
            )

        else:
            lstm_out, _ = self.bilstm(x)

        # Global max pooling
        pooled, _ = torch.max(lstm_out, dim=1)


        # Classifier
        logits = self.classifier(pooled)
        return logits


# %%
# Author: Dhruv

# test model works on one batch

model = CNNBiLSTM(num_classes=10)
model.eval()

with torch.no_grad():
    logits = model(inputs, mask)

print("input shape:", inputs.shape)
print("target shape:", targets.shape)
print("output shape:", logits.shape)
print("predictions:", logits.argmax(dim=1))
print("finite outputs:", torch.isfinite(logits).all().item())


# %%
# Author: Dhruv

# choose gpu is available, fall back to cpu if not
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

model = CNNBiLSTM(num_classes=10).to(device)

# can experiment with custom loss functions
criterion = nn.CrossEntropyLoss()

# optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3
)

# let us know whether gpu, mps, or cpu was used
print("training device:", device)

# %%
# Author: Dhruv

# Set model to training mode
model.train()

# Move batch to GPU
batch_inputs = inputs.to(device)
batch_targets = targets.to(device).long()
batch_mask = mask.to(device)

# Clear previous gradients
optimizer.zero_grad()

# Forward pass
logits = model(batch_inputs, batch_mask)

# Calculate loss
loss = criterion(logits, batch_targets)

# Backpropagation
loss.backward()

# Update model weights
optimizer.step()

print("Training loss:", loss.item())
print("Gradient norm:", model.classifier[0].weight.grad.norm().item())


# %%
# Train over 5 batches
model.train()

total_loss = 0

for batch_idx, batch in enumerate(train_batches[:5]):

    # Prepare batch
    inputs, targets, mask = make_batch(
        batch, aa_to_idx, one_hot_encoder
    )

    # Move to device
    inputs = inputs.to(device)
    targets = targets.to(device).long()
    mask = mask.to(device)

    # Forward and backward propagation
    optimizer.zero_grad()

    logits = model(inputs, mask)
    loss = criterion(logits, targets)

    loss.backward()
    optimizer.step()

    # Record loss
    total_loss += loss.item()

    print(f"Batch {batch_idx + 1}: Loss = {loss.item():.4f}")

print("Average loss:", total_loss / 5)




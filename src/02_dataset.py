# %% [markdown]
# ## Preparing Dataset for Model Training

# %%
import pandas as pd
import json
import torch
from onehotencoding import OneHotEncoder

# %% [markdown]
# Note: Used AI to add docstrings to all functions.

# %%
# Author: Dhruv

# load datasets
train_data_path = 'data/clean/deeploc_train.csv'
val_data_path = 'data/clean/deeploc_val.csv'
test_data_path = 'data/clean/deeploc_test.csv'
aa_idx_path = 'configs/aa_to_idx.json'

train_df = pd.read_csv(train_data_path)
val_df = pd.read_csv(val_data_path)
test_df = pd.read_csv(test_data_path)
with open(aa_idx_path) as file:
    aa_to_idx = json.load(file)


# %%
# Author: Dhruv

# Sequence to Tensor Encoding
def encode_sequences(seq, aa_to_idx):
    """Encode an amino acid sequence as token IDs.

    Args:
        seq: Amino acid sequence to encode.
        aa_to_idx: Mapping from amino acid symbols to token IDs.

    Returns:
        A torch.long tensor of token IDs in sequence order.
    """
    token_ids = [aa_to_idx[aa] for aa in seq]
    return torch.tensor(token_ids, dtype=torch.long)

# Encode all Sequencecs in a dataframe
def encode_split(df, aa_to_idx):
    """Encode the sequences in a dataset split and keep their labels.

    Args:
        df: DataFrame with sequence and label columns.
        aa_to_idx: Mapping from amino acid symbols to token IDs.

    Returns:
        A list of (token tensor, label) pairs in row order.
    """
    tensors = []
    for seq, label in zip(df['sequence'], df['label']):
        tensor = encode_sequences(seq, aa_to_idx)
        tensors.append((tensor, label))
    return tensors

# Encode our 3 df splits
train_data = encode_split(train_df, aa_to_idx)
val_data = encode_split(val_df, aa_to_idx)
test_data = encode_split(test_df, aa_to_idx)

# %%
# Author: Dhruv

# Workflow: prepare batches by length --> pad batch by padding each tensor

def seq_length(tensor_label_pair):
    """Get the length of the sequence tensor in a labeled pair.

    Args:
        tensor_label_pair: A (sequence tensor, label) pair.

    Returns:
        The number of entries along the tensor's first dimension.
    """
    return len(tensor_label_pair[0])

def prepare_batches(train_data):
    """Sort labeled sequences by length and group them into batches.

    Args:
        train_data: Iterable of (sequence tensor, label) pairs.

    Returns:
        A list of batches with up to 32 pairs each, in ascending length order.
    """
    train_batches = []
    BATCH_SIZE = 32
    sorted_train = sorted(train_data, key=seq_length)
    for i in range(0, len(sorted_train), BATCH_SIZE):
        train_batches.append(sorted_train[i:i+BATCH_SIZE])
    return train_batches

def pad_tensor(tensor, target_length, aa_to_idx):
    """Append padding tokens to reach the target sequence length.

    Args:
        tensor: One-dimensional tensor of sequence token IDs.
        target_length: Desired length of the output tensor.
        aa_to_idx: Token mapping containing the PAD ID.

    Returns:
        A torch.long tensor of the requested length.

    Raises:
        ValueError: If the target length is shorter than the input sequence.
    """
    padded_tensor = tensor.tolist()
    
    if target_length < len(tensor):
        raise ValueError("target length shorter than seq length")
    
    pad_length = target_length - len(tensor)

    for _ in range(pad_length):
        padded_tensor.append(aa_to_idx['PAD'])

    return torch.tensor(padded_tensor, dtype=torch.long)

def pad_batch(train_batch, aa_to_idx):
    """Pad every sequence in a batch to the longest sequence length.

    Args:
        train_batch: Nonempty batch of (sequence tensor, label) pairs.
        aa_to_idx: Token mapping containing the PAD ID.

    Returns:
        A list of (padded sequence tensor, label) pairs in input order.
    """
    padded_batch = []
    # target_length = seq_length(train_batch[-1]) # length of longest tensor
    target_length = max(seq_length(pair) for pair in train_batch) # length of longest tensor
    for tensor, label in train_batch:
        padded_tensor = pad_tensor(tensor, target_length, aa_to_idx)
        padded_batch.append((padded_tensor, label))
    return padded_batch

# %%
# Author: AI (generated test)

train_batches = prepare_batches(train_data)
padded_batch = pad_batch(train_batches[0], aa_to_idx)

sequences, labels = zip(*padded_batch)
inputs = torch.stack(sequences)
targets = torch.tensor(labels, dtype=torch.long)

print(inputs.shape)
print(targets.shape)

# %%
one_hot_encoder = OneHotEncoder(aa_to_idx)
one_hot_inputs = one_hot_encoder.encode_batch(inputs)

# %%
one_hot_inputs.shape

# %%
# Author: Dhruv

def make_batch(batch, aa_to_idx, one_hot_encoder):
    """Pad and one-hot encode a batch, zeroing out padding positions.

    Args:
        batch: Nonempty batch of (sequence tensor, label) pairs.
        aa_to_idx: Token mapping containing the PAD ID.
        one_hot_encoder: Encoder whose encode_batch method accepts token IDs.

    Returns:
        A tuple of float one-hot inputs, torch.long targets, and a boolean
        mask that is true at non-padding positions.
    """
    padded_batch = pad_batch(batch, aa_to_idx)

    sequences = []
    labels = []
    for sequence, label in padded_batch:
        sequences.append(sequence)
        labels.append(label)

    token_ids = torch.stack(sequences)
    targets = torch.tensor(labels, dtype=torch.long)

    # only true for amino acids (not padding)
    mask = (token_ids != aa_to_idx["PAD"])

    inputs = one_hot_encoder.encode_batch(token_ids).float()

    # all mask positions get all zeroes
    inputs[~mask] = 0

    return inputs, targets, mask


# %%
# Author: Ai-made test

inputs, targets, mask = make_batch(
    train_batches[0],
    aa_to_idx,
    one_hot_encoder
)

print(inputs.shape)
print(targets.shape)
print(mask.shape)
print(inputs[~mask].sum())



import torch

# Sequence to Tensor Encoding
def encode_sequences(seq, aa_to_idx):
    token_ids = [aa_to_idx[aa] for aa in seq]
    return torch.tensor(token_ids, dtype=torch.long)

# Encode all Sequencecs in a dataframe
def encode_split(df, aa_to_idx):
    tensors = []
    for seq, label in zip(df['sequence'], df['label']):
        tensor = encode_sequences(seq, aa_to_idx)
        tensors.append((tensor, label))
    return tensors

# Author: Dhruv

# Workflow: prepare batches by length --> pad batch by padding each tensor

def seq_length(tensor_label_pair):
    return len(tensor_label_pair[0])

def prepare_batches(train_data):
    train_batches = []
    BATCH_SIZE = 32
    sorted_train = sorted(train_data, key=seq_length)
    for i in range(0, len(sorted_train), BATCH_SIZE):
        train_batches.append(sorted_train[i:i+BATCH_SIZE])
    return train_batches

def pad_tensor(tensor, target_length, aa_to_idx):
    padded_tensor = tensor.tolist()
    
    if target_length < len(tensor):
        raise ValueError("target length shorter than seq length")
    
    pad_length = target_length - len(tensor)

    for _ in range(pad_length):
        padded_tensor.append(aa_to_idx['PAD'])

    return torch.tensor(padded_tensor, dtype=torch.long)

def pad_batch(train_batch, aa_to_idx):
    padded_batch = []
    target_length = max(seq_length(pair) for pair in train_batch) # length of longest tensor
    for tensor, label in train_batch:
        padded_tensor = pad_tensor(tensor, target_length, aa_to_idx)
        padded_batch.append((padded_tensor, label))
    return padded_batch

def make_batch(batch, aa_to_idx, one_hot_encoder):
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

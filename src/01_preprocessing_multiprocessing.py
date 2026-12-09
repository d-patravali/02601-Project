from Bio import SeqIO
import numpy as np
import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from multiprocessing import Pool


"""
Data preprocessing script for fasta files. 

Author: Josh Chen, Dhruv Patravali, AI
Date: 30 November 2026
"""

# Author: Dhruv
def parse_header(header):
    """
    Extract the subcellular location (output label), membrane_status, and train/test label from the header
    Args:
        header(str): header for row
    Returns:
        Tuple of subcellular loc, membrane status, and train test label
    """
    header_parts = header.split()

    subcellular_location = header_parts[1][:-2]
    membrane_status = header_parts[1][-1]

    if len(header_parts) > 2:
        train_test = header_parts[2]
    else:
        train_test = 'train'

    return (subcellular_location, membrane_status, train_test)


unusual_amino_acids = set("XBZUOJ")



def analyze_sequence(seq):
    """
    Return the total and per-residue counts of unusual amino acids.
    
    Args:
        seq (str): Protein sequence to analyze.
    Returns:
        Tuple of total count and per-residue counts of unusual amino acids.
    """
    counts = Counter()
    for aa in seq:
        if aa in unusual_amino_acids:
            counts[aa] += 1
    return sum(counts.values()), counts


def main():
    # Paths configured by AI
    project_root = Path('..')
    file_path = project_root / 'data' / 'raw' / 'deeploc_data.fasta'
    aa_to_idx_path = project_root / 'configs' / 'aa_to_idx.json'
    label_to_idx_path = project_root / 'configs' / 'label_to_idx.json'
    train_data_path = project_root / 'data' / 'clean' / 'deeploc_train.csv'
    val_data_path = project_root / 'data' / 'clean' / 'deeploc_val.csv'
    test_data_path = project_root / 'data' / 'clean' / 'deeploc_test.csv'


    # Author: Dhruv
    proteins = []
    file_type = 'fasta'
    for protein in SeqIO.parse(file_path, file_type):
        protein_seq = str(protein.seq)

        # header
        header = protein.description

        proteins.append({
            "protein_id": protein.id,
            "sequence": protein_seq,
            "header": header
        })

    df = pd.DataFrame(proteins)
    print(df.head())

    # Author: Dhruv
    new_cols = df['header'].apply(parse_header).apply(pd.Series)
    df[['subcellular_location', 'membrane_status', 'train_test']] = new_cols

    # drop headers column: info has been parsed into new cols
    df.drop(columns=['header'], inplace=True)

    print(df.head())

    df['train_test'].value_counts()

    # check missing values
    print(df.isnull().sum())
    # check duplicates
    print("Duplicate IDs:", df['protein_id'].duplicated().sum())
    print("Duplicate sequences:", df['sequence'].duplicated().sum())

    # Author: Dhruv
    # check unusual amino acids
    usual_amino_acids = set("ACDEFGHIKLMNPQRSTVWY")

    # Author: AI
    with Pool(processes=4) as pool:
        results = pool.map(
            analyze_sequence,
            df['sequence'].tolist(),
            chunksize=100
        )

    df['num_unusual_aa'] = [total for total, residue_counts in results]
    print((df['num_unusual_aa'] > 0).sum())

    
    # Author: Dhruv
    unusual_rows = df[df['num_unusual_aa'] > 0]

    counts = Counter()

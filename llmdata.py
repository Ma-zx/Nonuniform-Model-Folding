"""
Data Loading Utilities for Language Model Evaluation
====================================================

This module provides utilities for loading and processing text datasets
(WikiText-2 and C4) for language model training and evaluation.

Features:
- Supports WikiText-2 and C4 datasets
- Handles tokenization and data preparation
- Generates training samples with specified sequence length
- Provides consistent data loading interface

Original code forked from:
- https://github.com/locuslab/wanda/blob/main/lib/data.py
- https://github.com/IST-DASLab/sparsegpt/blob/master/datautils.py

Author: Dong Wang (dong.wang@tugraz.at)
Date: 2024-01-30
"""

# Code forked from https://github.com/locuslab/wanda/blob/main/lib/data.py
# Code adapted from https://github.com/IST-DASLab/sparsegpt/blob/master/datautils.py

import numpy as np
import random
import torch
import os
from datasets import load_dataset, DatasetDict

text_datasets = ['wikitext2', 'c4']

# Set seed for reproducibility
def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)

# Wrapper for tokenized input IDs
class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids

# Load and process wikitext2 dataset
def get_wikitext2(nsamples, seed, seqlen, tokenizer, cache_dir=None):
    # Load train and test datasets
    traindata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    # Encode datasets
    trainenc = tokenizer(" ".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    # Generate samples from training set
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

# Load and process c4 dataset
def get_c4(nsamples, seed, seqlen, tokenizer, cache_dir=None, data_files_path=None):
    """
    Load and process C4 dataset.
    
    Args:
        nsamples: Number of training samples
        seed: Random seed
        seqlen: Sequence length
        tokenizer: Tokenizer object
        cache_dir: Cache directory for HuggingFace datasets
        data_files_path: Optional path to local C4 dataset directory (e.g., '/path/to/c4')
                        If not provided, will try default local path, then HuggingFace Hub
    """
    # Default local C4 dataset path
    DEFAULT_C4_PATH = '/mnt/cs_dsns_public/share/group_cuiyunhe/LLM_Datasets/Huggingface/c4'
    
    # Load train and validation datasets
    if data_files_path is None:
        # Try default local path first
        if os.path.exists(DEFAULT_C4_PATH):
            print(f"Using default local C4 dataset path: {DEFAULT_C4_PATH}")
            data_files_path = DEFAULT_C4_PATH
    
    if data_files_path:
        # Load from local path
        print(f"Loading C4 dataset from local path: {data_files_path}")
        data_files = {
            'train': os.path.join(data_files_path, 'en', 'c4-train.00000-of-01024.json.gz'),
            'validation': os.path.join(data_files_path, 'en', 'c4-validation.00000-of-00008.json.gz')
        }
        try:
            traindata = load_dataset('allenai/c4', 'en', data_files=data_files, 
                                    cache_dir=cache_dir, verification_mode="no_checks")
            valdata = traindata['validation']
            traindata = traindata['train']
        except Exception as e:
            print(f"Warning: Failed to load C4 from local path: {e}")
            print("Falling back to HuggingFace Hub...")
            # Fallback: try with cached config name
            try:
                traindata = load_dataset('allenai/c4', 'en-a3e66ef7800043cd', split='train', 
                                        cache_dir=cache_dir)
                valdata = load_dataset('allenai/c4', 'en-a3e66ef7800043cd', split='validation', 
                                      cache_dir=cache_dir)
            except Exception as e2:
                print(f"Fallback also failed: {e2}")
                print("Trying with 'en' config and reuse_cache_if_exists...")
                traindata = load_dataset('allenai/c4', 'en', split='train', 
                                        cache_dir=cache_dir, 
                                        download_mode='reuse_cache_if_exists')
                valdata = load_dataset('allenai/c4', 'en', split='validation', 
                                      cache_dir=cache_dir, 
                                      download_mode='reuse_cache_if_exists')
    else:
        # Load from HuggingFace Hub or cache
        try:
            traindata = load_dataset('allenai/c4', 'en', split='train', cache_dir=cache_dir)
            valdata = load_dataset('allenai/c4', 'en', split='validation', cache_dir=cache_dir)
        except ValueError as ve:
            # Handle config name mismatch
            if "Available configs in the cache:" in str(ve):
                import re
                match = re.search(r"\['([^']+)'\]", str(ve))
                if match:
                    cached_config = match.group(1)
                    print(f"Config 'en' not found, using cached config: {cached_config}")
                    traindata = load_dataset('allenai/c4', cached_config, split='train', 
                                            cache_dir=cache_dir)
                    valdata = load_dataset('allenai/c4', cached_config, split='validation', 
                                          cache_dir=cache_dir)
                else:
                    raise ve
            else:
                raise ve
        except Exception as e:
            print(f"Warning: Failed to load C4 dataset: {e}")
            print("Trying to use cached version with download_mode='reuse_cache_if_exists'...")
            traindata = load_dataset('allenai/c4', 'en', split='train', 
                                    cache_dir=cache_dir, 
                                    download_mode='reuse_cache_if_exists')
            valdata = load_dataset('allenai/c4', 'en', split='validation', 
                                  cache_dir=cache_dir, 
                                  download_mode='reuse_cache_if_exists')

    # Generate samples from training set
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt', cache_dir=cache_dir)
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    # Prepare validation dataset
    valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt', cache_dir=cache_dir)
    valenc = valenc.input_ids[:, :(256 * seqlen)]
    valenc = TokenizerWrapper(valenc)
    return trainloader, valenc

def get_c4_dataset(seqlen: int, tokenizer, nsamples=None, seed=42, cache_dir=None, data_files_path=None):
    """
    Returns tokenized train and validation datasets in Trainer format.

    Args:
        seqlen: Length of each input sequence.
        tokenizer: Hugging Face tokenizer.
        nsamples: Optional int, number of samples to subsample from training set.
        seed: Random seed.
        cache_dir: Cache directory for HuggingFace datasets.
        data_files_path: Optional path to local C4 dataset directory.
    """
    # Default local C4 dataset path
    DEFAULT_C4_PATH = '/mnt/cs_dsns_public/share/group_cuiyunhe/LLM_Datasets/Huggingface/c4'
    
    # Load dataset
    if data_files_path is None:
        # Try default local path first
        if os.path.exists(DEFAULT_C4_PATH):
            print(f"Using default local C4 dataset path: {DEFAULT_C4_PATH}")
            data_files_path = DEFAULT_C4_PATH
    
    if data_files_path:
        # Load from local path
        print(f"Loading C4 dataset from local path: {data_files_path}")
        data_files = {
            'train': os.path.join(data_files_path, 'en', 'c4-train.00000-of-01024.json.gz'),
            'validation': os.path.join(data_files_path, 'en', 'c4-validation.00000-of-00008.json.gz')
        }
        try:
            raw_datasets = load_dataset('allenai/c4', 'en', data_files=data_files, 
                                       cache_dir=cache_dir, verification_mode="no_checks")
        except Exception as e:
            print(f"Warning: Failed to load C4 from local path: {e}")
            print("Falling back to HuggingFace Hub...")
            # Fallback: try with cached config name
            try:
                raw_datasets = load_dataset('allenai/c4', 'en-a3e66ef7800043cd', 
                                           cache_dir=cache_dir)
            except Exception as e2:
                print(f"Fallback also failed: {e2}")
                raw_datasets = load_dataset('allenai/c4', 'en', cache_dir=cache_dir,
                                           download_mode='reuse_cache_if_exists')
    else:
        # Load from HuggingFace Hub or cache
        try:
            raw_datasets = load_dataset('allenai/c4', 'en', cache_dir=cache_dir)
        except ValueError as ve:
            # Handle config name mismatch
            if "Available configs in the cache:" in str(ve):
                import re
                match = re.search(r"\['([^']+)'\]", str(ve))
                if match:
                    cached_config = match.group(1)
                    print(f"Config 'en' not found, using cached config: {cached_config}")
                    raw_datasets = load_dataset('allenai/c4', cached_config, cache_dir=cache_dir)
                else:
                    raise ve
            else:
                raise ve
        except Exception as e:
            print(f"Warning: Failed to load C4 dataset: {e}")
            print("Trying to use cached version with download_mode='reuse_cache_if_exists'...")
            raw_datasets = load_dataset('allenai/c4', 'en', cache_dir=cache_dir, 
                                       download_mode='reuse_cache_if_exists')
    train_dataset = raw_datasets["train"]
    val_dataset = raw_datasets["validation"]

    # Optional: subsample the training dataset for quick experiments
    if nsamples:
        train_dataset = train_dataset.shuffle(seed=seed).select(range(nsamples))

    # Concatenate texts and split into fixed-length chunks
    def tokenize_and_chunk(dataset):
        # tokenize all texts and flatten input_ids
        def batch_tokenize(examples):
            return tokenizer(examples["text"], return_attention_mask=False, cache_dir=cache_dir)

        tokenized = dataset.map(batch_tokenize, batched=True, remove_columns=["text"])
        all_ids = sum(tokenized["input_ids"], [])
        
        # truncate to multiple of seqlen
        n = (len(all_ids) // seqlen) * seqlen
        input_ids = [all_ids[i:i+seqlen] for i in range(0, n, seqlen)]

        return {
            "input_ids": input_ids,
            "labels": [ids[:] for ids in input_ids],  # causal LM: labels = input_ids shifted
            "attention_mask": [[1]*seqlen for _ in range(len(input_ids))]
        }

    # Convert dict to Huggingface dataset
    from datasets import Dataset

    train_chunks = tokenize_and_chunk(train_dataset)
    val_chunks = tokenize_and_chunk(val_dataset)

    train_tokenized = Dataset.from_dict(train_chunks)
    val_tokenized = Dataset.from_dict(val_chunks)

    return DatasetDict({
        "train": train_tokenized,
        "validation": val_tokenized
    })

# Function to select the appropriate loader based on dataset name
def get_loaders(name, nsamples=1024, seed=0, seqlen=2048, tokenizer=None, cache_dir=None):
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, tokenizer, cache_dir)
    elif "c4" in name:
        # return get_c4(nsamples, seed, seqlen, tokenizer)
        return get_c4_dataset(seqlen, tokenizer, nsamples, seed, cache_dir)
    else:
        raise ValueError(f"Dataset {name} not supported")
    
if __name__ == "__main__":
    from transformers import AutoTokenizer
    model_name = "huggyllama/llama-7b"
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    dataset = get_loaders("c4", seed=0, nsamples=1024, seqlen=2048, tokenizer=tokenizer, cache_dir="~/data")
    train_dataset = dataset["train"]
    val_dataset = dataset["validation"]
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")
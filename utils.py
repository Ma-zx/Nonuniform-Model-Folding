import torch
import numpy as np
import torch.nn as nn
import os
import copy
from tqdm import tqdm

def print_verbose(verbose, *args, **kwargs):
    if verbose:
        print(*args, **kwargs)
    else:
        pass

def is_consecutive_increasing(arr):
  for i in range(len(arr) - 1):
    if arr[i+1] - arr[i] != 1:
      return False
  return True

def compare_models(model1, model2):
    """ 
    Check if two models are equal or not, including BatchNorm statistics
    """
    model1_sd = model1.state_dict()
    model2_sd = model2.state_dict()

    inconsistent_size_param_names = {}
    inconsistent_value_param_names = []
    inconsistent_bn_stats = {}

    isSameNames = True
    isSameValues = True
    isSameSizes = True
    isSameBNStats = True

    if model1_sd.keys() != model2_sd.keys():
        isSameNames = False

    keys1 = set(model1_sd.keys())
    keys2 = set(model2_sd.keys())
    intersection = keys1 & keys2

    for param_name in intersection:
        if 'num_batches_tracked' in param_name:
            continue
        # Check if parameter is from BatchNorm statistics
        is_bn_stat = 'running_mean' in param_name or 'running_var' in param_name
        
        if model1_sd[param_name].size() != model2_sd[param_name].size():
            inconsistent_size_param_names[param_name] = [model1_sd[param_name].size(), model2_sd[param_name].size()]
            isSameSizes = False
            print(f"find inconsistent size: {param_name} {model1_sd[param_name].size()} {model2_sd[param_name].size()}")

        if not torch.equal(model1_sd[param_name], model2_sd[param_name]):
            if is_bn_stat:
                inconsistent_bn_stats[param_name] = {
                    'model1': model1_sd[param_name],
                    'model2': model2_sd[param_name]
                }
                isSameBNStats = False
                # print(f"find inconsistent BN stat: {param_name}")
            else:
                inconsistent_value_param_names.append(param_name)
                isSameValues = False

    if isSameNames and isSameValues and isSameSizes and isSameBNStats:
        return True, "Equal models"
    else:
        msg = "\n[Log]"
        if not isSameNames:
            msg = msg+f"Different parameter names: {model1_sd.keys()} \n\n {model2_sd.keys()}\n"
        if not isSameSizes:
            msg = msg+f"The following parameters have different size:{inconsistent_size_param_names}\n\n"
        if not isSameValues:
            msg = msg+f"The following parameters have different values: {inconsistent_value_param_names}\n"
        if not isSameBNStats:
            msg = msg+f"The following BatchNorm statistics have different values: {list(inconsistent_bn_stats.keys())}\n"
        return False, msg

def sign_preserving_geometric_mean(w1, w2):
    sign = torch.sign(w1) * torch.sign(w2)
    return sign * torch.sqrt(torch.abs(w1 * w2))

def mix_weights(sd0, sd1, device):
    sd_alpha = {k: sd0[k].to(device) + sd1[k].to(device)
                for k in sd0.keys()}
    return sd_alpha

def mix_weights_lerp(alpha, sd0, sd1, device, method='weighted'):
    if method == 'weighted':
        sd_alpha = {k: (1 - alpha) * sd0[k].to(device) + alpha * sd1[k].to(device)
                for k in sd0.keys()}
    elif method == 'geometric':
        sd_alpha = {
            k: sign_preserving_geometric_mean(sd0[k].to(device), sd1[k].to(device))
                for k in sd0.keys()}
    else:
        # default method: weighted
        sd_alpha = {k: (1 - alpha) * sd0[k].to(device) + alpha * sd1[k].to(device)
                for k in sd0.keys()}
        
    # model.load_state_dict(sd_alpha)
    return sd_alpha

def count_parameters(model, only_trainable=False):
    # redudant definition for compatibility.
    # TODO: remove it

    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:
        return sum(p.numel() for p in model.parameters())

def fold_to_prune_mask(permutation, num_channels):
    """
    Create a mask for channel pruning based on permutation matching.
    
    Args:
        permutation: Tensor containing channel mapping indices
        num_channels: Total number of channels
        
    Returns:
        Tensor: Boolean mask where True indicates channels to keep
    """
    mask = []
    visited = [False] * num_channels
    
    # Handle edge case
    if len(permutation) != num_channels:
        raise ValueError(f"Permutation length ({len(permutation)}) must match num_channels ({num_channels})")
        
    # Find channels to prune
    for i, j in enumerate(permutation):
        if not visited[i] and permutation[i] != i:
            if j >= num_channels:
                raise ValueError(f"Invalid permutation index {j} >= {num_channels}")
            mask.append(i)
            visited[i] = True
            visited[j] = True
            
    # Create the final mask
    pruning_mask = torch.zeros(num_channels, dtype=torch.bool)
    pruning_mask[mask] = True
    return ~pruning_mask  # Return channels to keep

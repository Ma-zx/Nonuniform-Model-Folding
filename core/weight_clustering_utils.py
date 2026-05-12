from torch import nn
import torch
import numpy as np
from tqdm import tqdm
import copy
import json
import scipy
import os
from collections import OrderedDict
import math
import torch.nn.functional as F
import logging
from transformers.models.llama.modeling_llama import LlamaRMSNorm, LlamaRotaryEmbedding, LlamaAttention, LlamaMLP
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, Qwen2MLP, Qwen2RMSNorm, Qwen2RotaryEmbedding

# Unified type aliases so all isinstance checks work for both LLaMA and Qwen2
_AttentionTypes = (LlamaAttention, Qwen2Attention)
_MLPTypes       = (LlamaMLP, Qwen2MLP)
_RMSNormTypes   = (LlamaRMSNorm, Qwen2RMSNorm)
_RotaryTypes    = (LlamaRotaryEmbedding, Qwen2RotaryEmbedding)

from utils import print_verbose
import time
from sklearn.cluster import AgglomerativeClustering, SpectralClustering, BisectingKMeans
from hkmeans import HKMeans
from sklearn import preprocessing
from sklearn.decomposition import PCA
from models.resnet import LayerNorm2d

import math
import torch
import torch.nn as nn

# Reuse the logger created in folding.py (getLogger returns the same instance by name)
_logger = logging.getLogger('model_folding')


class RepairLlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, orig_size: int, eps: float = 1e-6):
        """
        RepairLlamaRMSNorm extends the standard LlamaRMSNorm by applying a scaling factor
        to compensate for changes in the root-mean-square (RMS) statistics when channels
        have been merged or pruned.

        Args:
            hidden_size (int): Number of channels after merging (d_new).
            orig_size (int): Original number of channels before merging (d).
            eps (float): Small constant to stabilize division (default: 1e-6).
        """
        super().__init__()
        # Learnable per-channel scaling parameter (gamma)
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

        # Store original and new channel dimensions
        self.orig_size = orig_size  # d (before merging)
        self.hidden_size = hidden_size  # d_new (after merging)

        # Compute the RMS normalization correction factor:
        # sqrt(orig_size / hidden_size)
        self.scale = math.sqrt(self.orig_size / self.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Apply RMS normalization with a correction factor.

        hidden_states: Tensor of shape [..., hidden_size]
        Returns a tensor of the same shape and dtype.
        """
        input_dtype = hidden_states.dtype
        # Convert to float32 for numerical stability during variance computation
        h = hidden_states.to(torch.float32)

        # Calculate the mean of squares (M2) along the last dimension:
        # M2_new = mean(h^2, dim=-1, keepdim=True)
        variance = h.pow(2).mean(dim=-1, keepdim=True)

        # Normalize by the root of variance plus epsilon
        normed = h * torch.rsqrt(variance + self.variance_epsilon)

        # Apply the learnable weight and correction scale, then restore original dtype
        out = normed * self.weight * self.scale
        return out.to(input_dtype)

    def extra_repr(self) -> str:
        # Provide a readable representation including original and new dimensions
        return (
            f"orig_size={self.orig_size}, hidden_size={self.hidden_size}, "
            f"eps={self.variance_epsilon:.1e}"
        )


class RepairLayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, orig_num_channels: int, eps: float = 1e-5, affine: bool = True):
        """
        RepairLayerNorm2d extends a standard LayerNorm2d by adjusting the computed mean and variance
        to compensate for the change in channel count when channels have been merged or pruned.

        Args:
            num_channels (int): Number of channels after merging (new channel count).
            orig_num_channels (int): Original number of channels before merging.
            eps (float): Small constant to stabilize division (default: 1e-5).
            affine (bool): If True, applies learnable per-channel scale and shift.
        """
        super().__init__()
        self.num_channels = num_channels
        self.orig_num_channels = orig_num_channels
        self.eps = eps
        self.affine = affine

        # Affine parameters: one scale (gamma) and one shift (beta) per channel
        if self.affine:
            self.gamma = nn.Parameter(torch.ones(1, num_channels, 1, 1))
            self.beta = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        else:
            self.register_parameter('gamma', None)
            self.register_parameter('beta', None)

        # Precompute scaling factors for mean and variance:
        # mean_scale = orig_channels / new_channels
        # var_scale  = orig_channels / new_channels
        self.mean_scale = orig_num_channels / num_channels
        self.var_scale = orig_num_channels / num_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: Tensor of shape (N, C, H, W)
        Returns a normalized tensor of the same shape.
        """
        # Compute mean and variance across channel dimension for each spatial location
        mean = x.mean(dim=1, keepdim=True)  # shape: (N, 1, H, W)
        var = x.var(dim=1, keepdim=True, unbiased=False)  # shape: (N, 1, H, W)

        # Adjust mean and variance to approximate original channel statistics
        mean = mean * self.mean_scale
        var = var * self.var_scale

        # Normalize
        x_norm = (x - mean) / torch.sqrt(var + self.eps)

        # Apply affine transformation if enabled
        if self.affine:
            x_norm = x_norm * self.gamma + self.beta
        return x_norm

    def extra_repr(self) -> str:
        return (
            f"num_channels={self.num_channels}, orig_num_channels={self.orig_num_channels}, "
            f"eps={self.eps}, affine={self.affine}"
        )


def _replace_module(model: nn.Module, module_name: str, new_module: nn.Module):
    """
    Safely replaces a module in a model with a new one.

    Args:
        model: The model in which to replace the module.
        module_name: The dot-separated name of the module to replace.
        new_module: The new module to insert.
    """
    # Decompose the module name to find the parent and the child's name.
    # e.g., 'layers.0.self_attn' -> parent_name='layers.0', child_name='self_attn'
    parts = module_name.split('.')
    parent_name = '.'.join(parts[:-1])
    child_name = parts[-1]

    try:
        # Get the parent module.
        parent_module = model.get_submodule(parent_name)
    except AttributeError as e:
        raise AttributeError(f"Could not find parent module {parent_name} for {module_name}") from e

    # Set the new module on the parent.
    setattr(parent_module, child_name, new_module)


def load_model_graph(model_perm_config_path, verbose=True):
    """Load the model graph from the json file. Check: `do_folding`, `num_channels`, and `pre` for each module.
    """
    print_verbose(verbose, 20 * "-" + f"Loading config map" + 20 * "-")
    with open(model_perm_config_path, 'r') as f:
        model_graph = json.load(f)
    final_module_name = model_graph.pop('final_module_name')

    # if nchannels is not None and model_graph['final_module_name']['num_channels'] != nchannels:
    #     model_graph['final_module_name']['num_channels'] = nchannels

    # init permutation map for all modules
    for module_name in model_graph.keys():
        num_channels = model_graph[module_name]['num_channels']
        if not model_graph[module_name]['do_folding']:
            if num_channels is None:
                # do not permute this module, there is no channel to permute
                continue
            else:
                # for embedding-like layers
                print(f"For {module_name}, we do not fold it. We set the merge to identity matrix.")
                model_graph[module_name]['merge'] = torch.eye(num_channels, dtype=torch.float16)
                continue

        model_graph[module_name]['merge'] = None  # torch.eye(num_channels, dtype=torch.float16)
        # For attention qkv entries, set default attention_fold_mode to 'head' for backward compatibility.
        # Supported modes: 'head', 'row', 'mixed', 'qkvo_split'
        if module_name.endswith('_qkv') and 'attention_fold_mode' not in model_graph[module_name]:
            model_graph[module_name]['attention_fold_mode'] = 'head'
        # check if the module has a pre module.
        if module_name != 'input' and model_graph[module_name]['pre'] is None:
            raise ValueError(
                f"{module_name}'s pre is not defined. Please check the model config file: {model_perm_config_path}.")

    return model_graph, final_module_name


class WeightClustering:
    def __init__(self, n_clusters, n_features, device, normalize=False, use_kmeans=True, use_raw_weight=False):
        self.n_clusters = n_clusters
        self.n_features = n_features
        self.normalize = normalize
        self.use_kmeans = use_kmeans
        self.use_raw_weight = use_raw_weight
        self.device = device

    def __call__(self, weight):
        km = AgglomerativeClustering(n_clusters=self.n_clusters)

        if self.use_kmeans is True:
            km = HKMeans(n_clusters=self.n_clusters, random_state=None, n_init=10,
                         n_jobs=-1, max_iter=10, verbose=False)

        X_scaled = weight.cpu().numpy().astype(np.float32)

        if self.normalize is True:
            scaler = preprocessing.RobustScaler().fit(X_scaled)
            X_scaled = scaler.transform(X_scaled)

        t0 = time.time()

        # Ablation: use raw weight directly instead of statistical features
        if self.use_raw_weight:
            # Direct clustering on raw weight values (each row as a feature vector)
            # Standardize the raw features
            feature_scaler = preprocessing.StandardScaler()
            X_scaled = feature_scaler.fit_transform(X_scaled)
            _logger.debug(f'[RawWeight] X_scaled shape: {X_scaled.shape}')
        else:
            # Default: extract statistical features from each row
            # pca = PCA(n_components=0.9)
            # X_scaled = pca.fit_transform(X_scaled)

            # ==================== 提取每行的统计特征 ====================
            # # 不再使用 PCA，而是计算每行权重的统计特征
            # n_rows = X_scaled.shape[0]

            # # # ========== 1. 基础统计特征 ==========
            mean_vals = np.mean(X_scaled, axis=1, keepdims=True)  # 均值 [n_rows, 1]
            std_vals = np.std(X_scaled, axis=1, keepdims=True)  # 标准差 [n_rows, 1]
            skew_vals = scipy.stats.skew(X_scaled, axis=1, keepdims=True)  # 偏度 [n_rows, 1]
            kurt_vals = scipy.stats.kurtosis(X_scaled, axis=1, keepdims=True)  # 峰度 [n_rows, 1]

            # 中位数和四分位距
            median_vals = np.median(X_scaled, axis=1, keepdims=True)  # 中位数 [n_rows, 1]
            q25 = np.percentile(X_scaled, 25, axis=1, keepdims=True)
            q75 = np.percentile(X_scaled, 75, axis=1, keepdims=True)
            iqr_vals = q75 - q25  # 四分位距 [n_rows, 1]

            # 更多分位数
            q10 = np.percentile(X_scaled, 10, axis=1, keepdims=True)
            q90 = np.percentile(X_scaled, 90, axis=1, keepdims=True)
            q50 = np.percentile(X_scaled, 50, axis=1, keepdims=True)  # 与 median 相同

            # ========== 拼接所有特征 ==========
            feature_list = [
                # 基础统计（7 维）
                mean_vals, std_vals, skew_vals, kurt_vals,
                median_vals, iqr_vals, q50, q10, q90,

            #     # # 范数特征（4 维）
            #     # l1_norm, l2_norm, l_inf_norm, energy,
            #
            #     # # 频谱特征（num_freq_components + 4 维）
            #     # fft_mag_top,  # [n_rows, num_freq_components]
            #     # spectral_centroid, spectral_spread, spectral_skew, spectral_flatness,
            #
            #     # # 时域特征（2 维）
            #     # zero_crossing_rate, autocorr_lag1,
            #
            #     # # 熵特征（2 维）
            #     # shannon_entropy, renyi_entropy,
            #
            #     # # 稀疏性特征（2 维）
            #     # sparsity, gini
            ]

            X_features = np.hstack(feature_list)
            # 最终特征维度：[n_rows, ~30-40] 取决于 num_freq_components

            # 标准化特征
            feature_scaler = preprocessing.StandardScaler()
            X_scaled = feature_scaler.fit_transform(X_features)
            _logger.debug(f'X_scaled:{X_scaled.shape}')

        # =========================================================

        t1 = time.time()
        # _logger.debug(f'feature dimension reduction used time: {t1 - t0} seconds')

        km.fit(X_scaled)
        t2 = time.time()
        # _logger.debug(f'kmeans used time: {t2 - t1} seconds')
        matches = torch.zeros((self.n_features, self.n_clusters), device=self.device)

        for model_idx, match_idx in enumerate(km.labels_):
            matches[model_idx, match_idx] = 1

        merge = matches.detach().clone()

        m = merge.cpu().numpy()

        X_scaled = X_scaled / np.linalg.norm(X_scaled, axis=1)[:, None]
        inertia = (np.linalg.norm(
            X_scaled - m @ (np.diag(1.0 / np.diag(m.T @ m))) @ m.T @ X_scaled) ** 2)

        return merge.T, inertia / X_scaled.shape[0]


class DifferentiableWeightClustering:
    def __init__(
            self,
            n_clusters: int,
            n_features: int,
            device: torch.device,
            iters: int = 100,
            lr: float = 1e-3,
            tau0: float = 1.0,
            tau_min: float = 0.1,
            anneal_rate: float = 0.977,  # for 100 iterations
            alpha_ent: float = 0.1,
            gamma_recon: float = 1.0,
    ):
        """
        Differentiable Weight Clustering via Soft-to-Hard Gumbel-Softmax.

        Algorithm steps:
        1. Initialize learnable cluster centers μ ∈ R^{KxD}.
        2. For t in 1…T:
           a. Compute pairwise distances: d_{ik} = ||W_i - μ_k||_2.
           b. Form logits: l_{ik} = -d_{ik}.
           c. Soft assignment via Gumbel-Softmax at temperature τ_t:
              A_{ik} = softmax((l_{ik} + g_{ik})/τ_t),  g_{ik} ~ Gumbel(0,1).
           d. Reconstruct weights: Ŵ_i = ∑_k A_{ik} μ_k.
           e. Compute losses:
              - Reconstruction loss: 
                L_recon = (1/N) * Σ_i ||Ŵ_i - W_i||^2.
              - Assignment entropy penalty:
                L_ent = -(1/N) * Σ_i Σ_k A_{ik} log A_{ik}.
              - Total loss: 
                L = γ * L_recon + α * L_ent.
           f. Backpropagate, update μ with optimizer.
           g. Anneal temperature: τ_{t+1} = max(τ_min, τ_t * anneal_rate).
        3. After T steps, harden assignment:
           A^hard_{ik} = one-hot(argmax_k (l_{ik} + g_{ik})).
        4. Final merge matrix = (A^hard)ᵀ, inertia = mean_i ||Ŵ^hard_i - W_i||^2.

        Args:
            n_clusters:       K, number of clusters.
            n_features:       D, dimensionality of each weight vector.
            device:           torch device.
            iters:            T, number of internal optimization steps.
            lr:               Learning rate for cluster center updates.
            tau0:             Initial Gumbel-Softmax temperature.
            tau_min:          Minimum temperature for annealing.
            anneal_rate:      Multiplicative decay per iteration.
            alpha_ent:        Weight for assignment entropy penalty (α).
            gamma_recon:      Weight for reconstruction loss (γ).
        """
        self.K = n_clusters
        self.D = n_features
        self.device = device
        self.iters = iters
        self.lr = lr
        self.tau0 = tau0
        self.tau_min = tau_min
        self.anneal_rate = anneal_rate
        self.alpha_ent = alpha_ent
        self.gamma_recon = gamma_recon

    def __call__(self, weight: torch.Tensor):
        """
        Perform internal optimization of cluster centers and return final hard merge and inertia.

        Args:
            weight: Tensor [N, D] of weight vectors.

        Returns:
            merge: Tensor [K, N] hard one-hot assignments transposed.
            inertia: float, mean reconstruction MSE per sample.
        """
        W = weight.to(self.device)
        N, D = W.shape
        assert D == self.D, f"Expected D={self.D}, got {D}"

        # Initialize cluster centers
        mu = nn.Parameter(torch.randn(self.K, self.D, device=self.device))
        optimizer = torch.optim.Adam([mu], lr=self.lr)
        tau = self.tau0
        print(f"Optimizing mu for {self.iters} iterations")
        for _ in range(self.iters):
            optimizer.zero_grad()
            # (a) distances & logits
            dists = torch.cdist(W, mu)  # [N, K]
            logits = -dists
            # (b) soft assignment
            A = F.gumbel_softmax(logits, tau=tau, hard=False)  # [N, K]
            # (c) reconstruction
            W_recon = A @ mu  # [N, D]
            # (d) losses
            L_recon = F.mse_loss(W_recon, W)
            L_ent = -(A * (A + 1e-8).log()).sum(dim=1).mean()
            loss = self.gamma_recon * L_recon + self.alpha_ent * L_ent
            loss.backward()
            print(f"loss: {loss.item()}")
            optimizer.step()
            # (e) anneal temperature
            tau = max(self.tau_min, tau * self.anneal_rate)

        # Final hard assignment
        dists = torch.cdist(W, mu.detach())
        logits = -dists
        A_hard = F.gumbel_softmax(logits, tau=tau, hard=True)  # [N, K]
        W_recon = A_hard @ mu.detach()
        inertia = F.mse_loss(W_recon, W, reduction='none').mean(dim=1).mean().item()
        merge = A_hard.T  # [K, N]
        return merge, inertia


# -----------------------------------Compute weight distance/merge------------------------------------------------------------#

def weight_distance_linear_conv2d(module: nn.Module, module_name, model_graph, model, params, order, n, device,
                                  verbose=True):
    """
    n: the number of channels in the original module.
    """
    if not isinstance(module, (nn.Linear, nn.Conv2d)):
        raise TypeError("module must be an instance of nn.Linear or nn.Conv2d")
    A = None
    if order == 'output':
        assert n == model_graph[module_name][
            'num_channels'], f"num_channels {n} != {model_graph[module_name]['num_channels']}"
        for para_name, param in module.named_parameters():
            print_verbose(verbose, f'\t{module_name}.{para_name}')
            w = params[f'{module_name}.{para_name}']
            w = w.reshape((n, -1))
            if A is None:
                A = w
            else:
                A = torch.cat([A, w], dim=1)
        # Inlucde the weight of the next module which requires the current module's output
        print(f"compute {module_name}'s next module's input weight")
        for next_module_name, value in model_graph.items():
            if value['pre'] == module_name or value['consistent_map'] == module_name:
                next_module = model.get_submodule(next_module_name)
                order = 'input' if value['pre'] == module_name else 'output'
                A_next = weight_distance_module(next_module, next_module_name, model_graph, model, params, order=order,
                                                n=n, device=device, verbose=verbose)
                if A_next is None:
                    print(f"No weight used for {next_module_name} {order}")
                    continue
                A = torch.cat([A, A_next], dim=1) if A_next is not None else A

    elif order == 'input':
        for para_name, param in module.named_parameters():
            w = params[f'{module_name}.{para_name}']
            if para_name == 'weight':
                print_verbose(verbose, f'\t{module_name}.{para_name}')
                # only for weight
                assert n == param.size()[1], f"num_channels {n} != {param.size()[1]}"
                w = torch.moveaxis(w, 1, 0).reshape((n, -1))
                if A is None:
                    A = w
                else:
                    A = torch.cat([A, w], dim=1)
    else:
        raise ValueError(f"Invalid order. Must be 'input' or 'output'.")
    return A


def weight_distance_batchnorm2d(module: nn.Module, module_name, model_graph, model, params, order, n, device,
                                verbose=True):
    """
    n: the number of channels in the original module.
    """
    if not isinstance(module, nn.BatchNorm2d):
        raise TypeError("module must be an instance of nn.BatchNorm2d")
    A = None
    if order == 'output':
        assert n == model_graph[module_name][
            'num_channels'], f"num_channels {n} != {model_graph[module_name]['num_channels']}"
        for para_name, param in module.named_parameters():
            print_verbose(verbose, f'\t{module_name}.{para_name}')
            w = params[f'{module_name}.{para_name}']
            w = w.reshape((n, -1))
            if A is None:
                A = w
            else:
                A = torch.cat([A, w], dim=1)
    else:
        raise ValueError(f"Invalid order. Must be 'output'.")
    return A


def weight_distance_layernorm2d(module: LayerNorm2d, module_name, model_graph, model, params, order, n, device,
                                verbose=True):
    """
    n: the number of channels in the original module.
    """
    if not isinstance(module, LayerNorm2d):
        raise TypeError("module must be an instance of LayerNorm2d")
    A = None
    if order == 'output':
        assert n == model_graph[module_name][
            'num_channels'], f"num_channels {n} != {model_graph[module_name]['num_channels']}"
        for para_name, param in module.named_parameters():
            print_verbose(verbose, f'\t{module_name}.{para_name}')
            w = params[f'{module_name}.{para_name}']
            w = w.reshape((n, -1))
            if A is None:
                A = w
            else:
                A = torch.cat([A, w], dim=1)
    else:
        raise ValueError(f"Invalid order. Must be 'output'.")
    return A


def weight_distance_llama_attention(module: LlamaAttention, module_name, model_graph, model, params, order, n, device,
                                    verbose=True):
    """
    n: the number of channels in the original module.
    n_folded: the number of channels you want to fold.

    Returns:
        - 'head' mode (order='output'): Tensor of shape (num_heads, head_dim * hidden_size * num_proj)
          used for clustering across heads.
        - 'row' mode (order='output'): list of Tensors, one per head, each of shape
          (head_dim, hidden_size * num_proj), used for per-head row clustering.
        - order='input': Tensor of shape (hidden_size, ...) as before.
    """
    num_qkv_channels = model_graph[f"{module_name}_qkv"]["num_channels"]
    num_o_channels = model_graph[f"{module_name}_o"]["num_channels"]
    attention_fold_mode = model_graph[f"{module_name}_qkv"].get('attention_fold_mode', 'head')
    if module.num_key_value_groups == 1:
        assert num_qkv_channels == module.num_heads, f"num_qkv_channels {num_qkv_channels} != {module.num_heads}"
    else:
        assert num_qkv_channels == module.num_key_value_heads, f"num_qkv_channels {num_qkv_channels} != {module.num_key_value_heads}"
    assert num_o_channels == module.hidden_size, f"num_o_channels {num_o_channels} != {module.hidden_size}"
    # in llama2 7b, num_qkv_channels = num_heads = hidden_size/head_dim = 4096/128 = 32
    # in llama2 7b, num_o_channels = hidden_size = 4096
    A = None
    if order == 'output':
        if attention_fold_mode == 'head':
            # ---- Original 'head' mode: cluster across heads ----
            # Builds A of shape (num_heads, head_dim * hidden_size * num_proj)
            if module.num_key_value_groups == 1:
                assert n == module.num_heads, f"num_heads {n} != {module.num_heads}"
            else:
                assert n == module.num_key_value_heads, f"num_key_value_heads {n} != {module.num_key_value_heads}"
            for sub_module_name in ['q_proj', 'k_proj', 'v_proj']:
                num_heads = module.num_heads if sub_module_name == 'q_proj' else module.num_key_value_heads
                if sub_module_name == 'q_proj' and module.num_key_value_groups > 1:
                    continue
                sub_module = model.get_submodule(f'{module_name}.{sub_module_name}')
                for para_name, param in sub_module.named_parameters():
                    print_verbose(verbose, f'\t{module_name}.{sub_module_name}.{para_name}')
                    w = params[f'{module_name}.{sub_module_name}.{para_name}']
                    if para_name == 'weight':
                        # Reshape to [num_heads, head_dim * hidden_size]
                        w = w.reshape((num_heads, module.head_dim, module.hidden_size)).reshape((num_heads, -1))
                    else:
                        w = w.reshape((num_heads, module.head_dim, -1)).reshape((num_heads, -1))
                    A = w if A is None else torch.cat([A, w], dim=1)

            for sub_module_name in ['o_proj']:
                if module.num_key_value_groups > 1:
                    continue
                sub_module = model.get_submodule(f'{module_name}.{sub_module_name}')
                for para_name, param in sub_module.named_parameters():
                    w = params[f'{module_name}.{sub_module_name}.{para_name}']
                    if para_name == 'weight':
                        print_verbose(verbose, f'\t{module_name}.{sub_module_name}.{para_name}')
                        # o's weight shape: (hidden_size, num_heads * head_dim)
                        w = torch.moveaxis(w, 1, 0).reshape(
                            (module.num_heads, module.head_dim, module.hidden_size)).reshape((module.num_heads, -1))
                        A = w if A is None else torch.cat([A, w], dim=1)

            for next_module_name, value in model_graph.items():
                if value['pre'] == module_name or value['consistent_map'] == module_name:
                    next_module = model.get_submodule(next_module_name)
                    next_order = 'input' if value['pre'] == module_name else 'output'
                    A_next = weight_distance_module(next_module, next_module_name, model_graph, model, params,
                                                    order=next_order, n=n, device=device, verbose=verbose)
                    A = torch.cat([A, A_next], dim=1) if A_next is not None else A

        elif attention_fold_mode == 'row':
            # ---- row mode: cluster row-PAIRS within each head (V/O only for RoPE safety) ----
            assert n == module.num_heads, f"num_heads {n} != {module.num_heads}"
            if module.num_key_value_groups > 1:
                raise NotImplementedError("row mode does not support GQA")
            assert module.head_dim % 2 == 0, "head_dim must be even for RoPE-aware row clustering"
            num_pairs = module.head_dim // 2

            def to_pair_features(w_heads):
                even = w_heads[:, 0::2, :]
                odd  = w_heads[:, 1::2, :]
                paired = torch.cat([even, odd], dim=-1)
                return [paired[h] for h in range(module.num_heads)]

            w_q = params[f'{module_name}.q_proj.weight'].reshape(module.num_heads, module.head_dim, module.hidden_size)
            A_per_head = to_pair_features(w_q)
            w_k = params[f'{module_name}.k_proj.weight'].reshape(module.num_heads, module.head_dim, module.hidden_size)
            A_per_head = [torch.cat([A_per_head[h], to_pair_features(w_k)[h]], dim=1) for h in range(module.num_heads)]
            w_v = params[f'{module_name}.v_proj.weight'].reshape(module.num_heads, module.head_dim, module.hidden_size)
            A_per_head = [torch.cat([A_per_head[h], to_pair_features(w_v)[h]], dim=1) for h in range(module.num_heads)]
            w_o = torch.moveaxis(params[f'{module_name}.o_proj.weight'], 1, 0).reshape(module.num_heads, module.head_dim, module.hidden_size)
            A_per_head = [torch.cat([A_per_head[h], to_pair_features(w_o)[h]], dim=1) for h in range(module.num_heads)]
            print_verbose(verbose, f'\t{module_name} Q/K/V/O [row mode, pair-level, {num_pairs} pairs/head]')
            return A_per_head

        elif attention_fold_mode == 'mixed':
            # ---- mixed mode: head-level for Q/K, row-level for V/O ----
            # Returns a tuple: (A_qk, A_vo_per_head)
            #   A_qk: (num_heads, head_dim * hidden_size * 2) for head-level clustering of Q/K
            #   A_vo_per_head: list of (head_dim, hidden_size * 2) for row-level clustering of V/O
            assert n == module.num_heads, f"num_heads {n} != {module.num_heads}"
            if module.num_key_value_groups > 1:
                raise NotImplementedError("mixed mode does not support GQA")

            # Q/K: head-level features (same as head mode but only Q and K)
            A_qk = None
            for sub_module_name in ['q_proj', 'k_proj']:
                w = params[f'{module_name}.{sub_module_name}.weight']
                w = w.reshape(module.num_heads, module.head_dim, module.hidden_size).reshape(module.num_heads, -1)
                A_qk = w if A_qk is None else torch.cat([A_qk, w], dim=1)

            # V/O: row-level features per head
            w_v = params[f'{module_name}.v_proj.weight'].reshape(module.num_heads, module.head_dim, module.hidden_size)
            A_vo = [w_v[h] for h in range(module.num_heads)]
            w_o = torch.moveaxis(params[f'{module_name}.o_proj.weight'], 1, 0).reshape(module.num_heads, module.head_dim, module.hidden_size)
            A_vo = [torch.cat([A_vo[h], w_o[h]], dim=1) for h in range(module.num_heads)]

            print_verbose(verbose, f'\t{module_name} Q/K [head mode] + V/O [row mode]')
            return (A_qk, A_vo)

        elif attention_fold_mode == 'qkvo_split':
            # ---- qkvo_split: Q/K head-level clustering, V/O row-level clustering ----
            # Q/K head_dim stays unchanged (RoPE-safe).
            # V/O head_dim is compressed (V not RoPE-sensitive).
            # After Q/K head merge: new_num_heads heads, head_dim unchanged.
            # After V/O row merge: new_num_heads heads, new_head_dim rows.
            
            if module.num_key_value_groups == 1:
                # MHA: Q/K/V all have num_heads
                assert n == module.num_heads, f"num_heads {n} != {module.num_heads}"
                
                # Q/K: head-level features (Q and K concatenated per head)
                A_qk = None
                for sub_module_name in ['q_proj', 'k_proj']:
                    w = params[f'{module_name}.{sub_module_name}.weight']
                    w = w.reshape(module.num_heads, module.head_dim, module.hidden_size).reshape(module.num_heads, -1)
                    A_qk = w if A_qk is None else torch.cat([A_qk, w], dim=1)

                # V/O: row-level features per head (V output + O input concatenated)
                w_v = params[f'{module_name}.v_proj.weight'].reshape(
                    module.num_heads, module.head_dim, module.hidden_size)
                A_vo = [w_v[h] for h in range(module.num_heads)]
                w_o = torch.moveaxis(params[f'{module_name}.o_proj.weight'], 1, 0).reshape(
                    module.num_heads, module.head_dim, module.hidden_size)
                A_vo = [torch.cat([A_vo[h], w_o[h]], dim=1) for h in range(module.num_heads)]

                print_verbose(verbose, f'\t{module_name} Q/K [head-level] + V/O [row-level, {module.head_dim} rows/head]')
                return (A_qk, A_vo)
            
            else:
                # GQA: K/V have num_key_value_heads, Q has num_heads
                # Only compress V/O rows (head_dim), not head count
                assert n == module.num_key_value_heads, f"num_key_value_heads {n} != {module.num_key_value_heads}"
                
                # K/V: head-level features for KV heads only
                A_qk = None
                for sub_module_name in ['k_proj', 'v_proj']:
                    w = params[f'{module_name}.{sub_module_name}.weight']
                    w = w.reshape(module.num_key_value_heads, module.head_dim, module.hidden_size).reshape(module.num_key_value_heads, -1)
                    A_qk = w if A_qk is None else torch.cat([A_qk, w], dim=1)
                
                # V/O: row-level features per KV head
                # V: (num_key_value_heads, head_dim, hidden)
                w_v = params[f'{module_name}.v_proj.weight'].reshape(
                    module.num_key_value_heads, module.head_dim, module.hidden_size)
                A_vo = [w_v[h] for h in range(module.num_key_value_heads)]
                
                # O: (hidden, num_heads * head_dim), but grouped by KV heads
                # Each KV head corresponds to g consecutive Q heads
                g = module.num_key_value_groups
                w_o = torch.moveaxis(params[f'{module_name}.o_proj.weight'], 1, 0).reshape(
                    module.num_heads, module.head_dim, module.hidden_size)
                # Average the g Q-head blocks that belong to each KV head
                for kv_h in range(module.num_key_value_heads):
                    o_group = w_o[kv_h * g : (kv_h + 1) * g]  # (g, head_dim, hidden)
                    o_avg = o_group.mean(dim=0)  # (head_dim, hidden)
                    A_vo[kv_h] = torch.cat([A_vo[kv_h], o_avg], dim=1)
                
                print_verbose(verbose, f'\t{module_name} [GQA] K/V [head-level, {module.num_key_value_heads} heads] + V/O [row-level, {module.head_dim} rows/head]')
                return (A_qk, A_vo)
        else:
            raise ValueError(f"Unknown attention_fold_mode: '{attention_fold_mode}'. Must be 'head' or 'row'.")

    elif order == 'input':
        assert n == module.hidden_size, f"hidden_size {n} != {module.hidden_size}"
        for sub_module_name in ['q_proj', 'k_proj', 'v_proj']:
            sub_module = model.get_submodule(f'{module_name}.{sub_module_name}')
            for para_name, param in sub_module.named_parameters():
                w = params[f'{module_name}.{sub_module_name}.{para_name}']
                if para_name == 'weight':
                    print_verbose(verbose, f'\t{module_name}.{sub_module_name}.{para_name}')
                    # we move the hidden_size to the first dim, and then reshape it to [hidden_size, -1]
                    w = torch.moveaxis(w, 1, 0).reshape((module.hidden_size, -1))
                    A = w if A is None else torch.cat([A, w], dim=1)
    else:
        raise ValueError(f"Invalid order. Must be 'input' or 'output'.")
    return A


def weight_distance_llama_mlp(module: LlamaMLP, module_name, model_graph, model, params, order, n, device,
                              verbose=True):
    """
    n: the number of channels in the original module.
    n_folded: the number of channels you want to fold.
    """
    num_gateup_channels = model_graph[f"{module_name}_gateup"]["num_channels"]
    num_down_channels = model_graph[f"{module_name}_down"]["num_channels"]
    assert num_gateup_channels == module.intermediate_size, f"num_gateup_channels {num_gateup_channels} != {module.intermediate_size}"
    assert num_down_channels == module.hidden_size, f"num_down_channels {num_down_channels} != {module.hidden_size}"
    # in llama2 7b, num_gateup_channels = intermediate_size = 11008
    # in llama2 7b, num_down_channels = hidden_size = 4096
    A = None
    if order == 'output':
        assert n == num_gateup_channels, f"num_gateup_channels {n} != {num_gateup_channels}"
        for sub_module_name in ['gate_proj', 'up_proj']:
            sub_module = model.get_submodule(f'{module_name}.{sub_module_name}')
            for para_name, param in sub_module.named_parameters():
                print_verbose(verbose, f'\t{module_name}.{sub_module_name}.{para_name}')
                w = params[f'{module_name}.{sub_module_name}.{para_name}']
                # gate_proj and up_proj weight shape: (intermediate_size, hidden_size)
                w = w.reshape((num_gateup_channels, -1))
                if A is None:
                    A = w
                else:
                    A = torch.cat([A, w], dim=1)
        for sub_module_name in ['down_proj']:
            sub_module = model.get_submodule(f'{module_name}.{sub_module_name}')
            for para_name, param in sub_module.named_parameters():
                w = params[f'{module_name}.{sub_module_name}.{para_name}']
                # In case of permuting output channel of gate and up, we aslo permute the input channel of down.
                if para_name == 'weight':
                    print_verbose(verbose, f'\t{module_name}.{sub_module_name}.{para_name}')
                    # down_proj weight shape: (hidden_size, intermediate_size)
                    # note: n == num_gateup_channels == intermediate_size
                    w = torch.moveaxis(w, 1, 0).reshape((num_gateup_channels, -1))
                    if A is None:
                        A = w
                    else:
                        A = torch.cat([A, w], dim=1)
        # for next_module_name, value in model_graph.items():
        #     if value['pre'] == module_name or value['consistent_map'] == module_name:
        #         next_module = model.get_submodule(next_module_name)
        #         order = 'input' if value['pre'] == module_name else 'output'
        #         A_next = weight_distance_module(next_module, next_module_name, model_graph, model,params, order=order, n=n, device=device, verbose=verbose)
        #         A = torch.cat([A, A_next], dim=1) if A_next is not None else A
    elif order == 'input':
        assert n == module.hidden_size, f"hidden_size {n} != {module.hidden_size}"
        for sub_module_name in ['gate_proj', 'up_proj']:
            sub_module = model.get_submodule(f'{module_name}.{sub_module_name}')
            for para_name, param in sub_module.named_parameters():
                w = params[f'{module_name}.{sub_module_name}.{para_name}']
                if para_name == 'weight':
                    print_verbose(verbose, f'\t{module_name}.{sub_module_name}.{para_name}')
                    # gate_proj and up_proj weight shape: (intermediate_size, hidden_size)
                    # Note: note n==module.hidden_size
                    w = torch.moveaxis(w, 1, 0).reshape((module.hidden_size, -1))
                    if A is None:
                        A = w
                    else:
                        A = torch.cat([A, w], dim=1)
    else:
        raise ValueError(f"Invalid order. Must be 'input' or 'output'.")
    return A


def weight_distance_module(module, module_name, model_graph, model, params, order, n, device, verbose=True):
    if isinstance(module, _AttentionTypes):
        return weight_distance_llama_attention(module, module_name, model_graph, model, params, order, n, device,
                                               verbose=verbose)
    elif isinstance(module, _MLPTypes):
        return weight_distance_llama_mlp(module, module_name, model_graph, model, params, order, n, device,
                                         verbose=verbose)
    elif isinstance(module, (nn.Linear, nn.Conv2d)):
        return weight_distance_linear_conv2d(module, module_name, model_graph, model, params, order, n, device,
                                             verbose=verbose)
    elif isinstance(module, nn.BatchNorm2d):
        if order == 'input':
            order = 'output'
            print(f"\tBatchNorm2d's input order is not supported. We convert it to output order.")
        return weight_distance_batchnorm2d(module, module_name, model_graph, model, params, order, n, device,
                                           verbose=verbose)
    elif isinstance(module, LayerNorm2d):
        if order == 'input':
            order = 'output'
            print(f"\tLayerNorm2d's input order is not supported. We convert it to output order.")
        return weight_distance_layernorm2d(module, module_name, model_graph, model, params, order, n, device,
                                           verbose=verbose)
    else:
        print(f"Skip {module_name} {order}")
        return None


def get_weight_merge(module, module_name, model_graph, model, params, order, n, n_folded, device, normalize=False,
                     use_kmeans=True, use_raw_weight=False, verbose=True):
    """
    Compute the merge matrix (or list of per-head merge matrices for attention row mode).

    For LlamaAttention in 'row' mode (order='output'):
        - Performs num_heads independent clustering operations, one per head.
        - Each head's feature matrix has shape (head_dim, feature_dim).
        - Returns a list of merge tensors, one per head, each of shape (n_folded_per_head, head_dim).
        - n_folded_per_head is uniform across heads by default (n_folded rows per head).
        - The returned merge is stored in model_graph[qkv_submodule_name]['merge'] as a list.

    For all other cases:
        - Returns a single merge tensor of shape (n_folded, n).
    """
    A = weight_distance_module(module, module_name, model_graph, model, params, order, n, device, verbose=verbose)

    # Special handling for LlamaAttention row/mixed mode: A is a list or tuple
    if isinstance(module, _AttentionTypes) and order == 'output':
        attention_fold_mode = model_graph[f"{module_name}_qkv"].get('attention_fold_mode', 'head')

        if attention_fold_mode in ('mixed', 'qkvo_split'):
            # A is a tuple: (A_qk, A_vo_per_head)
            assert isinstance(A, tuple) and len(A) == 2
            A_qk, A_vo = A

            # 1. Head-level clustering for Q/K
            n_folded_qk = max(1, round(n * (n_folded / n)))  # same as n_folded
            print(f"[mixed] Q/K head clustering: {n} -> {n_folded_qk}")
            merger_qk = WeightClustering(n_clusters=n_folded_qk, n_features=A_qk.shape[0],
                                         device=device, normalize=normalize, use_kmeans=use_kmeans,
                                         use_raw_weight=use_raw_weight)
            merge_qk, inertia_qk = merger_qk(A_qk)
            del merger_qk

            # 2. Row-level clustering for V/O (per head)
            num_heads = len(A_vo)
            head_dim = A_vo[0].shape[0]
            pr_vo = model_graph[f"{module_name}_qkv"].get('pr_vo', n_folded / n)
            n_folded_vo = max(1, round(head_dim * (1 - pr_vo)))
            print(f"[mixed] V/O row clustering: head_dim {head_dim} -> {n_folded_vo}")
            merge_vo_list = []
            total_inertia_vo = 0.0
            for h in range(num_heads):
                A_h = A_vo[h]
                merger_h = WeightClustering(n_clusters=n_folded_vo, n_features=A_h.shape[0],
                                            device=device, normalize=normalize, use_kmeans=use_kmeans,
                                            use_raw_weight=use_raw_weight)
                merge_h, inertia_h = merger_h(A_h)
                merge_vo_list.append(merge_h)
                total_inertia_vo += inertia_h if inertia_h is not None else 0.0
                del merger_h
                torch.cuda.empty_cache()

            _logger.info(f"[mixed] Q/K merge: ({n_folded_qk}, {n}), "
                         f"V/O merge: ({n_folded_vo}, {head_dim}) x {num_heads} heads, "
                         f"avg_inertia_vo={total_inertia_vo/num_heads:.6f}")
            del A
            torch.cuda.empty_cache()
            # Return as dict so cluster_llama_attention can distinguish
            return {'qk': merge_qk, 'vo': merge_vo_list, 'inertia_qk': inertia_qk,
                    'inertia_vo': total_inertia_vo / num_heads}, inertia_qk

        if attention_fold_mode == 'row':
            # A is a list of (head_dim, feature_dim) tensors, one per head
            assert isinstance(A, list), "Expected list of per-head tensors for row mode"
            num_heads = len(A)
            head_dim = A[0].shape[0]
            # n and n_folded here refer to num_heads and new_num_heads (from the config),
            # but in row mode we compress head_dim instead. Derive the per-head compression ratio
            # from n_folded/n (= 1 - pr) and apply it to head_dim.
            compression_ratio = n_folded / n  # e.g. 16/32 = 0.5
            n_folded_per_head = max(1, round(head_dim * compression_ratio))
            # head_dim here is actually num_pairs (head_dim//2) since we cluster at pair level
            # Ensure n_folded_per_head is even so new_head_dim = n_folded_per_head*2 is valid
            # (head_dim is num_pairs, n_folded_per_head is new_num_pairs)
            n_folded_per_head = max(1, round(head_dim * compression_ratio))
            _logger.info(
                f"\n{'='*60}\n"
                f"[Row-mode Clustering] Layer: {module_name}\n"
                f"  num_heads={num_heads}, head_dim={head_dim}, "
                f"compression_ratio={compression_ratio:.4f}, n_folded_per_head={n_folded_per_head}\n"
                f"  Feature matrix per head: ({head_dim}, {A[0].shape[1]})"
            )
            merge_list = []
            total_inertia = 0.0
            for h in range(num_heads):
                A_h = A[h]
                t0 = time.time()
                merger_h = WeightClustering(
                    n_clusters=n_folded_per_head,
                    n_features=A_h.shape[0],
                    device=device,
                    normalize=normalize,
                    use_kmeans=use_kmeans,
                    use_raw_weight=use_raw_weight
                )
                merge_h, inertia_h = merger_h(A_h)
                elapsed = time.time() - t0
                _logger.debug(
                    f"  [Head {h:02d}/{num_heads-1:02d}] "
                    f"input=({A_h.shape[0]}, {A_h.shape[1]}) -> "
                    f"merge=({merge_h.shape[0]}, {merge_h.shape[1]}), "
                    f"inertia={inertia_h:.6f}, time={elapsed:.3f}s"
                )
                merge_list.append(merge_h)
                total_inertia += inertia_h if inertia_h is not None else 0.0
                del merger_h
                torch.cuda.empty_cache()
            avg_inertia = total_inertia / num_heads
            _logger.info(
                f"  head_dim: {head_dim} -> {n_folded_per_head}, "
                f"avg_inertia={avg_inertia:.6f}\n"
                f"{'='*60}"
            )
            del A
            torch.cuda.empty_cache()
            return merge_list, avg_inertia

    # Standard path (head mode or non-attention modules)
    print(f"A shape: {A.shape}")
    print(f"n_folded:{n_folded}, n:{n}")

    print(f"Creating WeightClustering with n_clusters={n_folded}, n_features={A.shape[0]}")
    merger = WeightClustering(n_clusters=n_folded, n_features=A.shape[0], device=device, normalize=normalize,
                              use_kmeans=use_kmeans, use_raw_weight=use_raw_weight)
    merge, inertia = merger(A)

    if merge is None:
        print(f"Error: merge is None after clustering for {module_name}. Returning None.")
        return None, None

    if inertia is not None and (not np.isfinite(inertia) or inertia < 0):
        print(f"Warning: inertia is {inertia} for {module_name}. Setting to 0.")
        inertia = 0.0

    del A, merger
    torch.cuda.empty_cache()

    return merge, inertia


# -----------------------------------cluster the weight------------------------------------------------------------#
def cluster_llama_attention(model, model_graph, module_name, order: str, device,verbose=True):
    qkv_submodule_name = module_name + "_qkv"
    o_submodule_name = module_name + "_o"
    if not model_graph[qkv_submodule_name]['do_folding']:
        print_verbose(verbose, f"Skip {qkv_submodule_name}")
        return
    print_verbose(verbose, f"Try to cluster {module_name} {order}")

    # Guard against double-clustering (can happen in on-the-fly mode)
    if getattr(model.get_submodule(module_name), '_mixed_clustered', False):
        print_verbose(verbose, f"Skip {module_name}: already clustered")
        return

    attention_fold_mode = model_graph[qkv_submodule_name].get('attention_fold_mode', 'head')

    with torch.no_grad():
        module = model.get_submodule(module_name)
        assert isinstance(module, _AttentionTypes), f"module {module_name} is not an instance of LlamaAttention/Qwen2Attention"

        if order == 'output':
            if attention_fold_mode == 'head':
                # ---- Original 'head' mode: reduce num_heads ----
                # in llama2 7b, num_qkv_channels = num_heads = hidden_size/head_dim = 4096/128 = 32
                # in llama2 7b, num_o_channels = hidden_size = 4096
                qkv_output_merge = model_graph[qkv_submodule_name]['merge'].to(torch.float16).to(device)
                print(o_submodule_name)
                o_output_merge = model_graph[o_submodule_name]['merge'].to(torch.float16).to(device)

                g = module.num_key_value_groups  # 1 for MHA, >1 for GQA

                # For GQA: expand KV merge (n_kv_in x n_kv_in) -> Q merge (n_q_in x n_q_in)
                # KV merge maps n_kv_in old KV heads -> n_kv_out new KV heads.
                # Each KV head i owns g consecutive Q heads [i*g .. (i+1)*g).
                # So Q head (i*g+gi) maps to new Q head (new_kv*g+gi) following the same assignment.
                if g > 1:
                    n_kv_in = qkv_output_merge.shape[1]   # old num_key_value_heads
                    n_kv_out = qkv_output_merge.shape[0]  # new num_key_value_heads
                    n_q_in = n_kv_in * g
                    n_q_out = n_kv_out * g
                    q_merge = torch.zeros(n_q_out, n_q_in,
                                          dtype=qkv_output_merge.dtype,
                                          device=qkv_output_merge.device)
                    for new_kv in range(n_kv_out):
                        for old_kv in range(n_kv_in):
                            w = qkv_output_merge[new_kv, old_kv]
                            if w != 0:
                                for gi in range(g):
                                    q_merge[new_kv * g + gi, old_kv * g + gi] = w
                else:
                    q_merge = qkv_output_merge

                for sub_module_name in ['q_proj', 'k_proj', 'v_proj']:
                    num_heads = module.num_heads if sub_module_name == 'q_proj' else module.num_key_value_heads
                    sub_module = model.get_submodule(f'{module_name}.{sub_module_name}')
                    cur_merge = q_merge if sub_module_name == 'q_proj' else qkv_output_merge
                    for para_name, param in sub_module.named_parameters():
                        if para_name == 'weight':
                            reshaped_data = param.data.reshape(num_heads, module.head_dim, module.hidden_size)
                            shape = reshaped_data.shape
                            merged = (torch.diag(1.0 / torch.diag(
                                cur_merge @ cur_merge.T))) @ cur_merge @ reshaped_data.reshape(shape[0], -1)
                            merged = merged.reshape(cur_merge.shape[0], *shape[1:])
                            param.data = merged.reshape(cur_merge.shape[0] * module.head_dim, module.hidden_size)
                        elif para_name == 'bias':
                            # bias shape: (num_heads * head_dim,) — reshape, merge, reshape back
                            cur_norm = torch.diag(1.0 / torch.diag(cur_merge @ cur_merge.T))
                            b = param.data.reshape(num_heads, module.head_dim)
                            param.data = (cur_norm @ cur_merge @ b).reshape(cur_merge.shape[0] * module.head_dim)
                        print_verbose(verbose, f"\t{module_name}.{para_name} {order} Done.")

                sub_module_name = 'o_proj'
                o_module = model.get_submodule(f'{module_name}.{sub_module_name}')
                for para_name, param in o_module.named_parameters():
                    if para_name == 'weight':
                        # o_proj weight: (hidden_size, num_heads * head_dim), indexed by Q heads
                        reshaped_data = param.data.permute(1, 0).reshape(
                            (module.num_heads, module.head_dim, module.hidden_size))
                        shape = reshaped_data.shape
                        merged = q_merge @ reshaped_data.reshape(shape[0], -1)
                        merged = merged.reshape(q_merge.shape[0], *shape[1:])
                        merged = merged.reshape(q_merge.shape[0] * module.head_dim, module.hidden_size)
                        param.data = merged.permute(1, 0)
                        shape = param.data.shape
                        merged = (torch.diag(
                            1.0 / torch.diag(o_output_merge @ o_output_merge.T))) @ o_output_merge @ param.data.reshape(
                            shape[0], -1)
                        merged = merged.reshape(o_output_merge.shape[0], *shape[1:])
                        param.data = merged
                    if para_name == 'bias':
                        param.data = (torch.diag(
                            1.0 / torch.diag(o_output_merge @ o_output_merge.T))) @ o_output_merge @ param.data
                    print_verbose(verbose, f"\t{module_name}.{para_name} {order} Done.")

                # update num_heads and num_key_value_heads
                new_num_kv_heads = qkv_output_merge.shape[0]
                if g > 1:
                    # GQA: Q heads scale with KV heads
                    module.num_heads = new_num_kv_heads * g
                    module.num_key_value_heads = new_num_kv_heads
                else:
                    module.num_heads = new_num_kv_heads
                    module.num_key_value_heads = new_num_kv_heads

                del qkv_output_merge, o_output_merge
                torch.cuda.empty_cache()

                print(f"merge {module_name}'s next module's input weight")
                for next_module_name, value in model_graph.items():
                    if value['pre'] == module_name:
                        next_module = model.get_submodule(next_module_name)
                        cluster_module(model, next_module, model_graph, next_module_name, order='input', device=device,
                                       verbose=verbose)

            elif attention_fold_mode in ('mixed', 'qkvo_split'):
                # ---- qkvo_split: Q/K head-level, V/O head-level then row-level ----
                # Step 1: Q/K/V all do head-level merge (same as head mode)
                # Step 2: V/O additionally do row-level merge on the merged heads
                merge_dict = model_graph[qkv_submodule_name]['merge']
                assert isinstance(merge_dict, dict), f"Expected dict for mixed/qkvo_split mode"

                qkv_output_merge = merge_dict['qk'].to(torch.float16).to(device)
                o_output_merge = model_graph[o_submodule_name]['merge'].to(torch.float16).to(device)

                g = module.num_key_value_groups
                is_gqa = g > 1
                
                if is_gqa:
                    # GQA: qkv_output_merge is for KV heads
                    num_kv_heads = module.num_key_value_heads
                    num_q_heads = module.num_heads
                    orig_head_dim = module.head_dim
                    new_num_kv_heads = qkv_output_merge.shape[0]
                    new_num_q_heads = new_num_kv_heads * g
                    
                    # Expand KV merge to Q merge (same logic as head mode)
                    n_kv_in = qkv_output_merge.shape[1]
                    n_kv_out = qkv_output_merge.shape[0]
                    n_q_in = n_kv_in * g
                    n_q_out = n_kv_out * g
                    q_merge = torch.zeros(n_q_out, n_q_in,
                                          dtype=qkv_output_merge.dtype,
                                          device=qkv_output_merge.device)
                    for new_kv in range(n_kv_out):
                        for old_kv in range(n_kv_in):
                            w = qkv_output_merge[new_kv, old_kv]
                            if w != 0:
                                for gi in range(g):
                                    q_merge[new_kv * g + gi, old_kv * g + gi] = w
                else:
                    # MHA: same merge for Q/K/V
                    num_heads = module.num_heads
                    orig_head_dim = module.head_dim
                    new_num_heads = qkv_output_merge.shape[0]
                    q_merge = qkv_output_merge

                # Get V/O compression ratio from config
                pr_vo = model_graph[qkv_submodule_name].get('pr_vo', qkv_output_merge.shape[0] / (num_kv_heads if is_gqa else num_heads))
                new_head_dim = max(1, round(orig_head_dim * (1 - pr_vo)))

                if is_gqa:
                    _logger.info(
                        f"\n{'*'*60}\n"
                        f"[qkvo_split GQA Merge] Layer: {module_name}\n"
                        f"  Q: {num_q_heads}h x {orig_head_dim}d -> {new_num_q_heads}h x {orig_head_dim}d (no head merge, follows KV)\n"
                        f"  K/V: {num_kv_heads}h x {orig_head_dim}d -> {new_num_kv_heads}h x {orig_head_dim}d (head merge)\n"
                        f"  V/O rows: {orig_head_dim}d -> {new_head_dim}d (row merge)"
                    )
                else:
                    _logger.info(
                        f"\n{'*'*60}\n"
                        f"[qkvo_split Merge] Layer: {module_name}\n"
                        f"  Q/K: {num_heads}h x {orig_head_dim}d -> {new_num_heads}h x {orig_head_dim}d\n"
                        f"  V/O: {num_heads}h x {orig_head_dim}d -> {new_num_heads}h x {new_head_dim}d"
                    )

                # ---- Q/K/V: head-level merge ----
                qkv_norm = torch.diag(1.0 / torch.diag(qkv_output_merge @ qkv_output_merge.T))
                
                for sub_module_name in ['q_proj', 'k_proj', 'v_proj']:
                    sub_module = model.get_submodule(f'{module_name}.{sub_module_name}')
                    if is_gqa and sub_module_name == 'q_proj':
                        # GQA: Q uses expanded merge
                        cur_merge = q_merge
                        cur_norm = torch.diag(1.0 / torch.diag(cur_merge @ cur_merge.T))
                        cur_num_heads = num_q_heads
                        new_cur_num_heads = new_num_q_heads
                    else:
                        # K/V use KV merge (MHA: all use same merge)
                        cur_merge = qkv_output_merge
                        cur_norm = qkv_norm
                        cur_num_heads = num_kv_heads if is_gqa else num_heads
                        new_cur_num_heads = new_num_kv_heads if is_gqa else new_num_heads
                    
                    for para_name, param in sub_module.named_parameters():
                        if para_name == 'weight':
                            reshaped = param.data.reshape(cur_num_heads, orig_head_dim, module.hidden_size)
                            merged = cur_norm @ cur_merge @ reshaped.reshape(cur_num_heads, -1)
                            param.data = merged.reshape(new_cur_num_heads, orig_head_dim, module.hidden_size).reshape(
                                new_cur_num_heads * orig_head_dim, module.hidden_size)
                            # Store merge matrix for SVD repair (scheme 3)
                            setattr(sub_module, '_merge_matrix_weight', cur_merge.cpu())
                        elif para_name == 'bias':
                            # bias shape: (cur_num_heads * head_dim,) — reshape to (cur_num_heads, head_dim), merge, reshape back
                            b = param.data.reshape(cur_num_heads, orig_head_dim)
                            param.data = (cur_norm @ cur_merge @ b).reshape(new_cur_num_heads * orig_head_dim)
                        print_verbose(verbose, f"\t{module_name}.{sub_module_name}.{para_name} {order} Done.")

                # ---- O: head-level merge ----
                o_module_sub = model.get_submodule(f'{module_name}.o_proj')
                for para_name, param in o_module_sub.named_parameters():
                    if para_name == 'weight':
                        w_before = param.data.shape
                        # O uses Q merge (MHA: same as qkv_output_merge)
                        reshaped = param.data.permute(1, 0).reshape(
                            num_q_heads if is_gqa else num_heads, orig_head_dim, module.hidden_size)
                        # input side: no norm
                        merged = q_merge @ reshaped.reshape(reshaped.shape[0], -1)
                        merged = merged.reshape(new_num_q_heads if is_gqa else new_num_heads, orig_head_dim, module.hidden_size).reshape(
                            (new_num_q_heads if is_gqa else new_num_heads) * orig_head_dim, module.hidden_size)
                        param.data = merged.permute(1, 0)
                        # output side: o_output_merge
                        shape = param.data.shape
                        o_norm = torch.diag(1.0 / torch.diag(o_output_merge @ o_output_merge.T))
                        param.data = (o_norm @ o_output_merge @ param.data.reshape(shape[0], -1)).reshape(
                            o_output_merge.shape[0], *shape[1:])
                        _logger.debug(f"  [o_proj] weight: {w_before} -> {param.data.shape}")
                    if para_name == 'bias':
                        o_norm = torch.diag(1.0 / torch.diag(o_output_merge @ o_output_merge.T))
                        param.data = o_norm @ o_output_merge @ param.data
                    print_verbose(verbose, f"\t{module_name}.o_proj.{para_name} {order} Done.")

                # ---- V/O additional row-level merge (when new_head_dim < orig_head_dim) ----
                if new_head_dim < orig_head_dim:
                    v_module = model.get_submodule(f'{module_name}.v_proj')
                    vo_row_merges = []
                    cur_num_heads_for_vo = new_num_kv_heads if is_gqa else new_num_heads
                    
                    for para_name, param in v_module.named_parameters():
                        if para_name == 'weight':
                            w_before = param.data.shape
                            # param.data is now (new_num_kv_heads * orig_head_dim, hidden) for GQA
                            w = param.data.reshape(cur_num_heads_for_vo, orig_head_dim, module.hidden_size)
                            merged_heads = []
                            for h in range(cur_num_heads_for_vo):
                                # Use WeightClustering on the head-merged V rows (orig_head_dim rows)
                                # Feature matrix: (orig_head_dim, hidden_size) — cluster rows by similarity
                                w_h_fp32 = w[h].float()  # (orig_head_dim, hidden_size)
                                merger_vo = WeightClustering(
                                    n_clusters=new_head_dim,
                                    n_features=orig_head_dim,
                                    device=device,
                                    normalize=False,
                                    use_kmeans=False,
                                )
                                row_merge, _ = merger_vo(w_h_fp32)  # (new_head_dim, orig_head_dim)
                                row_merge = row_merge.to(w.dtype).to(device)
                                del merger_vo
                                vo_row_merges.append(row_merge)
                                norm_d = torch.diag(1.0 / torch.diag(row_merge @ row_merge.T))
                                merged_heads.append((norm_d @ row_merge @ w[h]).contiguous())
                            param.data = torch.stack(merged_heads).reshape(
                                cur_num_heads_for_vo * new_head_dim, module.hidden_size).contiguous()
                            _logger.debug(f"  [v_proj row] weight: {w_before} -> {param.data.shape}")
                        elif para_name == 'bias':
                            # bias shape: (cur_num_heads_for_vo * orig_head_dim,)
                            # apply same row_merge per head (vo_row_merges built during weight pass)
                            b = param.data.reshape(cur_num_heads_for_vo, orig_head_dim)
                            merged_bias = []
                            for h in range(cur_num_heads_for_vo):
                                norm_d = torch.diag(1.0 / torch.diag(vo_row_merges[h] @ vo_row_merges[h].T))
                                merged_bias.append((norm_d @ vo_row_merges[h] @ b[h]).contiguous())
                            param.data = torch.stack(merged_bias).reshape(cur_num_heads_for_vo * new_head_dim).contiguous()
                            _logger.debug(f"  [v_proj row] bias: {b.shape} -> {param.data.shape}")

                    o_module_sub2 = model.get_submodule(f'{module_name}.o_proj')
                    for para_name, param in o_module_sub2.named_parameters():
                        if para_name == 'weight':
                            w_before = param.data.shape
                            # param.data is now (hidden, new_num_q_heads * orig_head_dim) for GQA
                            w = param.data.permute(1, 0).reshape(
                                new_num_q_heads if is_gqa else new_num_heads, orig_head_dim, module.hidden_size)
                            vo_merged = []
                            
                            if is_gqa:
                                # GQA: each KV head's row_merge applies to g consecutive Q heads
                                for kv_h in range(cur_num_heads_for_vo):
                                    for gi in range(g):
                                        q_h = kv_h * g + gi
                                        vo_merged.append((vo_row_merges[kv_h] @ w[q_h]).contiguous())
                            else:
                                # MHA: one-to-one
                                for h in range(new_num_heads):
                                    vo_merged.append((vo_row_merges[h] @ w[h]).contiguous())
                            
                            param.data = torch.stack(vo_merged).reshape(
                                (new_num_q_heads if is_gqa else new_num_heads) * new_head_dim, module.hidden_size).permute(1, 0).contiguous()
                            _logger.debug(f"  [o_proj row] weight: {w_before} -> {param.data.shape}")

                if is_gqa:
                    module.num_heads = new_num_q_heads
                    module.num_key_value_heads = new_num_kv_heads
                else:
                    module.num_heads = new_num_heads
                    module.num_key_value_heads = new_num_heads
                module.head_dim = new_head_dim

                # Release vo_row_merges — no longer needed
                del vo_row_merges

                # Only patch forward when V head_dim differs from Q/K head_dim
                if new_head_dim != orig_head_dim:
                    _patch_attention_forward_for_mixed_mode(module, orig_head_dim, new_head_dim, 
                                                           new_num_q_heads if is_gqa else new_num_heads)
                # else: standard LlamaSdpaAttention.forward works fine since head_dim unchanged

                if is_gqa:
                    _logger.info(
                        f"  qkvo_split GQA done. Q: {num_q_heads}h x {orig_head_dim}d -> {new_num_q_heads}h x {orig_head_dim}d, "
                        f"K/V: {num_kv_heads}h x {orig_head_dim}d -> {new_num_kv_heads}h x {new_head_dim}d\n"
                        f"{'*'*60}"
                    )
                else:
                    _logger.info(
                        f"  qkvo_split done. Q/K: {num_heads}h x {orig_head_dim}d -> {new_num_heads}h x {orig_head_dim}d, "
                        f"V/O: -> {new_num_heads}h x {new_head_dim}d\n"
                        f"{'*'*60}"
                    )

                module._mixed_clustered = True

                del qkv_output_merge, qkv_norm, o_output_merge
                torch.cuda.empty_cache()

                print(f"merge {module_name}'s next module's input weight")
                for next_module_name, value in model_graph.items():
                    if value['pre'] == module_name:
                        next_module = model.get_submodule(next_module_name)
                        cluster_module(model, next_module, model_graph, next_module_name, order='input', device=device,
                                       verbose=verbose)

                print(f"merge {module_name}'s next module's input weight")
                for next_module_name, value in model_graph.items():
                    if value['pre'] == module_name:
                        next_module = model.get_submodule(next_module_name)
                        cluster_module(model, next_module, model_graph, next_module_name, order='input', device=device,
                                       verbose=verbose)

            elif attention_fold_mode == 'row':
                # ---- row mode: reduce head_dim at RoPE pair level ----
                # merge_list[h]: (new_num_pairs, num_pairs) — merges RoPE frequency pairs
                # new_head_dim = new_num_pairs * 2, preserving (2i, 2i+1) pairing
                merge_list = model_graph[qkv_submodule_name]['merge']
                assert isinstance(merge_list, list), \
                    f"Expected list of per-head merge matrices for row mode, got {type(merge_list)}"
                num_heads = module.num_heads
                assert len(merge_list) == num_heads, \
                    f"merge_list length {len(merge_list)} != num_heads {num_heads}"

                num_pairs = module.head_dim // 2
                new_num_pairs = merge_list[0].shape[0]
                orig_head_dim = module.head_dim
                new_head_dim = new_num_pairs * 2

                _logger.info(
                    f"\n{'*'*60}\n"
                    f"[Row-mode Merge] Layer: {module_name}\n"
                    f"  num_heads={num_heads}, head_dim: {orig_head_dim} -> {new_head_dim} "
                    f"(pairs: {num_pairs} -> {new_num_pairs})"
                )

                merge_tensors = [m.to(torch.float16).to(device) for m in merge_list]
                norm_diags = [torch.diag(1.0 / torch.diag(m @ m.T)) for m in merge_tensors]

                def merge_pairs_output(w_flat, nh, np_, hidden):
                    """Output-side: w_flat (nh*np_*2, hidden) -> (nh*new_num_pairs*2, hidden)"""
                    w = w_flat.reshape(nh, np_, 2, hidden)
                    merged_heads = []
                    for h in range(nh):
                        w_h = w[h].reshape(np_, 2 * hidden)
                        merged_h = norm_diags[h] @ merge_tensors[h] @ w_h  # (new_np, 2*hidden)
                        merged_heads.append(merged_h.reshape(new_num_pairs, 2, hidden))
                    return torch.stack(merged_heads).reshape(nh * new_num_pairs * 2, hidden).contiguous()

                def merge_pairs_input(w_flat, nh, np_, hidden):
                    """Input-side (no norm): w_flat (nh*np_*2, hidden) -> (nh*new_num_pairs*2, hidden)"""
                    w = w_flat.reshape(nh, np_, 2, hidden)
                    merged_heads = []
                    for h in range(nh):
                        w_h = w[h].reshape(np_, 2 * hidden)
                        merged_h = merge_tensors[h] @ w_h
                        merged_heads.append(merged_h.reshape(new_num_pairs, 2, hidden))
                    return torch.stack(merged_heads).reshape(nh * new_num_pairs * 2, hidden).contiguous()

                for sub_module_name in ['q_proj', 'k_proj', 'v_proj']:
                    sub_module = model.get_submodule(f'{module_name}.{sub_module_name}')
                    for para_name, param in sub_module.named_parameters():
                        if para_name == 'weight':
                            w_before = param.data.shape
                            param.data = merge_pairs_output(param.data, num_heads, num_pairs, module.hidden_size)
                            _logger.debug(f"  [{sub_module_name}] weight: {w_before} -> {param.data.shape}")
                        print_verbose(verbose, f"\t{module_name}.{sub_module_name}.{para_name} row {order} Done.")

                o_module = model.get_submodule(f'{module_name}.o_proj')
                for para_name, param in o_module.named_parameters():
                    if para_name == 'weight':
                        w_before = param.data.shape
                        w_t = param.data.permute(1, 0)
                        merged_t = merge_pairs_input(w_t, num_heads, num_pairs, module.hidden_size)
                        param.data = merged_t.permute(1, 0).contiguous()
                        _logger.debug(f"  [o_proj] weight: {w_before} -> {param.data.shape}")
                    print_verbose(verbose, f"\t{module_name}.o_proj.{para_name} row {order} Done.")

                module.head_dim = new_head_dim
                _rebuild_layer_rope(module, orig_head_dim, new_head_dim, device)

                _logger.info(
                    f"  Q/K/V/O merged at pair level, head_dim: {orig_head_dim} -> {new_head_dim}, RoPE rebuilt\n"
                    f"{'*'*60}"
                )

                del merge_tensors, norm_diags
                torch.cuda.empty_cache()

                print(f"merge {module_name}'s next module's input weight")
                for next_module_name, value in model_graph.items():
                    if value['pre'] == module_name:
                        next_module = model.get_submodule(next_module_name)
                        cluster_module(model, next_module, model_graph, next_module_name, order='input', device=device,
                                       verbose=verbose)
            else:
                raise ValueError(f"Unknown attention_fold_mode: '{attention_fold_mode}'. Must be 'head', 'row', 'mixed', or 'qkvo_split'.")

        elif order == 'input':
            for sub_module_name in ['q_proj', 'k_proj', 'v_proj']:
                num_heads = module.num_heads if sub_module_name == 'q_proj' else module.num_key_value_heads
                for param_name, param in module.named_parameters():
                    if param_name == 'weight':
                        # qkv's input
                        pre_module_name = model_graph[qkv_submodule_name]['pre']
                        pre_merge = model_graph[pre_module_name]['merge']
                        pre_num_channels = model_graph[pre_module_name]['num_channels']
                        if param.size()[1] != pre_num_channels:
                            print_verbose(verbose,
                                          f"Find mismatch between {qkv_submodule_name}'s input channel number {param.size()[1]} and it's pre module {pre_module_name}'s output channel number {pre_num_channels}")
                            ratio = int(param.size()[1] / pre_num_channels)
                            new_merge = None
                            raise NotImplementedError("Not implemented: scale_up_merge")
                        else:
                            reshaped_data = param.data.permute(1, 0)
                            shape = reshaped_data.shape
                            merged = pre_merge @ reshaped_data.reshape(shape[0], -1)
                            merged = merged.reshape(pre_merge.shape[0], *shape[1:])
                            param.data = merged.permute(1, 0)
                    print_verbose(verbose, f"\t{module_name}.{param_name} {order} Done.")
        else:
            raise ValueError(f"Invalid order. Must be 'input' or 'output'.")


def cluster_llama_mlp(model, model_graph, module_name, order: str, device, verbose=True):
    #  name in config
    gateup_submodule_name = module_name + '_gateup'
    down_submodule_name = module_name + '_down'
    # name in model defination
    gate_layer_name = module_name + '.gate_proj'
    up_layer_name = module_name + '.up_proj'
    down_layer_name = module_name + '.down_proj'
    if not model_graph[gateup_submodule_name]['do_folding']:
        print_verbose(verbose, f"Skip {module_name}")
        return
    print_verbose(verbose, f"Try to cluster {module_name} {order}")
    with torch.no_grad():
        mlp_module = model.get_submodule(module_name)
        hidden_size = mlp_module.hidden_size
        intermediate_size = mlp_module.intermediate_size
        gate_module = model.get_submodule(gate_layer_name)  # weight shape: [intermediate_size, hidden_size]
        up_module = model.get_submodule(up_layer_name)  # weight shape: [intermediate_size, hidden_size]
        down_module = model.get_submodule(down_layer_name)  # weight shape: [hidden_size, intermediate_size]

        gateup_merge = model_graph[gateup_submodule_name]['merge'].to(torch.float16).to(device)
        down_merge = model_graph[down_submodule_name]['merge'].to(torch.float16).to(device)
        
        if order == 'output':
            # Pre-compute normalization matrices to avoid repeated calculations
            gateup_merge_T = gateup_merge.T
            gateup_norm_diag = torch.diag(1.0 / torch.diag(gateup_merge @ gateup_merge_T))
            down_merge_T = down_merge.T
            down_norm_diag = torch.diag(1.0 / torch.diag(down_merge @ down_merge_T))
            # merge the output of gate and up
            # for module in [gate_module, up_module]:
            for module_name in [gate_layer_name, up_layer_name]:
                module = model.get_submodule(module_name)
                for param_name, param in module.named_parameters():
                    if param_name == 'weight':
                        original_shape = param.data.shape
                        merged = gateup_norm_diag @ gateup_merge @ param.data.reshape(
                            original_shape[0], -1)
                        merged = merged.reshape(gateup_merge.shape[0], *original_shape[1:])
                        param.data = merged
                        # Store merge matrix for SVD repair (scheme 3)
                        setattr(module, '_merge_matrix_weight', gateup_merge.cpu())
                    else:
                        param.data = gateup_norm_diag @ gateup_merge @ param.data
                    print_verbose(verbose, f"\t{module_name}.{param_name} {order} Done.")
            # merge the input and output of down
            module_name = down_layer_name
            for param_name, param in down_module.named_parameters():
                if param_name == 'weight':
                    # down's input
                    reshaped_data = param.data.permute(1, 0)
                    shape = reshaped_data.shape
                    merged = gateup_merge @ reshaped_data.reshape(shape[0], -1)
                    merged = merged.reshape(gateup_merge.shape[0], *shape[1:])
                    param.data = merged.permute(1, 0)
                    # down's output
                    original_shape = param.data.shape
                    merged = down_norm_diag @ down_merge @ param.data.reshape(
                        original_shape[0], -1)
                    merged = merged.reshape(down_merge.shape[0], *original_shape[1:])
                    param.data = merged
                if param_name == 'bias':
                    # down's bias output
                    param.data = down_norm_diag @ down_merge @ param.data
                print_verbose(verbose, f"\t{module_name}.{param_name} {order} Done.")
            
            # 【关键优化】清理 GPU 上的 merge，释放显存
            del gateup_merge, gateup_merge_T, gateup_norm_diag, down_merge, down_merge_T, down_norm_diag
            torch.cuda.empty_cache()
            print(f"merge {module_name}'s next module's input weight")
            for next_module_name, value in model_graph.items():
                if value['pre'] == module_name:
                    next_module = model.get_submodule(next_module_name)
                    cluster_module(model, next_module, model_graph, next_module_name, order='input', device=device,
                                   verbose=verbose)
        elif order == 'input':
            for module in [gate_module, up_module]:
                for param_name, param in module.named_parameters():
                    if param_name == 'weight':
                        pre_module_name = model_graph[gateup_submodule_name]['pre']
                        # 【关键优化】按需加载 pre_merge 到 GPU
                        pre_merge = model_graph[pre_module_name]['merge'].to(torch.float16).to(device)
                        pre_num_channels = model_graph[pre_module_name]['num_channels']
                        if param.size()[1] != pre_num_channels:
                            print_verbose(verbose,
                                          f"Find mismatch between {module_name}'s input channel number {param.size()[1]} and it's pre module {pre_module_name}'s output channel number {pre_num_channels}")
                            raise NotImplementedError(
                                f"Not implemented for pre-inconsistent channel number {order}")  # todo: implement it
                        else:
                            reshaped_data = param.data.permute(1, 0)
                            shape = reshaped_data.shape
                            merged = pre_merge @ reshaped_data.reshape(shape[0], -1)
                            merged = merged.reshape(pre_merge.shape[0], *shape[1:])
                            param.data = merged.permute(1, 0)
                    print_verbose(verbose, f"\t{module_name}.{param_name} {order} Done.")
            
            # 【关键优化】清理 GPU 上的 pre_merge
            del pre_merge
            torch.cuda.empty_cache()
        else:
            raise ValueError(f"Invalid order. Must be 'input' or 'output'.")


def cluster_linear_conv2d(model, model_graph, module_name, order: str, device, verbose=True):
    if not model_graph[module_name]['do_folding']:
        print_verbose(verbose, f"Skip {module_name}")
        return
    print_verbose(verbose, f"Try to merge {module_name} {order}")
    with torch.no_grad():
        module = model.get_submodule(module_name)
        if order == 'output':
            merge = model_graph[module_name]['merge'].to(torch.float32).to(device)
            # Pre-compute the normalization matrix to avoid repeated calculations
            merge_T = merge.T
            norm_diag = torch.diag(1.0 / torch.diag(merge @ merge_T))

            for param_name, param in module.named_parameters():
                if param_name == 'weight':
                    original_shape = param.data.shape
                    merged = norm_diag @ merge @ param.data.reshape(original_shape[0], -1)
                    param.data = merged.reshape(merge.shape[0], *original_shape[1:])
                    print(f"{original_shape} --> {param.data.shape}")
                    # Store merge matrix for SVD repair (scheme 3)
                    setattr(module, '_merge_matrix_weight', merge.cpu())
                if param_name == 'bias':
                    original_shape = param.data.shape
                    param.data = norm_diag @ merge @ param.data
                    print(f"{original_shape} --> {param.data.shape}")
                print_verbose(verbose, f"\t{module_name}.{param_name} output Done.")

            # Clean up temporary variables
            del merge, merge_T, norm_diag
            torch.cuda.empty_cache()

            print(f"merge {module_name}'s next module's input weight")
            for next_module_name, value in model_graph.items():
                if value['pre'] == module_name:
                    next_module = model.get_submodule(next_module_name)
                    cluster_module(model, next_module, model_graph, next_module_name, order='input', device=device,
                                   verbose=verbose)
        elif order == 'input':
            pre_module_name = model_graph[module_name]['pre']
            pre_merge = model_graph[pre_module_name]['merge'].to(torch.float32).to(device)
            pre_num_channels = model_graph[pre_module_name]['num_channels']
            for param_name, param in module.named_parameters():
                if param_name == 'weight':
                    if param.size()[1] != pre_num_channels:
                        # In some cases after maxpooling, flattening, etc, the channel number is not consistent.
                        raise NotImplementedError(
                            f"Not implemented for pre-inconsistent channel number {order}")  # todo: implement it
                    original_shape = param.data.shape
                    if len(param.data.shape) == 2:
                        reshaped_data = param.data.permute(1, 0)
                    else:
                        reshaped_data = param.data.permute(1, 0, 2, 3)
                    shape = reshaped_data.shape
                    merged = pre_merge @ reshaped_data.reshape(shape[0], -1)
                    merged = merged.reshape(pre_merge.shape[0], *shape[1:])
                    if len(param.data.shape) == 2:
                        merged = merged.permute(1, 0)
                    else:
                        merged = merged.permute(1, 0, 2, 3)
                    param.data = merged
                    print(f"{original_shape} --> {param.data.shape}")

            # Clean up temporary variables
            del pre_merge
            torch.cuda.empty_cache()

            print_verbose(verbose, f"\t{module_name}.{param_name} input Done.")

        else:
            raise ValueError(f"Invalid order. Must be 'input' or 'output'.")


def cluster_batchnorm2d(model, model_graph, module_name, order: str, device, verbose=True):
    if not model_graph[module_name]['do_folding']:
        print_verbose(verbose, f"Skip {module_name}")
        return
    print_verbose(verbose, f"Try to merge {module_name} {order}")
    with torch.no_grad():
        module = model.get_submodule(module_name)
        if order == 'output':
            # 【关键优化】按需加载 merge 到 GPU
            merge = model_graph[module_name]['merge'].to(torch.float32).to(device)
            
            # Pre-compute normalization matrix
            merge_T = merge.T
            norm_diag = torch.diag(1.0 / torch.diag(merge @ merge_T))

            for param_name, param in module.named_parameters():
                if param_name == 'weight':
                    original_shape = param.data.shape
                    merged = norm_diag @ merge @ param.data.reshape(
                        original_shape[0], -1)
                    merged = merged.reshape(merge.shape[0], *original_shape[1:])
                    param.data = merged
                if param_name == 'bias':
                    param.data = norm_diag @ merge @ param.data
                print_verbose(verbose, f"\t{module_name}.{param_name} output Done.")
            running_mean = module.running_mean
            running_var = module.running_var

            inv_stds = 1.0 / torch.sqrt(running_var)
            new_inv_stds = norm_diag @ merge @ inv_stds
            new_running_var = torch.square(1.0 / (new_inv_stds))

            new_running_mean = running_mean * inv_stds
            new_running_mean = norm_diag @ merge @ new_running_mean
            new_running_mean = new_running_mean * torch.sqrt(new_running_var)

            module.running_mean = new_running_mean
            module.running_var = new_running_var
            
            # 【关键优化】清理 GPU 上的 merge
            del merge, merge_T, norm_diag
            torch.cuda.empty_cache()
            print(f"merge {module_name}'s next module's input weight")
            for next_module_name, value in model_graph.items():
                if value['pre'] == module_name:
                    next_module = model.get_submodule(next_module_name)
                    cluster_module(model, next_module, model_graph, next_module_name, order='input', device=device,
                                   verbose=verbose)
        elif order == 'input':
            print_verbose(verbose, f"Skip {module_name} {order}")
            return
        else:
            raise ValueError(f"Invalid order. Must be 'input' or 'output'.")


def cluster_llama_rms_norm(model, model_graph, module_name, order: str, device, verbose=True):
    if not model_graph[module_name]['do_folding']:
        print_verbose(verbose, f"Skip {module_name}")
        return
    print_verbose(verbose, f"Try to merge {module_name}'s weight {order}")
    with torch.no_grad():
        original_module = model.get_submodule(module_name)

        if order == 'output':
            # 【关键优化】按需加载 merge 到 GPU
            merge = model_graph[module_name]['merge'].to(torch.float16).to(device)

            # --- 1. Get parameters from the original module ---
            orig_size = original_module.weight.shape[0]
            new_size = merge.shape[0]
            eps = original_module.variance_epsilon
            dtype = original_module.weight.dtype
            
            # Pre-compute normalization matrix
            merge_T = merge.T
            norm_diag = torch.diag(1.0 / torch.diag(merge @ merge_T))

            # --- 2. Create the new replacement module ---
            # Using RepairLlamaRMSNorm which is already defined in this file.
            new_module = RepairLlamaRMSNorm(
                hidden_size=new_size,
                orig_size=orig_size,
                eps=eps
            ).to(device).to(dtype)

            # --- 3. Calculate and transfer the merged weight to the new module ---
            original_weight = original_module.weight.data.to(device)
            merged_weight = norm_diag @ merge @ original_weight
            new_module.weight.data.copy_(merged_weight)
            print_verbose(verbose,
                          f"\tCalculated new weight for {module_name}. Shape: {original_weight.shape} -> {new_module.weight.shape}")

            # --- 4. Safely replace the module in the model ---
            _replace_module(model, module_name, new_module)
            print_verbose(verbose, f"\tReplaced {module_name} with {new_module.__class__.__name__}.")
            
            # 【关键优化】清理 GPU 上的 merge
            del merge, merge_T, norm_diag, original_weight, merged_weight
            torch.cuda.empty_cache()

            # --- 5. (Crucial) Propagate the change to the next module ---
            print_verbose(verbose, f"Propagating changes from {module_name} to its successors.")
            for next_module_name, value in model_graph.items():
                if value.get('pre') == module_name:
                    next_module = model.get_submodule(next_module_name)
                    cluster_module(model, next_module, model_graph, next_module_name, order='input', device=device,
                                   verbose=verbose)

        elif order == 'input':
            print_verbose(verbose, f"Skip {module_name} {order} (RMSNorm input is not permuted)")
            return
        else:
            raise ValueError(f"Invalid order. Must be 'input' or 'output'.")


def cluster_llama_rotary_embedding(model, model_graph, module_name, order: str, device, verbose=True):
    if not model_graph[module_name]['do_folding']:
        print_verbose(verbose, f"Skip {module_name}")
        return
    # LlamaRotaryEmbedding has only one buffer: inv_freq[head_dim//2], 64
    # LlamaAttention's RotaryEmbedding will be removed v4.46 (RoPE is computed in the model, not in the decoder layers)
    # LlamaModel's rotary_emb is only applied after embedding layer, so we don't need to permute it.
    return


def cluster_layernorm2d(model, model_graph, module_name, order: str, device, verbose=True):
    if not model_graph[module_name]['do_folding']:
        print_verbose(verbose, f"Skip {module_name}")
        return
    print_verbose(verbose, f"Try to merge {module_name}'s weight {order}")
    with torch.no_grad():
        original_module = model.get_submodule(module_name)

        if order == 'output':
            # 【关键优化】按需加载 merge 到 GPU
            merge = model_graph[module_name]['merge'].to(torch.float32).to(device)

            if not isinstance(original_module, LayerNorm2d):
                raise TypeError(f"Module {module_name} is not an instance of LayerNorm2d, but {type(original_module)}")

            orig_num_channels = original_module.num_channels
            new_num_channels = merge.shape[0]
            eps = original_module.eps
            affine = original_module.affine
            dtype = original_module.gamma.dtype if affine else torch.float32
            
            # Pre-compute normalization matrix
            merge_T = merge.T
            norm_diag = torch.diag(1.0 / torch.diag(merge @ merge_T))

            new_module = RepairLayerNorm2d(
                num_channels=new_num_channels,
                orig_num_channels=orig_num_channels,
                eps=eps,
                affine=affine
            ).to(device).to(dtype)

            if affine:
                original_gamma = original_module.gamma.data.to(device).squeeze()
                merged_gamma = norm_diag @ merge @ original_gamma
                new_module.gamma.data.copy_(merged_gamma.view(1, new_num_channels, 1, 1))

                original_beta = original_module.beta.data.to(device).squeeze()
                merged_beta = norm_diag @ merge @ original_beta
                new_module.beta.data.copy_(merged_beta.view(1, new_num_channels, 1, 1))

                print_verbose(verbose,
                              f"\tCalculated new gamma/beta for {module_name}. Shape: {original_gamma.shape} -> {new_module.gamma.shape[1]}")

            _replace_module(model, module_name, new_module)
            print_verbose(verbose, f"\tReplaced {module_name} with {new_module.__class__.__name__}.")
            
            # 【关键优化】清理 GPU 上的 merge
            del merge, merge_T, norm_diag, original_gamma, merged_gamma, original_beta, merged_beta
            torch.cuda.empty_cache()

            print_verbose(verbose, f"Propagating changes from {module_name} to its successors.")
            for next_module_name, value in model_graph.items():
                if value.get('pre') == module_name:
                    next_module = model.get_submodule(next_module_name)
                    cluster_module(model, next_module, model_graph, next_module_name, order='input', device=device,
                                   verbose=verbose)

        elif order == 'input':
            print_verbose(verbose, f"Skip {module_name} {order} (LayerNorm2d input is not permuted directly)")
            return
        else:
            raise ValueError(f"Invalid order. Must be 'input' or 'output'.")


def cluster_module(model, module, model_graph, module_name, order: str, device, verbose=True):
    if isinstance(module, _AttentionTypes):
        cluster_llama_attention(model, model_graph, module_name, order=order, device=device, verbose=verbose)
    elif isinstance(module, _MLPTypes):
        cluster_llama_mlp(model, model_graph, module_name, order=order, device=device, verbose=verbose)
    elif isinstance(module, (nn.Linear, nn.Conv2d)):
        cluster_linear_conv2d(model, model_graph, module_name, order=order, device=device, verbose=verbose)
    elif isinstance(module, nn.BatchNorm2d) or isinstance(module, nn.BatchNorm1d):
        order = "output"  # normally, we permute the output of batchnorm
        pre_name = model_graph[module_name]['pre']
        model_graph[module_name]['merge'] = model_graph[pre_name]['merge']
        cluster_batchnorm2d(model, model_graph, module_name, order=order, device=device, verbose=verbose)
    elif isinstance(module, LayerNorm2d):
        order = "output"  # normally, we permute the output of layernorm
        pre_name = model_graph[module_name]['pre']
        model_graph[module_name]['merge'] = model_graph[pre_name]['merge']
        cluster_layernorm2d(model, model_graph, module_name, order=order, device=device, verbose=verbose)
    elif isinstance(module, _RMSNormTypes):
        order = "output"  # normally, we permute the output of rmsnorm
        pre_name = model_graph[module_name]['pre']
        model_graph[module_name]['merge'] = model_graph[pre_name]['merge']
        cluster_llama_rms_norm(model, model_graph, module_name, order=order, device=device, verbose=verbose)
    elif isinstance(module, _RotaryTypes):
        cluster_llama_rotary_embedding(model, model_graph, module_name, order=order, device=device, verbose=verbose)
    else:
        # print(f"Skip {module_name} {order}")
        return


def _rebuild_layer_rope(module: LlamaAttention, orig_head_dim: int, new_head_dim: int, device):
    """
    Install a forward_pre_hook that slices the globally-computed cos/sin
    to new_head_dim. This is the simplest correct approach: the global rotary_emb
    generates cos/sin of orig_head_dim, we just take the first new_head_dim elements.
    """
    def rope_hook(mod, args, kwargs):
        if 'position_embeddings' in kwargs and kwargs['position_embeddings'] is not None:
            cos, sin = kwargs['position_embeddings']
            kwargs['position_embeddings'] = (cos[..., :new_head_dim], sin[..., :new_head_dim])
        return args, kwargs

    module.register_forward_pre_hook(rope_hook, with_kwargs=True)
    _logger.info(f"[RoPE] Slicing cos/sin to head_dim={new_head_dim} (was {orig_head_dim})")


def _patch_attention_forward_for_mixed_mode(module: LlamaAttention, qk_head_dim: int,
                                             vo_head_dim: int, new_num_heads: int):
    """
    Set attributes on the attention module so that the modified LlamaSdpaAttention.forward
    (in local transformers copy) uses the correct head_dim for Q/K vs V.
    For GQA, new_num_heads is num_q_heads; num_key_value_heads is already updated on module.
    """
    module._qkvo_qk_head_dim = qk_head_dim
    module._qkvo_vo_head_dim = vo_head_dim
    module._qkvo_new_num_heads = new_num_heads          # Q heads
    module._qkvo_new_num_kv_heads = module.num_key_value_heads  # KV heads (already updated)
    _logger.info(f"[qkvo_split] attrs set: Q/K head_dim={qk_head_dim}, V head_dim={vo_head_dim}, num_heads={new_num_heads}, num_kv_heads={module.num_key_value_heads}")


def _patch_attention_forward_for_vo_row_mode(module: LlamaAttention, qk_head_dim: int, vo_head_dim: int):
    """
    Patch forward for V/O-only row mode: Q/K use qk_head_dim (original, RoPE intact),
    V uses vo_head_dim (compressed). No cos/sin slicing needed since Q/K are unchanged.
    """
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv
    import math as _math

    def pre_hook(mod, args, kwargs):
        # position_embeddings are for Q/K which keep original head_dim — no slicing needed
        return args, kwargs

    # The key change: LlamaSdpaAttention.forward uses self.head_dim for all of Q/K/V view().
    # We need to override forward so Q/K view uses qk_head_dim and V view uses vo_head_dim.
    # We do this by patching the module's __class__ with a custom forward.

    _qk = qk_head_dim
    _vo = vo_head_dim

    class VORowModeAttention(module.__class__):
        _qk_head_dim: int = _qk
        _vo_head_dim: int = _vo

        def forward(
            self,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            cache_position=None,
            position_embeddings=None,
            **kwargs,
        ):
            bsz, q_len, _ = hidden_states.size()
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

            # Q/K use original head_dim (RoPE-compatible)
            query_states = query_states.view(bsz, q_len, self.num_heads, self._qk_head_dim).transpose(1, 2)
            key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self._qk_head_dim).transpose(1, 2)
            # V uses compressed head_dim
            value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self._vo_head_dim).transpose(1, 2)

            if position_embeddings is None:
                cos, sin = self.rotary_emb(value_states, position_ids)
            else:
                cos, sin = position_embeddings
            # cos/sin are based on original head_dim — Q/K head_dim matches, no slicing needed
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            if past_key_value is not None:
                cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
                key_states, value_states = past_key_value.update(
                    key_states, value_states, self.layer_idx, cache_kwargs
                )

            key_states = repeat_kv(key_states, self.num_key_value_groups)
            value_states = repeat_kv(value_states, self.num_key_value_groups)

            # attn_weights: (bsz, heads, q_len, k_len) — uses Q/K head_dim for scaling
            attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / _math.sqrt(self._qk_head_dim)

            if attention_mask is not None:
                causal_mask = attention_mask[:, :, :, :key_states.shape[-2]]
                attn_weights = attn_weights + causal_mask

            attn_weights = torch.nn.functional.softmax(
                attn_weights, dim=-1, dtype=torch.float32
            ).to(query_states.dtype)
            attn_weights = torch.nn.functional.dropout(
                attn_weights, p=self.attention_dropout, training=self.training
            )
            # attn_output: (bsz, heads, q_len, vo_head_dim)
            attn_output = torch.matmul(attn_weights, value_states)

            attn_output = attn_output.transpose(1, 2).contiguous()
            attn_output = attn_output.reshape(bsz, q_len, -1)  # (bsz, q_len, num_heads * vo_head_dim)
            attn_output = self.o_proj(attn_output)

            if not output_attentions:
                attn_weights = None
            return attn_output, attn_weights, past_key_value

    module.__class__ = VORowModeAttention
    _logger.info(f"[VORowMode] Patched {module.__class__.__name__}: qk_head_dim={_qk}, vo_head_dim={_vo}")


def _patch_attention_forward_for_row_mode(module: LlamaAttention, new_head_dim: int):
    """
    Patch the attention module to slice cos/sin to new_head_dim before RoPE.
    Handles both the position_embeddings kwarg path and the internal rotary_emb path
    by wrapping the module's rotary_emb with a slicing wrapper.
    """
    # Wrap rotary_emb so its output is always sliced to new_head_dim.
    # This covers the case where position_embeddings=None and the module calls
    # self.rotary_emb internally, as well as the case where position_embeddings
    # is passed externally (handled by the pre_hook below).
    if hasattr(module, 'rotary_emb') and module.rotary_emb is not None:
        original_rotary_emb = module.rotary_emb

        class SlicedRotaryEmb(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._orig = original_rotary_emb
                self._head_dim = new_head_dim

            def forward(self, x, position_ids):
                cos, sin = self._orig(x, position_ids)
                return cos[..., :self._head_dim], sin[..., :self._head_dim]

        module.rotary_emb = SlicedRotaryEmb()

    # Also handle the position_embeddings kwarg path (passed from LlamaModel)
    def pre_hook(mod, args, kwargs):
        if 'position_embeddings' in kwargs and kwargs['position_embeddings'] is not None:
            cos, sin = kwargs['position_embeddings']
            kwargs['position_embeddings'] = (cos[..., :new_head_dim], sin[..., :new_head_dim])
            return args, kwargs
        args = list(args)
        if len(args) >= 8 and args[7] is not None:
            cos, sin = args[7]
            args[7] = (cos[..., :new_head_dim], sin[..., :new_head_dim])
        return tuple(args), kwargs

    print_verbose(True, f"[row mode] Registered RoPE slice hook for head_dim={new_head_dim} on {module.__class__.__name__}")
    module.register_forward_pre_hook(pre_hook, with_kwargs=True)


def rebuild_rotary_emb_if_needed(model, model_graph, verbose=True):
    """
    After row-mode attention folding, LlamaModel.rotary_emb must be rebuilt with the new head_dim,
    because cos/sin are computed once in LlamaModel.forward and shared across all decoder layers.
    This function detects whether any attention layer used row mode and, if so, rebuilds rotary_emb.
    """
    # Find any attention layer that used row mode to get the new head_dim
    new_head_dim = None
    for module_name, module in model.named_modules():
        if isinstance(module, _AttentionTypes):
            qkv_key = f"{module_name}_qkv"
            if qkv_key in model_graph:
                mode = model_graph[qkv_key].get('attention_fold_mode', 'head')
                if mode in ('row', 'mixed', 'qkvo_split'):
                    new_head_dim = module.head_dim  # already updated
                    break

    if new_head_dim is None:
        return  # no row mode used, nothing to do

    # Do NOT rebuild the global rotary_emb here.
    # Each compressed layer handles its own cos/sin slicing via _patch_attention_forward_for_row_mode.
    print_verbose(verbose, f"[rebuild_rotary_emb_if_needed] row mode detected, head_dim={new_head_dim}. "
                           f"Global rotary_emb NOT rebuilt (per-layer hook handles slicing).")


# ============================================================
# Post-merge repair interface
# Each repair strategy is a callable: repair_fn(model, model_graph, device, verbose)
# Register new strategies in POST_MERGE_REPAIRS list.
# ============================================================

def repair_energy_preserving(model, model_graph, device, verbose=True):
    """
    Scheme 1: Energy-preserving normalization.

    After clustering, the Frobenius norm of each merged weight matrix may differ
    from the original. This repair rescales each merged weight matrix so that its
    Frobenius norm matches the original, compensating for energy loss introduced
    by the averaging operation in the merge.

    For a weight W_orig and its merged version W_merged:
        scale = ||W_orig||_F / ||W_merged||_F
        W_merged_repaired = W_merged * scale

    Applied to all nn.Linear/nn.Conv2d submodules that were part of a folded layer.
    Data-free: only requires the original Frobenius norms stored before merging.
    """
    _logger.info("[Repair-1] Energy-preserving normalization: rescaling merged weights.")
    repaired = 0
    for module_name, module in model.named_modules():
        if not isinstance(module, (nn.Linear, nn.Conv2d)):
            continue
        for param_name, param in module.named_parameters(recurse=False):
            orig_norm = getattr(module, f"_orig_frob_{param_name}", None)
            if orig_norm is None:
                continue
            current_norm = param.data.float().norm(p='fro').item()
            if current_norm > 1e-8 and orig_norm > 1e-8:
                scale = orig_norm / current_norm
                param.data.mul_(scale)
                _logger.debug(f"  [{module_name}.{param_name}] scale={scale:.4f} "
                               f"(orig_norm={orig_norm:.4f}, current_norm={current_norm:.4f})")
                repaired += 1
    _logger.info(f"[Repair-1] Applied to {repaired} parameter tensors.")


def _store_original_frobenius_norms(model, model_graph):
    """
    Call this BEFORE clustering to store:
    - Frobenius norm of each weight (for repair scheme 1)
    - Per-row L2 norms of each weight (for repair scheme 2: RMSNorm adjustment)
    - Original weight copy (for repair scheme 3: SVD error compensation)
    Stores on each individual nn.Linear/nn.Conv2d submodule.
    """
    stored = 0
    for module_name, module in model.named_modules():
        if not isinstance(module, (nn.Linear, nn.Conv2d)):
            continue
        parts = module_name.rsplit('.', 1)
        parent_name = parts[0] if len(parts) > 1 else ''
        grandparent_name = parent_name.rsplit('.', 1)[0] if '.' in parent_name else ''

        is_folded = False
        for candidate in [parent_name, grandparent_name]:
            if not candidate:
                continue
            for suffix in ['', '_qkv', '_gateup', '_down']:
                key = candidate + suffix
                if key in model_graph and model_graph[key].get('do_folding', False):
                    is_folded = True
                    break
            if is_folded:
                break

        if not is_folded:
            continue

        for param_name, param in module.named_parameters(recurse=False):
            w = param.data.float()
            # Frobenius norm (scheme 1 & 5)
            norm = w.norm(p='fro').item()
            setattr(module, f"_orig_frob_{param_name}", norm)
            # Original row count (scheme 5: per-row energy compensation)
            if w.dim() >= 2:
                setattr(module, f"_orig_num_rows_{param_name}", w.shape[0])
            # Per-row L2 norms (scheme 2)
            if w.dim() >= 2:
                row_norms = w.reshape(w.shape[0], -1).norm(dim=1)
                setattr(module, f"_orig_row_norms_{param_name}", row_norms.cpu())
            # Original weight copy (scheme 3) — stored on CPU to save GPU memory
            setattr(module, f"_orig_weight_{param_name}", w.cpu())
            stored += 1

    _logger.info(f"[Repair] Stored original norms for {stored} parameter tensors.")


def repair_rms_norm_scale(model, model_graph, device, verbose=True):
    """
    Scheme 2: RMSNorm weight adjustment.

    After clustering, the per-channel output magnitude of each merged linear layer
    changes. The subsequent RMSNorm can compensate by adjusting its weight parameter.

    For each output channel i of a merged weight W:
        scale[i] = ||W_orig[i, :]||_2 / ||W_merged[i, :]||_2

    The RMSNorm weight following this layer is multiplied by scale[i] per channel,
    so that the normalized output magnitude is preserved.

    This is data-free and operates purely on weight statistics.
    """
    _logger.info("[Repair-2] RMSNorm weight adjustment: compensating per-channel magnitude changes.")
    repaired = 0
    skipped_mismatch = 0

    # Verify stored norms exist
    modules_with_norms = [(mn, mm) for mn, mm in model.named_modules()
                          if isinstance(mm, nn.Linear) and hasattr(mm, '_orig_row_norms_weight')]
    _logger.info(f"[Repair-2] Found {len(modules_with_norms)} linear modules with stored row norms.")
    if modules_with_norms:
        mn0, mm0 = modules_with_norms[0]
        _logger.info(f"[Repair-2] Example: {mn0}, orig_rows={mm0._orig_row_norms_weight.shape[0]}, "
                      f"current_rows={mm0.weight.shape[0]}")

    # Build RMSNorm module map once
    rms_norm_modules = {name: mod for name, mod in model.named_modules()
                        if isinstance(mod, LlamaRMSNorm)}

    for module_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue

        orig_row_norms = getattr(module, '_orig_row_norms_weight', None)
        if orig_row_norms is None:
            continue

        w = module.weight.data.float()
        current_row_norms = w.reshape(w.shape[0], -1).norm(dim=1)
        orig_row_norms = orig_row_norms.to(device).float()

        _logger.debug(f"  [{module_name}] orig_rows={orig_row_norms.shape[0]}, "
                       f"current_rows={current_row_norms.shape[0]}")

        if orig_row_norms.shape[0] == current_row_norms.shape[0]:
            # Same shape: this layer was not clustered (or clustering didn't change row count)
            # scale would be ~1, no meaningful repair
            continue

        if orig_row_norms.shape[0] < current_row_norms.shape[0]:
            # orig < current: impossible if stored before clustering, skip
            skipped_mismatch += 1
            continue

        # orig > current: layer was clustered, rows reduced
        # We need to map orig row norms to the merged rows.
        # The merge matrix M maps orig rows to new rows: new_row[j] = sum_i M[j,i] * orig_row[i]
        # The expected norm of new_row[j] after merging is approximately:
        #   ||new_row[j]|| ≈ sqrt(sum_i M[j,i]^2 * ||orig_row[i]||^2) / sqrt(count_i M[j,i]>0)
        # Without the merge matrix, we use a simpler approximation:
        # expected_norm[j] = mean of orig norms (assuming uniform merge)
        # scale[j] = expected_norm[j] / current_norm[j]
        n_orig = orig_row_norms.shape[0]
        n_new = current_row_norms.shape[0]
        ratio = n_orig // n_new  # approximate rows per cluster
        # Reshape orig norms to (n_new, ratio) and take mean per cluster
        if n_orig % n_new == 0:
            expected_norms = orig_row_norms.reshape(n_new, ratio).mean(dim=1)
        else:
            # Fallback: use global mean
            expected_norms = orig_row_norms.mean().expand(n_new)

        # Avoid division by zero
        valid = current_row_norms > 1e-8
        scale = torch.ones_like(current_row_norms)
        scale[valid] = expected_norms.to(device)[valid] / current_row_norms[valid]

        # Find the RMSNorm that follows this linear in the residual stream
        # In LLaMA: o_proj -> residual -> post_attention_layernorm
        #           down_proj -> residual -> next input_layernorm
        # We look for RMSNorm whose 'pre' in model_graph points to the attention/mlp block
        # containing this linear.
        parent = module_name.rsplit('.', 1)[0] if '.' in module_name else ''
        grandparent = parent.rsplit('.', 1)[0] if '.' in parent else ''

        # Find following RMSNorm via model_graph pre-links
        target_rms = None
        for rms_name, rms_module in rms_norm_modules.items():
            if rms_name not in model_graph:
                continue
            pre = model_graph[rms_name].get('pre', '')
            # RMSNorm follows the attention or MLP block
            if pre == grandparent or pre == parent:
                target_rms = (rms_name, rms_module)
                break

        if target_rms is None:
            continue

        rms_name, rms_module = target_rms
        rms_weight = rms_module.weight.data

        # scale has shape (out_features,) = (hidden_size,) for o_proj and down_proj
        # RMSNorm weight has shape (hidden_size,)
        if scale.shape[0] == rms_weight.shape[0]:
            rms_module.weight.data = (rms_weight.float() * scale).to(rms_weight.dtype)
            _logger.debug(f"  [{module_name}] -> [{rms_name}] scale range: "
                           f"[{scale.min():.3f}, {scale.max():.3f}], mean={scale.mean():.3f}")
            repaired += 1

    _logger.info(f"[Repair-2] RMSNorm weight adjustment applied to {repaired} RMSNorm layers "
                  f"(skipped {skipped_mismatch} due to shape mismatch).")


def repair_svd_error_compensation(model, model_graph, device, verbose=True, svd_rank=32):
    """
    Scheme 3: SVD low-rank error compensation.

    After clustering, W_merged ≈ M_norm @ M @ W_orig.
    The residual ΔW = W_orig - M^+ @ W_merged (where M^+ is the right pseudo-inverse of M)
    captures the information lost during clustering.

    We compute SVD(ΔW) and project the top-k rank approximation back:
        W_repaired = W_merged + M_norm @ M @ ΔW_k

    Requires the merge matrix M to be stored on each module as `_merge_matrix_weight`
    (set by the cluster functions after merging).

    Args:
        svd_rank: number of singular values to keep (default 32).
    """
    _logger.info(f"[Repair-3] SVD error compensation: rank={svd_rank}.")
    repaired = 0
    skipped_no_merge = 0

    for module_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue

        orig_weight = getattr(module, '_orig_weight_weight', None)
        merge_matrix = getattr(module, '_merge_matrix_weight', None)

        if orig_weight is None:
            continue
        if merge_matrix is None:
            skipped_no_merge += 1
            continue

        W_orig = orig_weight.to(device).float()       # (n_orig, in)
        W_merged = module.weight.data.float()          # (n_new, in)
        M = merge_matrix.to(device).float()            # (n_new_heads, n_orig_heads) or (n_new, n_orig)

        if W_orig.shape == W_merged.shape:
            continue  # not clustered

        # Only handle output-side compression
        if W_orig.shape[1] != W_merged.shape[1]:
            continue

        n_orig_rows = W_orig.shape[0]
        n_new_rows = W_merged.shape[0]
        in_dim = W_orig.shape[1]

        # M may operate at head level: M shape (n_new_heads, n_orig_heads)
        # while weights are (n_heads * head_dim, in_dim)
        # Detect if M needs to be expanded to row level
        n_orig_heads = M.shape[1]
        n_new_heads = M.shape[0]

        if n_orig_heads != n_orig_rows:
            # M is head-level, weights are flattened: expand M to row level
            head_dim = n_orig_rows // n_orig_heads
            if n_orig_rows % n_orig_heads != 0:
                _logger.debug(f"  [{module_name}] cannot expand M: "
                               f"n_orig_rows={n_orig_rows} not divisible by n_orig_heads={n_orig_heads}")
                continue
            # Verify new side is also consistent
            new_head_dim_check = n_new_rows // n_new_heads
            if n_new_rows != n_new_heads * head_dim:
                # V proj: head_dim also changed, skip (too complex to handle)
                _logger.debug(f"  [{module_name}] new_rows={n_new_rows} != new_heads*head_dim={n_new_heads*head_dim}, skipping")
                continue
            # Expand: M_row[i*head_dim:(i+1)*head_dim, j*head_dim:(j+1)*head_dim] = M[i,j] * I_head_dim
            M_row = torch.zeros(n_new_rows, n_orig_rows, device=device)
            for i in range(n_new_heads):
                for j in range(n_orig_heads):
                    M_row[i*head_dim:(i+1)*head_dim, j*head_dim:(j+1)*head_dim] = M[i, j] * torch.eye(head_dim, device=device)
            M = M_row  # (n_new_rows, n_orig_rows)

        # Compute M^+ = M^T @ (M @ M^T)^{-1}
        MMT = M @ M.T
        try:
            MMT_inv = torch.linalg.inv(MMT)
        except Exception:
            MMT_inv = torch.linalg.pinv(MMT)
        M_pinv = M.T @ MMT_inv  # (n_orig_rows, n_new_rows)

        # Reconstruct W_orig_approx
        W_orig_approx = M_pinv @ W_merged  # (n_orig_rows, in_dim)

        # Residual error
        delta_W = W_orig - W_orig_approx  # (n_orig, in)

        # SVD of delta_W
        try:
            k = min(svd_rank, min(delta_W.shape) - 1)
            U, S, Vh = torch.linalg.svd(delta_W, full_matrices=False)
            delta_W_k = U[:, :k] @ torch.diag(S[:k]) @ Vh[:k, :]  # (n_orig, in)
        except Exception as e:
            _logger.debug(f"  [{module_name}] SVD failed: {e}, skipping")
            continue

        # Project delta_W_k back to merged shape: M_norm @ M @ delta_W_k
        M_norm = torch.diag(1.0 / torch.diag(M @ M.T))
        delta_W_k_merged = M_norm @ M @ delta_W_k  # (n_new_rows, in_dim)

        # Add correction
        module.weight.data = (W_merged + delta_W_k_merged).to(module.weight.dtype)
        _logger.debug(f"  [{module_name}] correction norm={delta_W_k_merged.norm(p='fro').item():.4f}, "
                       f"singular values: {S[:min(5,k)].tolist()}")
        repaired += 1

        del W_orig, W_orig_approx, delta_W, delta_W_k, delta_W_k_merged, M, M_pinv, MMT, MMT_inv
        torch.cuda.empty_cache()

    _logger.info(f"[Repair-3] SVD error compensation applied to {repaired} layers "
                  f"(skipped {skipped_no_merge} without merge matrix).")


def repair_adjacent_layer_scale(model, model_graph, device, verbose=True):
    """
    Scheme 4 (placeholder): Adjacent layer scale equalization.
    Adjusts the scale of adjacent layer weights to compensate for distribution shift.
    Not yet implemented.
    """
    _logger.info("[Repair-4] Adjacent layer scale equalization: NOT YET IMPLEMENTED.")


def repair_output_energy_compensation(model, model_graph, device, verbose=True,
                                      scale_clip=3.0, **kwargs):
    """
    Scheme 5: Output energy compensation for qkvo_split V/O and MLP gate/up clustering.

    After row-level clustering (V/O in qkvo_split) or neuron clustering (MLP gate/up),
    the merged rows have lower per-row L2 norm than the originals (averaging reduces energy).
    This causes the output projection (O_proj / down_proj) to produce systematically
    weaker activations, weakening the residual stream contribution.

    Compensation formula:
        mean_orig_energy = ||W_src_orig||_F^2 / n_orig_rows
        mean_merged_energy = ||W_src_merged||_F^2 / n_merged_rows
        scale = sqrt(mean_orig_energy / mean_merged_energy)

    Applied to: O_proj.weight (source: V_proj stats),
                down_proj.weight (source: gate_proj stats).

    Args:
        scale_clip: max scale value, clips to [1.0, scale_clip] (default 3.0).
    """
    _logger.info(f"[Repair-5] Output energy compensation for O_proj and down_proj. "
                 f"scale_clip={scale_clip}")
    repaired_attn = 0
    repaired_mlp = 0

    for module_name, module in model.named_modules():
        if not isinstance(module, _AttentionTypes):
            continue
        qkv_key = f"{module_name}_qkv"
        if qkv_key not in model_graph:
            continue
        if model_graph[qkv_key].get('attention_fold_mode', 'head') != 'qkvo_split':
            continue

        try:
            v_proj = model.get_submodule(f"{module_name}.v_proj")
            o_proj = model.get_submodule(f"{module_name}.o_proj")
        except AttributeError:
            continue

        orig_frob = getattr(v_proj, '_orig_frob_weight', None)
        orig_rows = getattr(v_proj, '_orig_num_rows_weight', None)
        if orig_frob is None or orig_rows is None:
            _logger.debug(f"  [{module_name}] v_proj missing stored stats, skipping.")
            continue

        current_rows = v_proj.weight.shape[0]
        if current_rows >= orig_rows:
            continue

        current_frob = v_proj.weight.data.float().norm(p='fro').item()
        mean_orig_energy = (orig_frob ** 2) / orig_rows
        mean_merged_energy = (current_frob ** 2) / current_rows
        if mean_merged_energy < 1e-12:
            continue

        scale = float(min(max((mean_orig_energy / mean_merged_energy) ** 0.5, 1.0), scale_clip))
        o_proj.weight.data.mul_(scale)
        _logger.info(f"  [Attn] {module_name}.o_proj scaled by {scale:.4f} "
                     f"(v_proj rows: {orig_rows}->{current_rows}, "
                     f"mean_energy: {mean_orig_energy:.4f}->{mean_merged_energy:.4f})")
        repaired_attn += 1

    for module_name, module in model.named_modules():
        if not isinstance(module, _MLPTypes):
            continue
        gateup_key = f"{module_name}_gateup"
        if gateup_key not in model_graph:
            continue
        if not model_graph[gateup_key].get('do_folding', False):
            continue

        try:
            gate_proj = model.get_submodule(f"{module_name}.gate_proj")
            down_proj = model.get_submodule(f"{module_name}.down_proj")
        except AttributeError:
            continue

        orig_frob = getattr(gate_proj, '_orig_frob_weight', None)
        orig_rows = getattr(gate_proj, '_orig_num_rows_weight', None)
        if orig_frob is None or orig_rows is None:
            _logger.debug(f"  [{module_name}] gate_proj missing stored stats, skipping.")
            continue

        current_rows = gate_proj.weight.shape[0]
        if current_rows >= orig_rows:
            continue

        current_frob = gate_proj.weight.data.float().norm(p='fro').item()
        mean_orig_energy = (orig_frob ** 2) / orig_rows
        mean_merged_energy = (current_frob ** 2) / current_rows
        if mean_merged_energy < 1e-12:
            continue

        scale = float(min(max((mean_orig_energy / mean_merged_energy) ** 0.5, 1.0), scale_clip))
        down_proj.weight.data.mul_(scale)
        _logger.info(f"  [MLP]  {module_name}.down_proj scaled by {scale:.4f} "
                     f"(gate_proj rows: {orig_rows}->{current_rows}, "
                     f"mean_energy: {mean_orig_energy:.4f}->{mean_merged_energy:.4f})")
        repaired_mlp += 1

    _logger.info(f"[Repair-5] Applied to {repaired_attn} O_proj layers and {repaired_mlp} down_proj layers.")



POST_MERGE_REPAIRS = [
    {'name': 'energy_preserving',              'fn': repair_energy_preserving,             'enabled': False},
    {'name': 'rms_norm_scale',                 'fn': repair_rms_norm_scale,                'enabled': False},
    {'name': 'svd_error_compensation',         'fn': repair_svd_error_compensation,        'enabled': False},
    {'name': 'adjacent_layer_scale',           'fn': repair_adjacent_layer_scale,          'enabled': False},
    {'name': 'output_energy_compensation',     'fn': repair_output_energy_compensation,    'enabled': False},
]


def apply_post_merge_repairs(model, model_graph, device, verbose=True, repair_kwargs=None):
    """
    Apply all enabled post-merge repair strategies in order.
    Call this after weight_clustering / weight_clustering_on_the_fly completes.

    Args:
        repair_kwargs: dict of extra kwargs per repair name, e.g.
                       {'svd_error_compensation': {'svd_rank': 16}}
    """
    repair_kwargs = repair_kwargs or {}
    enabled = [r for r in POST_MERGE_REPAIRS if r['enabled']]
    if not enabled:
        print_verbose(verbose, "[PostMergeRepair] No repair strategies enabled.")
        return
    for repair in enabled:
        _logger.info(f"[PostMergeRepair] Applying: {repair['name']}")
        kwargs = repair_kwargs.get(repair['name'], {})
        repair['fn'](model, model_graph, device, verbose=verbose, **kwargs)

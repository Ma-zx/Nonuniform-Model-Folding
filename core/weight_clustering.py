from torch import nn
import torch
import numpy as np
from tqdm import tqdm
import copy
import json
import scipy
import os
import time
import logging
from collections import OrderedDict
from core.utils import is_pool, is_batchnorm, is_avgpool, is_maxpool
from utils import is_consecutive_increasing
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import LlamaRMSNorm, LlamaRotaryEmbedding, LlamaAttention, LlamaMLP
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, Qwen2MLP, Qwen2RMSNorm, Qwen2RotaryEmbedding

# Unified type aliases
_AttentionTypes = (LlamaAttention, Qwen2Attention)
_MLPTypes       = (LlamaMLP, Qwen2MLP)
_RMSNormTypes   = (LlamaRMSNorm, Qwen2RMSNorm)
_RotaryTypes    = (LlamaRotaryEmbedding, Qwen2RotaryEmbedding)

from utils import print_verbose, mix_weights_lerp, mix_weights
from core.weight_clustering_utils import load_model_graph, get_weight_merge, cluster_module, rebuild_rotary_emb_if_needed, _store_original_frobenius_norms, apply_post_merge_repairs

_logger = logging.getLogger('model_folding')


def _to_cpu(merge):
    """Move merge matrix (tensor, list of tensors, or dict of tensors) to CPU for storage."""
    if merge is None:
        return None
    if isinstance(merge, torch.Tensor):
        return merge.cpu()
    if isinstance(merge, list):
        return [m.cpu() if isinstance(m, torch.Tensor) else m for m in merge]
    if isinstance(merge, dict):
        return {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in merge.items()}
    return merge

# from matching.permutation2 import permute_module

__all__ = ['weight_clustering', 'weight_clustering_on_the_fly']


# --------- new version of weight matching ----------------- #

def weight_clustering(model, device='cpu', pairing_rate=1.0, verbose=True, save_path=None, model_config_path=None,
                      isllm=False, llm_recipe=None, repair_kwargs=None, recipe=None, use_raw_weight=False):
    print_verbose(verbose, 20 * "-" + "perform weight clustering" + 20 * "-")
    # model = copy.deepcopy(model).to(device)

    model_graph, final_module_name = load_model_graph(model_config_path, verbose=verbose)
    # MLP recipe 模式：仅在 recipe 非空且 isllm=False 时激活，不影响任何现有代码路径
    use_mlp_recipe = (recipe is not None) and (not isllm)
    if isllm:
        assert model_graph['model.embed_tokens'][
                   'merge'] is not None, f"No merge find in model.embed_tokens. Please check the model_config_path."

    params = model.state_dict()
    no_go_inside_the_module = []

    def not_go_insider(module_name):
        """
        For some modules such as LlamaAttention and LlamaMLP, we will go their submodules separately. 
        Because in LlamaAttention, we need to fuse qkv into one module and o as another module.
        In LlamaMLP, we need to fuse gate and up into one module and down into another module.
        """
        for name in no_go_inside_the_module:
            if name in module_name:
                return True
        return False

    # -------------create parameter_merge_map------------------------------#
    print_verbose(verbose, 20 * "-" + f"compute merge for each module" + 20 * "-")
    for module_name, module in model.named_modules():
        if module_name == '' or not_go_insider(module_name) or isinstance(module,
                                                                          nn.Embedding) or module_name == final_module_name:
            continue
        if module_name not in model_graph:
            if not isinstance(module, _AttentionTypes + _MLPTypes):
                continue

        # For LlamaAttention and LlamaMLP, we need to adjust the module_name
        module_name_ = module_name
        if isinstance(module, _AttentionTypes):
            module_name_ = f"{module_name}_qkv"
        elif isinstance(module, _MLPTypes):
            module_name_ = f"{module_name}_gateup"

        if isllm:
            if module_name in llm_recipe:
                pr = llm_recipe[module_name]['pr']
                if 'pr_vo' in llm_recipe[module_name] and module_name_ in model_graph:
                    model_graph[module_name_]['pr_vo'] = llm_recipe[module_name]['pr_vo']
            else:
                continue
        elif use_mlp_recipe:
            pr = recipe[module_name]['pr'] if module_name in recipe else pairing_rate
        else:
            pr = pairing_rate

        print(f"processing {module_name_} with pr={pr}")
        # assert model_graph['model.embed_tokens']['merge'] is not None, f"No merge find in model.embed_tokens. Please check the model_config_path."

        if is_batchnorm(module) or isinstance(module, _RMSNormTypes) or is_pool(module) or isinstance(module,
                                                                                                     _RotaryTypes) or len(
                list(module.named_parameters())) == 0:
            pre_name = model_graph[module_name]['pre']
            model_graph[module_name]['merge'] = model_graph[pre_name]['merge']
            print_verbose(verbose, f'{module_name} reuses the same merge from {pre_name}. No folding on this layer.')
            continue

        if model_graph[module_name_]['consistent_map'] is not None:
            consistent_module_name = model_graph[module_name_]['consistent_map']
            assert model_graph[consistent_module_name][
                       'merge'] is not None, f"No merge find in {consistent_module_name}. Please check the model_config_path."
            model_graph[module_name_]['merge'] = model_graph[consistent_module_name]['merge']
            print_verbose(verbose,
                          f"To matain consistency in a residual block, we apply {consistent_module_name}'s merge on {module_name_}")
            continue

        if not model_graph[module_name_]['do_folding']:
            continue
        # assert model_graph['model.embed_tokens']['merge'] is not None, f"No merge find in model.embed_tokens. Please check the model_config_path."

        if save_path is not None:
            # pass
            merge_module_path = f'{save_path}/{round(pr, 2)}/{module_name}_merge_mtx.npy'
            if os.path.exists(merge_module_path):
                # if you can find existing merge, directly use it. Otherwise, we will compute it.
                existing_merge = torch.from_numpy(np.load(merge_module_path)).long()
                model_graph[module_name_]['merge'] = existing_merge
                print_verbose(verbose, f"Load existing merge from {merge_module_path} for {module_name_}")
                if isinstance(module, _AttentionTypes):
                    o_submodule_name = f"{module_name}_o"
                    print(o_submodule_name)
                    assert model_graph[o_submodule_name][
                               'consistent_map'] is not None, f"No consistent map find in {o_submodule_name}. Please check the model_config_path."
                    consistent_module_name = model_graph[o_submodule_name]['consistent_map']
                    assert model_graph[consistent_module_name][
                               'merge'] is not None, f"No merge find in {consistent_module_name}. Please check the model_config_path."
                    model_graph[o_submodule_name]['merge'] = model_graph[consistent_module_name]['merge']
                    print_verbose(verbose,
                                  f"To matain consistency in a residual block, we apply {consistent_module_name}'s merge on {o_submodule_name}")
                if isinstance(module, _MLPTypes):
                    down_submodule_name = f"{module_name}_down"
                    print(down_submodule_name)
                    assert model_graph[down_submodule_name][
                               'consistent_map'] is not None, f"No consistent map find in {down_submodule_name}. Please check the model_config_path."
                    consistent_module_name = model_graph[down_submodule_name]['consistent_map']
                    assert model_graph[consistent_module_name][
                               'merge'] is not None, f"No merge find in {consistent_module_name}. Please check the model_config_path."
                    model_graph[down_submodule_name]['merge'] = model_graph[consistent_module_name]['merge']
                    print_verbose(verbose,
                                  f"To matain consistency in a residual block, we apply {consistent_module_name}'s merge on {down_submodule_name}")
                continue
        # -------------------------For each module, compute the merge of the output channel.-----------------------------#
        print_verbose(verbose, f"Compute merge on {module_name_}'s output channel:")
        n = model_graph[module_name_]['num_channels']
        order = "output"
        if isinstance(module, _AttentionTypes):
            merge, inertia = get_weight_merge(module, module_name, model_graph, model, params, order, n=n,
                                              n_folded=round(n * (1 - pr)), device=device, normalize=False,
                                              use_kmeans=False, use_raw_weight=use_raw_weight, verbose=verbose)
            model_graph[module_name_]['merge'] = merge
            no_go_inside_the_module.append(module_name)  # not to go attention.q,k,v,o. We will go qkv and o separately.
            assert model_graph[f"{module_name}_o"][
                       'consistent_map'] is not None, f"No consistent map find in {module_name}_o. Please check the model_config_path."
            consistent_module_name = model_graph[f"{module_name}_o"]['consistent_map']
            model_graph[f"{module_name}_o"]['merge'] = model_graph[consistent_module_name]['merge']
            print_verbose(verbose,
                          f"To matain consistency in a residual block, we apply {consistent_module_name}'s merge on {module_name}_o")

        elif isinstance(module, _MLPTypes):
            no_go_inside_the_module.append(module_name)  # not to go gate and up. We will go gate and up separately.
            merge, inertia = get_weight_merge(module, module_name, model_graph, model, params, order, n=n,
                                              n_folded=round(n * (1 - pr)), device=device, normalize=False,
                                              use_kmeans=False, use_raw_weight=use_raw_weight, verbose=verbose)
            model_graph[module_name_]['merge'] = merge
            assert model_graph[f"{module_name}_down"][
                       'consistent_map'] is not None, f"No consistent map find in {module_name}_down. Please check the model_config_path."
            consistent_module_name = model_graph[f"{module_name}_down"]['consistent_map']
            model_graph[f"{module_name}_down"]['merge'] = model_graph[consistent_module_name]['merge']
            print_verbose(verbose,
                          f"To matain consistency in a residual block, we apply {consistent_module_name}'s merge on {module_name}_down")
        elif isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d):
            merge, inertia = get_weight_merge(module, module_name, model_graph, model, params, order, n=n,
                                              n_folded=round(n * (1 - pr)), device=device, normalize=False,
                                              use_kmeans=False, use_raw_weight=use_raw_weight, verbose=verbose)
            model_graph[module_name_]['merge'] = merge
        else:
            raise ValueError(f"We don't match this type of module: {module_name}")

        if save_path is not None:
            os.makedirs(f'{save_path}/{round(pr, 2)}', exist_ok=True)
            merge_module_path = f'{save_path}/{round(pr, 2)}/{module_name}_merge_mtx.npy'
            inertia_module_path = f'{save_path}/{round(pr, 2)}/{module_name}_merge_inertia.npy'
            print_verbose(verbose, f'Save merge in {merge_module_path}')
            print_verbose(verbose, f'Save inertia in {inertia_module_path}')
            print(f"inertia: {inertia}")
            np.save(merge_module_path, merge.detach().cpu().numpy())
            np.save(inertia_module_path, inertia)

    no_go_inside_the_module = []
    # -------------Another loop to merge the channels------------------------------#
    print_verbose(verbose, 20 * "-" + f"Perform weight clustering and merge the channels" + 20 * "-")
    for module_name, module in model.named_modules():
        if module_name == '' or not_go_insider(module_name) or isinstance(module,
                                                                          nn.Embedding) or module_name == final_module_name:
            continue
        if module_name not in model_graph:
            if not isinstance(module, _AttentionTypes + _MLPTypes):
                continue

        # For LlamaAttention and LlamaMLP, we need to adjust the module_name
        module_name_ = module_name
        if isinstance(module, _AttentionTypes):
            module_name_ = f"{module_name}_qkv"
        elif isinstance(module, _MLPTypes):
            module_name_ = f"{module_name}_gateup"

        if isllm:
            if module_name in llm_recipe:
                # in llm_recipe, to debug easily, we only define pr for whole module not for submodules. #todo: merge folding_recipe and model_config before release
                pr = llm_recipe[module_name]['pr']
                if 'pr_vo' in llm_recipe[module_name] and module_name_ in model_graph:
                    model_graph[module_name_]['pr_vo'] = llm_recipe[module_name]['pr_vo']
            else:
                continue
        elif use_mlp_recipe:
            pr = recipe[module_name]['pr'] if module_name in recipe else pairing_rate
        else:
            pr = pairing_rate

        if is_pool(module) or isinstance(module, _RotaryTypes) or len(
                list(module.named_parameters())) == 0 or not model_graph[module_name_]['do_folding']:
            # model_graph[module_name_]['merge']
            print_verbose(verbose, f"No folding on {module_name_}")
            continue

        if isinstance(module, _AttentionTypes):
            cluster_module(model, module, model_graph, module_name, order="output", device=device, verbose=verbose)
            no_go_inside_the_module.append(module_name)  # not to go attention.q,k,v,o. We will go qkv and o separately.
        elif isinstance(module, _MLPTypes):
            cluster_module(model, module, model_graph, module_name, order="output", device=device, verbose=verbose)
            no_go_inside_the_module.append(module_name)  # not to go gate and up. We will go gate and up separately.
        elif isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d):
            cluster_module(model, module, model_graph, module_name, order="output", device=device, verbose=verbose)
        # elif isinstance(module, nn.BatchNorm2d):
        #     merge = model_graph[module_name_]['merge']
        #     cluster_module(model, module, model_graph, module_name, order="output", verbose=verbose)
        # elif isinstance(module, _RMSNormTypes):
        #     merge = model_graph[module_name_]['merge']
        #     cluster_module(model, module, model_graph, module_name, order="output", verbose=verbose)
        # else:
        # raise ValueError(f"We don't merge this type of module: {module_name}")

    rebuild_rotary_emb_if_needed(model, model_graph, verbose=verbose)
    apply_post_merge_repairs(model, model_graph, device=device, verbose=verbose,
                             repair_kwargs=repair_kwargs or {})
    torch.cuda.empty_cache()
    return model, model_graph, final_module_name



def weight_clustering_on_the_fly(model, device='cpu', pairing_rate=1.0, verbose=False, save_path=None,
                                 model_config_path=None, isllm=False, llm_recipe=None, repair_kwargs=None,
                                 use_raw_weight=False):
    print_verbose(verbose, 20 * "-" + "perform weight clustering on the fly" + 20 * "-")
    # model = copy.deepcopy(model).to(device)

    model_graph, final_module_name = load_model_graph(model_config_path, verbose=verbose)
    if isllm:
        assert model_graph['model.embed_tokens'][
                   'merge'] is not None, f"No merge find in model.embed_tokens. Please check the model_config_path."

    params = model.state_dict()
    no_go_inside_the_module = []

    def not_go_insider(module_name):
        """
        For some modules such as LlamaAttention and LlamaMLP, we will go their submodules separately. 
        Because in LlamaAttention, we need to fuse qkv into one module and o as another module.
        In LlamaMLP, we need to fuse gate and up into one module and down into another module.
        """
        for name in no_go_inside_the_module:
            if name in module_name:
                return True
        return False

    # -------------create parameter_merge_map and merge on the fly------------------------------#
    print_verbose(verbose, 20 * "-" + f"compute merge and cluster for each module" + 20 * "-")
    # Store original Frobenius norms before any merging (for energy-preserving repair)
    _store_original_frobenius_norms(model, model_graph)
    for module_name, module in model.named_modules():
        if module_name == '' or not_go_insider(module_name) or isinstance(module,
                                                                          nn.Embedding) or module_name == final_module_name:
            continue
        if module_name not in model_graph:
            if not isinstance(module, _AttentionTypes + _MLPTypes):
                continue

        # For LlamaAttention and LlamaMLP, we need to adjust the module_name
        module_name_ = module_name
        if isinstance(module, _AttentionTypes):
            module_name_ = f"{module_name}_qkv"
        elif isinstance(module, _MLPTypes):
            module_name_ = f"{module_name}_gateup"

        if isllm:
            if module_name in llm_recipe:
                pr = llm_recipe[module_name]['pr']
                # If recipe provides pr_vo, override model_graph (used by qkvo_split)
                if 'pr_vo' in llm_recipe[module_name] and module_name_ in model_graph:
                    model_graph[module_name_]['pr_vo'] = llm_recipe[module_name]['pr_vo']
            else:
                continue
        else:
            pr = pairing_rate

        print(f"processing {module_name_} with pr={pr}")
        _layer_t0 = time.time()
        # For attention layers, show the relevant compression rate based on mode
        _mg_entry = model_graph.get(module_name_, {})
        _pr_vo = _mg_entry.get('pr_vo', None)
        _attn_mode = _mg_entry.get('attention_fold_mode', None)
        if _attn_mode == 'qkvo_split' and _pr_vo is not None and _pr_vo > 0:
            # attn_vo_mlp mode: show pr_vo (row compression)
            _logger.info(f"\n{'─'*70}\n[Layer] {module_name_}  pr_vo={_pr_vo:.2f}\n{'─'*70}")
        elif _attn_mode in ('head', 'qkvo_split') and pr > 0:
            # attn_qk_mlp mode: show pr (head compression)
            _logger.info(f"\n{'─'*70}\n[Layer] {module_name_}  pr_head={pr:.2f}\n{'─'*70}")
        else:
            _logger.info(f"\n{'─'*70}\n[Layer] {module_name_}  pr={pr:.2f}\n{'─'*70}")

        if is_batchnorm(module) or isinstance(module, _RMSNormTypes) or is_pool(module) or isinstance(module,
                                                                                                     _RotaryTypes) or len(
                list(module.named_parameters())) == 0:
            pre_name = model_graph[module_name]['pre']
            model_graph[module_name]['merge'] = model_graph[pre_name]['merge']
            print_verbose(verbose, f'{module_name} reuses the same merge from {pre_name}. No folding on this layer.')
            # Clean up temporary variables
            del pre_name
            torch.cuda.empty_cache()
            continue

        if model_graph[module_name_]['consistent_map'] is not None:
            consistent_module_name = model_graph[module_name_]['consistent_map']
            assert model_graph[consistent_module_name][
                       'merge'] is not None, f"No merge find in {consistent_module_name}. Please check the model_config_path."
            model_graph[module_name_]['merge'] = model_graph[consistent_module_name]['merge']
            print_verbose(verbose,
                          f"To matain consistency in a residual block, we apply {consistent_module_name}'s merge on {module_name_}")
            # Even if we reuse a merge, we still need to apply clustering
            # Clean up temporary variables
            del consistent_module_name
            torch.cuda.empty_cache()
            # continue

        if not model_graph[module_name_]['do_folding'] and model_graph[module_name_]['consistent_map'] is None:
            continue

        merge_computed = False
        if model_graph[module_name_]['merge'] is not None:
            merge_computed = True

        if not merge_computed:
            print_verbose(verbose, f"Compute merge on {module_name_}'s output channel:")
            n = model_graph[module_name_]['num_channels']
            order = "output"
            if isinstance(module, _AttentionTypes):
                merge, inertia = get_weight_merge(module, module_name, model_graph, model, params, order, n=n,
                                                  n_folded=round(n * (1 - pr)), device=device, normalize=False,
                                                  use_kmeans=False, use_raw_weight=use_raw_weight, verbose=verbose)
                # Store on CPU to avoid accumulating GPU memory across layers
                model_graph[module_name_]['merge'] = _to_cpu(merge)
                no_go_inside_the_module.append(module_name)
                assert model_graph[f"{module_name}_o"][
                           'consistent_map'] is not None, f"No consistent map find in {module_name}_o. Please check the model_config_path."
                consistent_module_name = model_graph[f"{module_name}_o"]['consistent_map']
                model_graph[f"{module_name}_o"]['merge'] = model_graph[consistent_module_name]['merge']
                print_verbose(verbose,
                              f"To matain consistency in a residual block, we apply {consistent_module_name}'s merge on {module_name}_o")
                # Clean up temporary variables
                del consistent_module_name, merge, inertia

            elif isinstance(module, _MLPTypes):
                no_go_inside_the_module.append(module_name)
                merge, inertia = get_weight_merge(module, module_name, model_graph, model, params, order, n=n,
                                                  n_folded=round(n * (1 - pr)), device=device, normalize=False,
                                                  use_kmeans=False, use_raw_weight=use_raw_weight, verbose=verbose)
                # Store on CPU to avoid accumulating GPU memory across layers
                model_graph[module_name_]['merge'] = _to_cpu(merge)
                assert model_graph[f"{module_name}_down"][
                           'consistent_map'] is not None, f"No consistent map find in {module_name}_down. Please check the model_config_path."
                consistent_module_name = model_graph[f"{module_name}_down"]['consistent_map']
                model_graph[f"{module_name}_down"]['merge'] = model_graph[consistent_module_name]['merge']
                print_verbose(verbose,
                              f"To matain consistency in a residual block, we apply {consistent_module_name}'s merge on {module_name}_down")
                # Clean up temporary variables
                del consistent_module_name, merge, inertia

            elif isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d):
                merge, inertia = get_weight_merge(module, module_name, model_graph, model, params, order, n=n,
                                                  n_folded=round(n * (1 - pr)), device=device, normalize=False,
                                                  use_kmeans=False, use_raw_weight=use_raw_weight, verbose=verbose)
                model_graph[module_name_]['merge'] = _to_cpu(merge)
                # Clean up temporary variables
                del merge, inertia
            else:
                raise ValueError(f"We don't match this type of module: {module_name}")

            if save_path is not None:
                os.makedirs(f'{save_path}/{round(pr, 2)}', exist_ok=True)
                merge_module_path = f'{save_path}/{round(pr, 2)}/{module_name}_merge_mtx.npy'
                inertia_module_path = f'{save_path}/{round(pr, 2)}/{module_name}_merge_inertia.npy'
                print_verbose(verbose, f'Save merge in {merge_module_path}')
                print_verbose(verbose, f'Save inertia in {inertia_module_path}')
                print(f"inertia: {inertia}")
                # Note: merge and inertia are already saved in get_weight_merge via model_graph
                # No need to save again here unless you want separate files

            # Force garbage collection after computing merge
            torch.cuda.empty_cache()

        # -------------Apply clustering right after merge is computed------------------------------#
        if is_pool(module) or isinstance(module, _RotaryTypes) or len(
                list(module.named_parameters())) == 0 or not model_graph[module_name_]['do_folding']:
            print_verbose(verbose, f"No folding on {module_name_}")
            continue

        print_verbose(verbose, f"Apply clustering on {module_name_}")
        if isinstance(module, _AttentionTypes):
            # Only skip if already clustered AND added to no_go list during the apply phase
            # (not during the compute phase where it's added to prevent sub-module traversal)
            cluster_module(model, module, model_graph, module_name, order="output", device=device, verbose=verbose)
            if module_name not in no_go_inside_the_module:
                no_go_inside_the_module.append(module_name)
        elif isinstance(module, _MLPTypes):
            cluster_module(model, module, model_graph, module_name, order="output", device=device, verbose=verbose)
            if module_name not in no_go_inside_the_module:
                no_go_inside_the_module.append(module_name)
        elif isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d):
            cluster_module(model, module, model_graph, module_name, order="output", device=device, verbose=verbose)
        elif isinstance(module, nn.BatchNorm2d):
            cluster_module(model, module, model_graph, module_name, order="output", verbose=verbose)
        elif isinstance(module, _RMSNormTypes):
            cluster_module(model, module, model_graph, module_name, order="output", verbose=verbose)

        # Clean up after processing each module
        _layer_elapsed = time.time() - _layer_t0
        _mg_entry_done = model_graph.get(module_name_, {})
        _pr_vo_done = _mg_entry_done.get('pr_vo', None)
        _attn_mode_done = _mg_entry_done.get('attention_fold_mode', None)
        if _attn_mode_done == 'qkvo_split' and _pr_vo_done is not None and _pr_vo_done > 0:
            _logger.info(f"[Layer done] {module_name_} | pr_vo={_pr_vo_done:.2f} | time={_layer_elapsed:.2f}s")
        elif _attn_mode_done in ('head', 'qkvo_split') and pr > 0:
            _logger.info(f"[Layer done] {module_name_} | pr_head={pr:.2f} | time={_layer_elapsed:.2f}s")
        else:
            _logger.info(f"[Layer done] {module_name_} | pr={pr:.2f} | time={_layer_elapsed:.2f}s")
        # Release merge matrix from model_graph after clustering is applied — no longer needed
        if module_name_ in model_graph:
            model_graph[module_name_]['merge'] = None
        torch.cuda.empty_cache()

    # Release params dict (state_dict copy) — no longer needed after all merges computed
    del params
    torch.cuda.empty_cache()

    rebuild_rotary_emb_if_needed(model, model_graph, verbose=verbose)
    apply_post_merge_repairs(model, model_graph, device=device, verbose=verbose,
                             repair_kwargs=repair_kwargs or {})
    torch.cuda.empty_cache()
    return model, model_graph, final_module_name

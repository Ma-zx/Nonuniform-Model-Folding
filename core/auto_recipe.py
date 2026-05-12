"""
Auto recipe: two-level non-uniform compression rate allocation.

Level 1 — cross-layer: foldability scores + bisection allocate a per-layer
  compression strength s_i = k * score_i, where k is found by bisection to
  satisfy the global parameter budget.

Level 2 — intra-layer: within each layer, different compression axes receive
  different fractions of s_i, controlled by ratio hyperparameters:

    MLP:
      pr_mlp   = clip(s_i,                  pr_min, pr_max)

    qkvo_split attention:
      pr_vo    = clip(s_i * attn_row_ratio,  pr_min, pr_max)   # V/O head_dim (primary)
      pr_head  = clip(s_i * attn_head_ratio, 0,      head_max) # head count   (secondary)

  Constraint enforced by design: attn_head_ratio << attn_row_ratio
  (default: attn_row_ratio=1.0, attn_head_ratio=0.15)

auto_recipe_target controls which components participate in the joint bisection:
  'mlp'         — only MLP layers are compressed (attention fixed at pr=0).
  'attn_qk_mlp' — MLP + attention head-count (pr_head) compressed jointly.
                  o_proj.weight used as attention foldability proxy.
                  After bisection, pr_head written back to config num_channels.
  'attn_vo_mlp' — MLP + attention V/O row-dim (pr_vo) compressed jointly.
                  o_proj.weight used as attention foldability proxy.
                  After bisection, pr_vo written back to config pr_vo field.

Score caching:
  Scores depend only on model weights + config + (alpha, beta, gamma,
  position_lambda, position_tau).  They are independent of all ratio/budget
  hyperparameters and can be reused across runs.

  Cache filename:
    {cache_dir}/scores_{model_hash8}_{config_hash8}
                _a{alpha}_b{beta}_g{gamma}_pl{position_lambda}_pt{position_tau}.json
"""

import os
import json
import logging
import numpy as np
import torch
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaMLP
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, Qwen2MLP

_AttentionTypes = (LlamaAttention, Qwen2Attention)
_MLPTypes       = (LlamaMLP, Qwen2MLP)

_logger = logging.getLogger('model_folding')


def _score_cache_filename(model_path, component: str, proxy: str,
                          alpha: float, beta: float, gamma: float) -> str:
    """
    Build a cache filename:
      {model_name}-{component}-{proxy_abbr}-a{alpha}-b{beta}-g{gamma}.json

    proxy_abbr mapping:
      o_proj -> o, gate_proj -> g, up_proj -> u, down_proj -> d,
      q_proj -> q, k_proj -> k, v_proj -> v
    """
    _proxy_abbr = {
        'o_proj': 'o', 'gate_proj': 'g', 'up_proj': 'u', 'down_proj': 'd',
        'q_proj': 'q', 'k_proj': 'k', 'v_proj': 'v',
    }
    proxy_abbr = _proxy_abbr.get(proxy, proxy)
    model_name = os.path.basename(os.path.normpath(model_path))

    def _fmt(v):
        # Express as integer percentage: 0.7 -> 70, 0.30 -> 30
        return str(round(v * 100))

    return (f"{model_name}-{component}-{proxy_abbr}"
            f"-a{_fmt(alpha)}-b{_fmt(beta)}-g{_fmt(gamma)}.json")


def _load_component_scores(cache_path, expected_names):
    """Load scores for one component (attn or mlp). Returns list or None."""
    if not os.path.isfile(cache_path):
        return None
    try:
        with open(cache_path, 'r') as f:
            data = json.load(f)
        if data['names'] != expected_names:
            _logger.warning(f"[AutoRecipe] Cache layer mismatch in {cache_path} — recomputing.")
            return None
        _logger.info(f"[AutoRecipe] Loaded cached scores from {cache_path}")
        return data['scores']
    except Exception as e:
        _logger.warning(f"[AutoRecipe] Cache load failed ({cache_path}): {e} — recomputing.")
        return None


def _save_component_scores(cache_path, names, scores):
    """Save scores for one component (attn or mlp)."""
    parent = os.path.dirname(cache_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(cache_path, 'w') as f:
        json.dump({'names': names, 'scores': [float(s) for s in scores]}, f, indent=2)
    _logger.info(f"[AutoRecipe] Saved scores to {cache_path}")


# ---------------------------------------------------------------------------
# Foldability metrics
# ---------------------------------------------------------------------------

def _effective_rank(W: torch.Tensor) -> float:
    W_f = W.float()
    try:
        sv = torch.linalg.svdvals(W_f)
    except Exception:
        return float(min(W.shape))
    sv = sv[sv > 1e-10]
    if sv.numel() == 0:
        return 1.0
    p = sv / sv.sum()
    return float(np.exp(-(p * p.log()).sum().item()))


def _avg_cosine_similarity(W: torch.Tensor, max_rows: int = 512) -> float:
    W_f = W.float()
    n = W_f.shape[0]
    if n > max_rows:
        W_f = W_f[torch.randperm(n)[:max_rows]]
    norms = W_f.norm(dim=1, keepdim=True).clamp(min=1e-10)
    W_norm = W_f / norms
    sim = W_norm @ W_norm.T
    mask = ~torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
    return sim[mask].mean().item()


def _energy_concentration(W: torch.Tensor, top_frac: float = 0.5) -> float:
    W_f = W.float()
    try:
        sv = torch.linalg.svdvals(W_f)
    except Exception:
        return 0.5
    sv2 = sv.pow(2)
    total = sv2.sum().item()
    if total < 1e-12:
        return 1.0
    k = max(1, round(sv.numel() * top_frac))
    return (sv2[:k].sum() / total).item()


def _foldability_score(W: torch.Tensor, alpha, beta, gamma) -> float:
    """
    Composite foldability score in [0, 1]. Higher -> more compressible.

    score_er:  log-normalized effective rank.  1 - log(er)/log(n_rows).
               Log scale gives much better discrimination than linear scale
               for large matrices (e.g. 4096x4096) where linear differences
               in effective rank are small relative to n_rows.
    score_cos: average pairwise cosine similarity (shifted to [0,1]).
               NOTE: LLM weight rows are nearly orthogonal, so this metric
               has very low discrimination power and should be down-weighted
               (beta=0 is fine).
    score_ec:  fraction of singular value energy in top-50% singular values.
    """
    n_rows    = W.shape[0]
    er        = _effective_rank(W)
    # Log-normalized: maps er in [1, n_rows] -> score in [1, 0]
    score_er  = 1.0 - np.log(max(er, 1.0)) / np.log(max(n_rows, 2))
    score_cos = (_avg_cosine_similarity(W) + 1.0) / 2.0  if beta > 0 else 0.0
    score_ec  = _energy_concentration(W)                  if gamma > 0 else 0.0
    return alpha * score_er + beta * score_cos + gamma * score_ec


# ---------------------------------------------------------------------------
# Parameter count helpers (must match folding logic exactly)
# ---------------------------------------------------------------------------

def _attn_params_qkvo_split(module: LlamaAttention, pr_head: float, pr_vo: float) -> int:
    """
    pr_head -> head count compression  (new_nh = round(nh * (1 - pr_head)))
    pr_vo   -> V/O head_dim compression (new_hd = round(hd * (1 - pr_vo)))

    MHA: Q, K, V, O all use num_heads
      Q, K: new_nh * hd     * hidden  x2
      V, O: new_nh * new_hd * hidden  x2

    GQA: Q uses num_heads, K/V use num_key_value_heads
      Q:  new_nq * hd     * hidden   (new_nq = new_nkv * groups)
      K:  new_nkv * hd    * hidden
      V:  new_nkv * new_hd * hidden
      O:  new_nq  * new_hd * hidden
    """
    new_hd = max(1, round(module.head_dim * (1 - pr_vo)))
    if module.num_key_value_groups == 1:
        # MHA
        new_nh = max(1, round(module.num_heads * (1 - pr_head)))
        return (2 * new_nh * module.head_dim * module.hidden_size +
                2 * new_nh * new_hd          * module.hidden_size)
    else:
        # GQA
        new_nkv = max(1, round(module.num_key_value_heads * (1 - pr_head)))
        new_nq  = new_nkv * module.num_key_value_groups
        return (new_nq  * module.head_dim * module.hidden_size +   # Q
                new_nkv * module.head_dim * module.hidden_size +   # K
                new_nkv * new_hd          * module.hidden_size +   # V
                new_nq  * new_hd          * module.hidden_size)    # O


def _attn_params_original(module: LlamaAttention) -> int:
    # Only count the 4 projection weights (q/k/v/o), consistent with _attn_params_qkvo_split
    total = 0
    for name in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
        sub = getattr(module, name, None)
        if sub is not None:
            total += sum(p.numel() for p in sub.parameters())
    return total


def _mlp_params_after_folding(module: LlamaMLP, pr: float) -> int:
    new_inter = max(1, round(module.intermediate_size * (1 - pr)))
    return 3 * new_inter * module.hidden_size


def _mlp_params_original(module: LlamaMLP) -> int:
    return sum(p.numel() for p in module.parameters())


# ---------------------------------------------------------------------------
# Config file update helpers (for attn_qk_mlp / attn_vo_mlp modes)
# ---------------------------------------------------------------------------

def _update_config_attn_qk(config_path: str, attn_pr_map: dict) -> None:
    """
    Write per-layer head-count compression back to the config JSON.
    attn_pr_map: {module_name -> pr_head}  (e.g. 'model.layers.0.self_attn' -> 0.25)
    Updates self_attn_qkv entry: num_channels = round(orig_num_heads * (1 - pr_head))
    """
    with open(config_path, 'r') as f:
        cfg = json.load(f)
    for module_name, pr_head in attn_pr_map.items():
        qkv_key = f"{module_name}_qkv"
        if qkv_key in cfg:
            orig_nh = cfg[qkv_key]['num_channels']
            new_nh  = max(1, round(orig_nh * (1 - pr_head)))
            cfg[qkv_key]['num_channels'] = new_nh
            _logger.info(f"  [ConfigUpdate] {qkv_key} num_channels: {orig_nh} -> {new_nh} (pr_head={pr_head:.4f})")
    with open(config_path, 'w') as f:
        json.dump(cfg, f, indent=4)
    _logger.info(f"[AutoRecipe] Config updated (attn_qk) -> {config_path}")


def _update_config_attn_vo(config_path: str, attn_pr_map: dict) -> None:
    """
    Write per-layer V/O row-dim compression back to the config JSON.
    attn_pr_map: {module_name -> pr_vo}  (e.g. 'model.layers.0.self_attn' -> 0.20)
    Updates self_attn_qkv entry: pr_vo field.
    """
    with open(config_path, 'r') as f:
        cfg = json.load(f)
    for module_name, pr_vo in attn_pr_map.items():
        qkv_key = f"{module_name}_qkv"
        if qkv_key in cfg:
            cfg[qkv_key]['pr_vo'] = round(pr_vo, 4)
            _logger.info(f"  [ConfigUpdate] {qkv_key} pr_vo -> {pr_vo:.4f}")
    with open(config_path, 'w') as f:
        json.dump(cfg, f, indent=4)
    _logger.info(f"[AutoRecipe] Config updated (attn_vo) -> {config_path}")


def _reset_config_pr_vo(config_path: str, module_names: list) -> None:
    """
    Reset pr_vo to 0 for all given qkvo layers.
    Called by mlp and attn_qk_mlp modes to clear any residue left by a
    previous attn_vo_mlp run.
    """
    with open(config_path, 'r') as f:
        cfg = json.load(f)
    reset_count = 0
    for module_name in module_names:
        qkv_key = f"{module_name}_qkv"
        if qkv_key in cfg and cfg[qkv_key].get('pr_vo', 0) != 0:
            cfg[qkv_key]['pr_vo'] = 0
            reset_count += 1
    if reset_count > 0:
        with open(config_path, 'w') as f:
            json.dump(cfg, f, indent=4)
        _logger.info(f"[AutoRecipe] Reset {reset_count} pr_vo entries to 0 in {config_path}")


def _reset_config_num_channels(config_path: str, module_names: list,
                                orig_num_heads_map: dict) -> None:
    """
    Reset num_channels back to the original head count for all given qkvo layers.
    Called by attn_vo_mlp mode to clear any residue left by a previous
    (buggy) attn_qk_mlp run that incorrectly wrote num_channels.
    orig_num_heads_map: {module_name -> original num_heads from the live model}
    """
    with open(config_path, 'r') as f:
        cfg = json.load(f)
    reset_count = 0
    for module_name in module_names:
        qkv_key = f"{module_name}_qkv"
        orig_nh = orig_num_heads_map.get(module_name)
        if qkv_key in cfg and orig_nh is not None:
            if cfg[qkv_key].get('num_channels') != orig_nh:
                cfg[qkv_key]['num_channels'] = orig_nh
                reset_count += 1
    if reset_count > 0:
        with open(config_path, 'w') as f:
            json.dump(cfg, f, indent=4)
        _logger.info(f"[AutoRecipe] Reset {reset_count} num_channels entries to original "
                     f"head count in {config_path}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def compute_auto_recipe(model,
                        model_config_path: str,
                        target_pr: float,
                        # ---- budget bounds ----
                        pr_min: float = 0.02,
                        pr_max: float = 0.60,
                        # ---- score hyperparameters ----
                        alpha: float = 0.4,
                        beta: float = 0.3,
                        gamma: float = 0.3,
                        position_lambda: float = 0.3,
                        position_tau: float = 4.0,
                        # ---- bisection ----
                        max_bisect_iters: int = 60,
                        bisect_tol: float = 1e-5,
                        # ---- compression target ----
                        auto_recipe_target: str = 'mlp',
                        # ---- caching ----
                        cache_dir: str = None,
                        model_path: str = '') -> dict:
    """
    Two-level non-uniform compression recipe.

    auto_recipe_target:
      'mlp'         — only MLP layers compressed (current behaviour).
      'attn_qk_mlp' — MLP + attention head-count compressed jointly via shared k.
                      o_proj.weight used as attention foldability proxy.
                      Writes pr_head back to config num_channels before returning.
      'attn_vo_mlp' — MLP + attention V/O row-dim compressed jointly via shared k.
                      o_proj.weight used as attention foldability proxy.
                      Writes pr_vo back to config pr_vo field before returning.

    In all modes the global compression rate is verified against actual
    pre/post parameter counts and logged.
    """
    assert alpha + beta + gamma > 0, "At least one score weight must be positive."
    assert auto_recipe_target in ('mlp', 'attn_qk_mlp', 'attn_vo_mlp'), \
        f"auto_recipe_target must be one of 'mlp', 'attn_qk_mlp', 'attn_vo_mlp', got '{auto_recipe_target}'"

    with open(model_config_path, 'r') as f:
        model_graph = json.load(f)

    # ---- collect modules ----
    attn_modules, mlp_modules = [], []
    for module_name, module in model.named_modules():
        if isinstance(module, _AttentionTypes):
            qkv_key   = f"{module_name}_qkv"
            fold_mode = model_graph.get(qkv_key, {}).get('attention_fold_mode', 'head')
            pr_vo_cfg = model_graph.get(qkv_key, {}).get('pr_vo', 0.0)
            attn_modules.append((module_name, module, fold_mode, pr_vo_cfg))
        elif isinstance(module, _MLPTypes):
            mlp_modules.append((module_name, module))

    qkvo_attn = [(n, m, fm, pv) for n, m, fm, pv in attn_modules if fm == 'qkvo_split']
    head_attn  = [(n, m, fm, pv) for n, m, fm, pv in attn_modules if fm != 'qkvo_split']

    _logger.info(
        f"[AutoRecipe] {len(qkvo_attn)} qkvo_split + {len(head_attn)} head attn "
        f"+ {len(mlp_modules)} MLP | target_pr={target_pr:.3f} | mode={auto_recipe_target}"
    )

    # ---- total original parameter count (all compressible components) ----
    total_orig = (sum(_attn_params_original(m) for _, m, _, _ in attn_modules) +
                  sum(_mlp_params_original(m)  for _, m in mlp_modules))
    target_remaining = total_orig * (1.0 - target_pr)

    # ---- position weight (boundary protection) ----
    def _pos_w(idx, total):
        if total <= 1:
            return 1.0
        w = 1.0 - position_lambda * (
            np.exp(-idx / position_tau) + np.exp(-(total - 1 - idx) / position_tau)
        )
        return max(0.1, w)

    # ---- load or compute scores ----
    # attn_proxy: weight matrix used for attention foldability scores
    # mlp_proxy:  weight matrix used for MLP foldability scores
    # Each has its own cache file — changing one proxy only invalidates that cache.
    attn_proxy = 'o_proj' if auto_recipe_target in ('attn_qk_mlp', 'attn_vo_mlp') else 'o_proj'
    mlp_proxy  = 'gate_proj'

    def _make_cache_path(component, proxy):
        if not (cache_dir and model_path):
            return None
        fname = _score_cache_filename(model_path, component=component, proxy=proxy,
                                      alpha=alpha, beta=beta, gamma=gamma)
        return os.path.join(cache_dir, fname)

    attn_cache_path = _make_cache_path('attn', attn_proxy)
    mlp_cache_path  = _make_cache_path('mlp',  mlp_proxy)

    qkvo_names = [n for n, _, _, _ in qkvo_attn]
    mlp_names  = [n for n, _ in mlp_modules]

    # ---- attn scores ----
    qkvo_scores = _load_component_scores(attn_cache_path, qkvo_names) if attn_cache_path else None
    if qkvo_scores is None:
        _logger.info(f"[AutoRecipe] Computing attn foldability scores (proxy={attn_proxy}) ...")
        qkvo_scores = []
        for i, (name, module, _, _) in enumerate(qkvo_attn):
            W  = getattr(module, attn_proxy).weight.data.cpu()
            s  = _foldability_score(W, alpha, beta, gamma)
            pw = _pos_w(i, len(qkvo_attn))
            qkvo_scores.append(s * pw)
            _logger.info(f"  [Score] {name} (attn/{attn_proxy}) raw={s:.4f} pw={pw:.3f} combined={s*pw:.4f}")
        if attn_cache_path:
            _save_component_scores(attn_cache_path, qkvo_names, qkvo_scores)

    # ---- mlp scores ----
    mlp_scores = _load_component_scores(mlp_cache_path, mlp_names) if mlp_cache_path else None
    if mlp_scores is None:
        _logger.info(f"[AutoRecipe] Computing MLP foldability scores (proxy={mlp_proxy}) ...")
        mlp_scores = []
        for i, (name, module) in enumerate(mlp_modules):
            W  = getattr(module, mlp_proxy).weight.data.cpu()
            s  = _foldability_score(W, alpha, beta, gamma)
            pw = _pos_w(i, len(mlp_modules))
            mlp_scores.append(s * pw)
            _logger.info(f"  [Score] {name} (mlp/{mlp_proxy}) raw={s:.4f} pw={pw:.3f} combined={s*pw:.4f}")
        if mlp_cache_path:
            _save_component_scores(mlp_cache_path, mlp_names, mlp_scores)

    # ---- bisection: mode-dependent remaining-params function ----
    # Fixed (non-compressed) attention params depend on mode:
    #   mlp:         all attention fixed (pr_head=0, pr_vo from config)
    #   attn_qk_mlp: head_attn fixed; qkvo_attn pr_head varies, pr_vo=0
    #   attn_vo_mlp: head_attn fixed; qkvo_attn pr_vo varies, pr_head=0

    if auto_recipe_target == 'mlp':
        # attention all fixed
        attn_fixed_remaining = (
            sum(_attn_params_qkvo_split(m, 0.0, pv) for _, m, _, pv in qkvo_attn) +
            sum(_attn_params_original(m)             for _, m, _, _ in head_attn)
        )
        head_attn_fixed = sum(_attn_params_original(m) for _, m, _, _ in head_attn)
        _logger.info(f"[AutoRecipe] mode=mlp | attn fixed remaining={attn_fixed_remaining:,}")

        def _total_remaining(k):
            rem = attn_fixed_remaining
            for i, (_, module) in enumerate(mlp_modules):
                pr_i = float(np.clip(k * mlp_scores[i], pr_min, pr_max))
                rem += _mlp_params_after_folding(module, pr_i)
            return rem

    elif auto_recipe_target == 'attn_qk_mlp':
        # head_attn fixed; qkvo_attn pr_head varies (pr_vo=0); mlp varies
        head_attn_fixed = sum(_attn_params_original(m) for _, m, _, _ in head_attn)
        _logger.info(f"[AutoRecipe] mode=attn_qk_mlp | head_attn fixed={head_attn_fixed:,}")

        def _total_remaining(k):
            rem = head_attn_fixed
            for i, (_, module, _, _) in enumerate(qkvo_attn):
                pr_i = float(np.clip(k * qkvo_scores[i], pr_min, pr_max))
                rem += _attn_params_qkvo_split(module, pr_head=pr_i, pr_vo=0.0)
            for i, (_, module) in enumerate(mlp_modules):
                pr_i = float(np.clip(k * mlp_scores[i], pr_min, pr_max))
                rem += _mlp_params_after_folding(module, pr_i)
            return rem

    else:  # attn_vo_mlp
        # head_attn fixed; qkvo_attn pr_vo varies (pr_head=0); mlp varies
        head_attn_fixed = sum(_attn_params_original(m) for _, m, _, _ in head_attn)
        _logger.info(f"[AutoRecipe] mode=attn_vo_mlp | head_attn fixed={head_attn_fixed:,}")

        def _total_remaining(k):
            rem = head_attn_fixed
            for i, (_, module, _, _) in enumerate(qkvo_attn):
                pr_i = float(np.clip(k * qkvo_scores[i], pr_min, pr_max))
                rem += _attn_params_qkvo_split(module, pr_head=0.0, pr_vo=pr_i)
            for i, (_, module) in enumerate(mlp_modules):
                pr_i = float(np.clip(k * mlp_scores[i], pr_min, pr_max))
                rem += _mlp_params_after_folding(module, pr_i)
            return rem

    # ---- run bisection ----
    k_lo, k_hi = 0.0, 10.0
    if _total_remaining(k_hi) > target_remaining:
        k_hi = 100.0

    if _total_remaining(0.0) <= target_remaining:
        _logger.warning("[AutoRecipe] Even pr_min exceeds budget; setting k=0 (all pr_min).")
        k_final = 0.0
    elif _total_remaining(100.0) > target_remaining:
        _logger.warning("[AutoRecipe] Even pr_max insufficient; setting k=100 (all pr_max).")
        k_final = 100.0
    else:
        for _ in range(max_bisect_iters):
            k_mid = (k_lo + k_hi) / 2.0
            if _total_remaining(k_mid) > target_remaining:
                k_lo = k_mid
            else:
                k_hi = k_mid
            if (k_hi - k_lo) < bisect_tol:
                break
        k_final = (k_lo + k_hi) / 2.0

    # ---- build recipe ----
    recipe = {}
    actual_remaining = head_attn_fixed if auto_recipe_target != 'mlp' else (
        sum(_attn_params_qkvo_split(m, 0.0, pv) for _, m, _, pv in qkvo_attn) +
        sum(_attn_params_original(m)             for _, m, _, _ in head_attn)
    )

    # head_attn: always fixed pr=0
    for name, _, _, _ in head_attn:
        recipe[name] = {'pr': 0.0}
        _logger.info(f"  [Recipe] {name} (head_attn) pr=0.0000 [fixed]")

    # qkvo_attn
    attn_pr_map = {}  # for config writeback
    if auto_recipe_target == 'mlp':
        for name, module, _, pv in qkvo_attn:
            recipe[name] = {'pr': 0.0}
            actual_remaining += _attn_params_qkvo_split(module, 0.0, pv)
            _logger.info(f"  [Recipe] {name} (qkvo_split) pr=0.0000 pr_vo={pv:.4f} [fixed]")
    elif auto_recipe_target == 'attn_qk_mlp':
        for i, (name, module, _, _) in enumerate(qkvo_attn):
            pr_i = round(float(np.clip(k_final * qkvo_scores[i], pr_min, pr_max)), 4)
            recipe[name] = {'pr': pr_i}
            attn_pr_map[name] = pr_i
            actual_remaining += _attn_params_qkvo_split(module, pr_head=pr_i, pr_vo=0.0)
            _logger.info(f"  [Recipe] {name} (qkvo_split) pr_head={pr_i:.4f} score={qkvo_scores[i]:.4f}")
    else:  # attn_vo_mlp
        for i, (name, module, _, _) in enumerate(qkvo_attn):
            pr_i = round(float(np.clip(k_final * qkvo_scores[i], pr_min, pr_max)), 4)
            recipe[name] = {'pr': 0.0, 'pr_vo': pr_i}
            attn_pr_map[name] = pr_i
            actual_remaining += _attn_params_qkvo_split(module, pr_head=0.0, pr_vo=pr_i)
            _logger.info(f"  [Recipe] {name} (qkvo_split) pr_vo={pr_i:.4f} score={qkvo_scores[i]:.4f}")

    # mlp: always non-uniform
    for i, (name, module) in enumerate(mlp_modules):
        pr_i = round(float(np.clip(k_final * mlp_scores[i], pr_min, pr_max)), 4)
        recipe[name] = {'pr': pr_i}
        actual_remaining += _mlp_params_after_folding(module, pr_i)
        _logger.info(f"  [Recipe] {name} (mlp) pr={pr_i:.4f} score={mlp_scores[i]:.4f}")

    # ---- verify actual vs target compression rate ----
    actual_pr = 1.0 - actual_remaining / total_orig
    _logger.info(
        f"[AutoRecipe] Achieved pr={actual_pr:.4f} (target={target_pr:.4f}), "
        f"remaining={actual_remaining:,} / {total_orig:,}"
    )

    # ---- write attn compression rates back to config file ----
    # Each mode resets the field owned by the other mode to prevent cross-run
    # contamination:
    #   mlp / attn_qk_mlp  → reset pr_vo to 0  (clear attn_vo_mlp residue)
    #   attn_vo_mlp         → reset num_channels to original head count
    #                         (clear any legacy buggy attn_qk_mlp residue)
    #                       → write pr_vo values
    qkvo_module_names = [n for n, _, _, _ in qkvo_attn]
    if auto_recipe_target == 'attn_vo_mlp':
        # Build orig_num_heads_map from live model (ground truth)
        # For GQA models (num_key_value_groups > 1), use num_key_value_heads
        orig_num_heads_map = {
            n: (m.num_key_value_heads if m.num_key_value_groups > 1 else m.num_heads)
            for n, m, _, _ in qkvo_attn
        }
        _reset_config_num_channels(model_config_path, qkvo_module_names, orig_num_heads_map)
        if attn_pr_map:
            _update_config_attn_vo(model_config_path, attn_pr_map)
    else:
        # mlp or attn_qk_mlp: reset pr_vo to 0, and reset num_channels to original head count
        # For GQA models (num_key_value_groups > 1), use num_key_value_heads
        orig_num_heads_map = {
            n: (m.num_key_value_heads if m.num_key_value_groups > 1 else m.num_heads)
            for n, m, _, _ in qkvo_attn
        }
        _reset_config_num_channels(model_config_path, qkvo_module_names, orig_num_heads_map)
        _reset_config_pr_vo(model_config_path, qkvo_module_names)

    return recipe


# ---------------------------------------------------------------------------
# Uniform recipe for attn_vo_mlp mode
# ---------------------------------------------------------------------------

def compute_uniform_recipe(model,
                            model_config_path: str,
                            target_pr: float,
                            auto_recipe_target: str = 'attn_vo_mlp') -> dict:
    """
    Build a uniform compression recipe where every layer gets the same rate.

    auto_recipe_target controls which components are compressed:
      'mlp'         — MLP layers only: pr=target_pr; attention: pr=0.
      'attn_qk_mlp' — MLP pr=target_pr; qkvo_split attn head-count pr=target_pr.
                      Writes num_channels back to config.
      'attn_vo_mlp' — MLP pr=target_pr; qkvo_split attn V/O head_dim pr_vo=target_pr.
                      Writes pr_vo back to config.

    Returns a recipe dict compatible with weight_clustering_on_the_fly.
    """
    assert auto_recipe_target in ('mlp', 'attn_qk_mlp', 'attn_vo_mlp'), \
        f"auto_recipe_target must be one of 'mlp', 'attn_qk_mlp', 'attn_vo_mlp', got '{auto_recipe_target}'"

    with open(model_config_path, 'r') as f:
        model_graph = json.load(f)

    attn_modules, mlp_modules = [], []
    for module_name, module in model.named_modules():
        if isinstance(module, _AttentionTypes):
            qkv_key   = f"{module_name}_qkv"
            fold_mode = model_graph.get(qkv_key, {}).get('attention_fold_mode', 'head')
            attn_modules.append((module_name, module, fold_mode))
        elif isinstance(module, _MLPTypes):
            mlp_modules.append((module_name, module))

    qkvo_attn = [(n, m, fm) for n, m, fm in attn_modules if fm == 'qkvo_split']
    head_attn  = [(n, m, fm) for n, m, fm in attn_modules if fm != 'qkvo_split']

    _logger.info(
        f"[UniformRecipe] {len(qkvo_attn)} qkvo_split + {len(head_attn)} head attn "
        f"+ {len(mlp_modules)} MLP | pr={target_pr:.4f} | mode={auto_recipe_target}"
    )

    recipe = {}

    # head_attn: always fixed pr=0 (head-count folding not supported here)
    for name, _, _ in head_attn:
        recipe[name] = {'pr': 0.0}
        _logger.info(f"  [UniformRecipe] {name} (head_attn) pr=0.0 [fixed]")

    # qkvo_split attention
    attn_pr_map = {}
    if auto_recipe_target == 'mlp':
        for name, _, _ in qkvo_attn:
            recipe[name] = {'pr': 0.0}
            _logger.info(f"  [UniformRecipe] {name} (qkvo_split) pr=0.0 [fixed]")
    elif auto_recipe_target == 'attn_qk_mlp':
        for name, _, _ in qkvo_attn:
            recipe[name] = {'pr': target_pr}
            attn_pr_map[name] = target_pr
            _logger.info(f"  [UniformRecipe] {name} (qkvo_split) pr_head={target_pr:.4f}")
    else:  # attn_vo_mlp
        for name, _, _ in qkvo_attn:
            recipe[name] = {'pr': 0.0, 'pr_vo': target_pr}
            attn_pr_map[name] = target_pr
            _logger.info(f"  [UniformRecipe] {name} (qkvo_split) pr_vo={target_pr:.4f}")

    # MLP: uniform pr
    for name, _ in mlp_modules:
        recipe[name] = {'pr': target_pr}
        _logger.info(f"  [UniformRecipe] {name} (mlp) pr={target_pr:.4f}")

    # Write attn compression rates back to config (same logic as compute_auto_recipe)
    qkvo_module_names = [n for n, _, _ in qkvo_attn]
    if auto_recipe_target == 'attn_vo_mlp':
        orig_num_heads_map = {
            n: (m.num_key_value_heads if m.num_key_value_groups > 1 else m.num_heads)
            for n, m, _ in qkvo_attn
        }
        _reset_config_num_channels(model_config_path, qkvo_module_names, orig_num_heads_map)
        if attn_pr_map:
            _update_config_attn_vo(model_config_path, attn_pr_map)
    elif auto_recipe_target == 'attn_qk_mlp':
        if attn_pr_map:
            _update_config_attn_qk(model_config_path, attn_pr_map)
        _reset_config_pr_vo(model_config_path, qkvo_module_names)
    else:  # mlp
        orig_num_heads_map = {
            n: (m.num_key_value_heads if m.num_key_value_groups > 1 else m.num_heads)
            for n, m, _ in qkvo_attn
        }
        _reset_config_num_channels(model_config_path, qkvo_module_names, orig_num_heads_map)
        _reset_config_pr_vo(model_config_path, qkvo_module_names)

    _logger.info(f"[UniformRecipe] Recipe built: {len(recipe)} entries.")
    return recipe


# ---------------------------------------------------------------------------
# Random recipe for ablation study
# ---------------------------------------------------------------------------

def compute_random_recipe(model,
                           model_config_path: str,
                           target_pr: float,
                           pr_min: float = 0.02,
                           pr_max: float = 0.60,
                           position_lambda: float = 0.3,
                           position_tau: float = 4.0,
                           random_seed: int = 42,
                           max_bisect_iters: int = 60,
                           bisect_tol: float = 1e-5,
                           auto_recipe_target: str = 'attn_vo_mlp') -> dict:
    """
    Build a random compression recipe for ablation study.

    Random scores are sampled from Uniform(0,1) with optional boundary protection
    (same as compute_auto_recipe). Bisection ensures the global compression rate
    matches target_pr exactly.

    Parameters:
      random_seed: Fixed seed for reproducibility.
      position_lambda / position_tau: Boundary protection parameters.
        Higher lambda = stronger penalty on first/last layers.

    Returns a recipe dict compatible with weight_clustering_on_the_fly.
    """
    assert auto_recipe_target in ('mlp', 'attn_qk_mlp', 'attn_vo_mlp'), \
        f"auto_recipe_target must be one of 'mlp', 'attn_qk_mlp', 'attn_vo_mlp', got '{auto_recipe_target}'"

    # Set random seed for reproducibility
    np.random.seed(random_seed)

    with open(model_config_path, 'r') as f:
        model_graph = json.load(f)

    # ---- collect modules ----
    attn_modules, mlp_modules = [], []
    for module_name, module in model.named_modules():
        if isinstance(module, _AttentionTypes):
            qkv_key   = f"{module_name}_qkv"
            fold_mode = model_graph.get(qkv_key, {}).get('attention_fold_mode', 'head')
            pr_vo_cfg = model_graph.get(qkv_key, {}).get('pr_vo', 0.0)
            attn_modules.append((module_name, module, fold_mode, pr_vo_cfg))
        elif isinstance(module, _MLPTypes):
            mlp_modules.append((module_name, module))

    qkvo_attn = [(n, m, fm, pv) for n, m, fm, pv in attn_modules if fm == 'qkvo_split']
    head_attn  = [(n, m, fm, pv) for n, m, fm, pv in attn_modules if fm != 'qkvo_split']

    _logger.info(
        f"[RandomRecipe] {len(qkvo_attn)} qkvo_split + {len(head_attn)} head attn "
        f"+ {len(mlp_modules)} MLP | target_pr={target_pr:.3f} | seed={random_seed} | mode={auto_recipe_target}"
    )

    # ---- total original parameter count ----
    total_orig = (sum(_attn_params_original(m) for _, m, _, _ in attn_modules) +
                  sum(_mlp_params_original(m)  for _, m in mlp_modules))
    target_remaining = total_orig * (1.0 - target_pr)

    # ---- position weight (boundary protection) ----
    def _pos_w(idx, total):
        if total <= 1:
            return 1.0
        w = 1.0 - position_lambda * (
            np.exp(-idx / position_tau) + np.exp(-(total - 1 - idx) / position_tau)
        )
        return max(0.1, w)

    # ---- generate random scores ----
    qkvo_random_scores = []
    for i, (name, _, _, _) in enumerate(qkvo_attn):
        s = np.random.uniform(0.0, 1.0)
        pw = _pos_w(i, len(qkvo_attn))
        qkvo_random_scores.append(s * pw)
        _logger.info(f"  [RandomScore] {name} (attn) raw={s:.4f} pw={pw:.3f} combined={s*pw:.4f}")

    mlp_random_scores = []
    for i, (name, _) in enumerate(mlp_modules):
        s = np.random.uniform(0.0, 1.0)
        pw = _pos_w(i, len(mlp_modules))
        mlp_random_scores.append(s * pw)
        _logger.info(f"  [RandomScore] {name} (mlp) raw={s:.4f} pw={pw:.3f} combined={s*pw:.4f}")

    # ---- bisection: mode-dependent remaining-params function ----
    if auto_recipe_target == 'mlp':
        attn_fixed_remaining = (
            sum(_attn_params_qkvo_split(m, 0.0, pv) for _, m, _, pv in qkvo_attn) +
            sum(_attn_params_original(m)             for _, m, _, _ in head_attn)
        )
        head_attn_fixed = sum(_attn_params_original(m) for _, m, _, _ in head_attn)
        _logger.info(f"[RandomRecipe] mode=mlp | attn fixed remaining={attn_fixed_remaining:,}")

        def _total_remaining(k):
            rem = attn_fixed_remaining
            for i, (_, module) in enumerate(mlp_modules):
                pr_i = float(np.clip(k * mlp_random_scores[i], pr_min, pr_max))
                rem += _mlp_params_after_folding(module, pr_i)
            return rem

    elif auto_recipe_target == 'attn_qk_mlp':
        head_attn_fixed = sum(_attn_params_original(m) for _, m, _, _ in head_attn)
        _logger.info(f"[RandomRecipe] mode=attn_qk_mlp | head_attn fixed={head_attn_fixed:,}")

        def _total_remaining(k):
            rem = head_attn_fixed
            for i, (_, module, _, _) in enumerate(qkvo_attn):
                pr_i = float(np.clip(k * qkvo_random_scores[i], pr_min, pr_max))
                rem += _attn_params_qkvo_split(module, pr_head=pr_i, pr_vo=0.0)
            for i, (_, module) in enumerate(mlp_modules):
                pr_i = float(np.clip(k * mlp_random_scores[i], pr_min, pr_max))
                rem += _mlp_params_after_folding(module, pr_i)
            return rem

    else:  # attn_vo_mlp
        head_attn_fixed = sum(_attn_params_original(m) for _, m, _, _ in head_attn)
        _logger.info(f"[RandomRecipe] mode=attn_vo_mlp | head_attn fixed={head_attn_fixed:,}")

        def _total_remaining(k):
            rem = head_attn_fixed
            for i, (_, module, _, _) in enumerate(qkvo_attn):
                pr_i = float(np.clip(k * qkvo_random_scores[i], pr_min, pr_max))
                rem += _attn_params_qkvo_split(module, pr_head=0.0, pr_vo=pr_i)
            for i, (_, module) in enumerate(mlp_modules):
                pr_i = float(np.clip(k * mlp_random_scores[i], pr_min, pr_max))
                rem += _mlp_params_after_folding(module, pr_i)
            return rem

    # ---- run bisection ----
    k_lo, k_hi = 0.0, 10.0
    if _total_remaining(k_hi) > target_remaining:
        k_hi = 100.0

    if _total_remaining(0.0) <= target_remaining:
        _logger.warning("[RandomRecipe] Even pr_min exceeds budget; setting k=0.")
        k_final = 0.0
    elif _total_remaining(100.0) > target_remaining:
        _logger.warning("[RandomRecipe] Even pr_max insufficient; setting k=100.")
        k_final = 100.0
    else:
        for _ in range(max_bisect_iters):
            k_mid = (k_lo + k_hi) / 2.0
            if _total_remaining(k_mid) > target_remaining:
                k_lo = k_mid
            else:
                k_hi = k_mid
            if (k_hi - k_lo) < bisect_tol:
                break
        k_final = (k_lo + k_hi) / 2.0

    # ---- build recipe ----
    recipe = {}
    actual_remaining = head_attn_fixed if auto_recipe_target != 'mlp' else (
        sum(_attn_params_qkvo_split(m, 0.0, pv) for _, m, _, pv in qkvo_attn) +
        sum(_attn_params_original(m)             for _, m, _, _ in head_attn)
    )

    # head_attn: always fixed pr=0
    for name, _, _, _ in head_attn:
        recipe[name] = {'pr': 0.0}
        _logger.info(f"  [Recipe] {name} (head_attn) pr=0.0 [fixed]")

    # qkvo_split attention
    attn_pr_map = {}
    if auto_recipe_target == 'mlp':
        for name, module, _, pv in qkvo_attn:
            recipe[name] = {'pr': 0.0}
            actual_remaining += _attn_params_qkvo_split(module, 0.0, pv)
            _logger.info(f"  [Recipe] {name} (qkvo_split) pr=0.0 pr_vo={pv:.4f} [fixed]")
    elif auto_recipe_target == 'attn_qk_mlp':
        for i, (name, module, _, _) in enumerate(qkvo_attn):
            pr_i = round(float(np.clip(k_final * qkvo_random_scores[i], pr_min, pr_max)), 4)
            recipe[name] = {'pr': pr_i}
            attn_pr_map[name] = pr_i
            actual_remaining += _attn_params_qkvo_split(module, pr_head=pr_i, pr_vo=0.0)
            _logger.info(f"  [Recipe] {name} (qkvo_split) pr_head={pr_i:.4f}")
    else:  # attn_vo_mlp
        for i, (name, module, _, _) in enumerate(qkvo_attn):
            pr_i = round(float(np.clip(k_final * qkvo_random_scores[i], pr_min, pr_max)), 4)
            recipe[name] = {'pr': 0.0, 'pr_vo': pr_i}
            attn_pr_map[name] = pr_i
            actual_remaining += _attn_params_qkvo_split(module, pr_head=0.0, pr_vo=pr_i)
            _logger.info(f"  [Recipe] {name} (qkvo_split) pr_vo={pr_i:.4f}")

    # MLP
    for i, (name, module) in enumerate(mlp_modules):
        pr_i = round(float(np.clip(k_final * mlp_random_scores[i], pr_min, pr_max)), 4)
        recipe[name] = {'pr': pr_i}
        actual_remaining += _mlp_params_after_folding(module, pr_i)
        _logger.info(f"  [Recipe] {name} (mlp) pr={pr_i:.4f}")

    # ---- verify actual vs target compression rate ----
    actual_pr = 1.0 - actual_remaining / total_orig
    _logger.info(
        f"[RandomRecipe] Achieved pr={actual_pr:.4f} (target={target_pr:.4f}), "
        f"remaining={actual_remaining:,} / {total_orig:,}"
    )

    # ---- write attn compression rates back to config ----
    qkvo_module_names = [n for n, _, _, _ in qkvo_attn]
    if auto_recipe_target == 'attn_vo_mlp':
        orig_num_heads_map = {
            n: (m.num_key_value_heads if m.num_key_value_groups > 1 else m.num_heads)
            for n, m, _, _ in qkvo_attn
        }
        _reset_config_num_channels(model_config_path, qkvo_module_names, orig_num_heads_map)
        if attn_pr_map:
            _update_config_attn_vo(model_config_path, attn_pr_map)
    elif auto_recipe_target == 'attn_qk_mlp':
        if attn_pr_map:
            _update_config_attn_qk(model_config_path, attn_pr_map)
        _reset_config_pr_vo(model_config_path, qkvo_module_names)
    else:  # mlp
        orig_num_heads_map = {
            n: (m.num_key_value_heads if m.num_key_value_groups > 1 else m.num_heads)
            for n, m, _, _ in qkvo_attn
        }
        _reset_config_num_channels(model_config_path, qkvo_module_names, orig_num_heads_map)
        _reset_config_pr_vo(model_config_path, qkvo_module_names)

    _logger.info(f"[RandomRecipe] Recipe built: {len(recipe)} entries.")
    return recipe

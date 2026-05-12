import sys
import os
# Prioritize local transformers copy over installed package
_local_transformers = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'transformers')
if os.path.isdir(_local_transformers) and _local_transformers not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import torch
import os
import argparse
import logging
from datetime import datetime

import models
from models import llm_models, llm_models_hf_path
from utils import compare_models, count_parameters
import core
from transformers import AutoTokenizer
from llmeval import eval_ppl, interactive_eval


def setup_logger(args, model_profile_str):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f'{args.result_path}/{model_profile_str}'
    os.makedirs(log_dir, exist_ok=True)
    log_suffix = getattr(args, 'log_suffix', '') or ''
    log_file = f'{log_dir}/log_{timestamp}{log_suffix}.txt'

    logger = logging.getLogger('model_folding')
    logger.setLevel(logging.DEBUG)
    logger.handlers = []

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    logger.addHandler(console_handler)

    return logger, log_file


def main():
    parser = argparse.ArgumentParser(description='LLM Model Folding')
    parser.add_argument('--result_path', default='result', type=str)
    parser.add_argument('--model', '-m', default='llama_2_7b_hf', type=str,
                        choices=llm_models, help='LLM model name')
    parser.add_argument('--gpus', default=0, type=int)
    parser.add_argument('--model_perm_config_path', default='./config/llama_2_7b_hf_perm.json', type=str)
    parser.add_argument('--matching_method', default='weight_clustering', type=str)
    parser.add_argument('--weight_clustering_method', default='weight_clustering_on_the_fly', type=str,
                        choices=['weight_clustering', 'weight_clustering_on_the_fly'])
    parser.add_argument('--pr', default=0.2, type=float,
                        help='Global pruning rate (0~1). Used as uniform compression rate when no '
                             'llm_recipe is configured. If a recipe exists for the model, the recipe '
                             'takes precedence for per-layer rates.')
    parser.add_argument('--auto_recipe', action='store_true',
                        help='Compute non-uniform per-layer compression rates automatically '
                             'based on weight foldability (data-free). Overrides llm_recipe. '
                             'Uses --pr as the global target compression rate.')
    parser.add_argument('--uniform_recipe', action='store_true',
                        help='Build a uniform recipe where every layer gets the same compression '
                             'rate (--pr). Works with --auto_recipe_target to control which '
                             'components are compressed (mlp / attn_qk_mlp / attn_vo_mlp). '
                             'Overrides llm_recipe. Mutually exclusive with --auto_recipe.')
    parser.add_argument('--random_recipe', action='store_true',
                        help='Build a random recipe for ablation study. Random scores are '
                             'sampled from Uniform(0,1) with boundary protection. Bisection '
                             'ensures global compression rate matches target. Mutually exclusive '
                             'with --auto_recipe and --uniform_recipe.')
    parser.add_argument('--random_seed', default=42, type=int,
                        help='Random seed for random_recipe. Default: 42.')
    parser.add_argument('--random_pr_min', default=0.02, type=float,
                        help='Minimum per-layer compression rate for random recipe. Default: 0.02.')
    parser.add_argument('--random_pr_max', default=0.60, type=float,
                        help='Maximum per-layer compression rate for random recipe. Default: 0.60.')
    parser.add_argument('--auto_recipe_pr_min', default=0.02, type=float,
                        help='Minimum per-layer compression rate for auto recipe. Default: 0.02.')
    parser.add_argument('--auto_recipe_pr_max', default=0.60, type=float,
                        help='Maximum per-layer compression rate for auto recipe. Default: 0.60.')
    parser.add_argument('--auto_recipe_attn_head_pr_max', default=0.0, type=float,
                        help='Max head-count compression rate for qkvo_split attention layers. '
                             '0.0 (default) = head count not compressed. '
                             'e.g. 0.25 allows up to 25%% head reduction per layer.')
    parser.add_argument('--auto_recipe_alpha', default=0.7, type=float,
                        help='Foldability score weight for effective rank (log-normalized). Default: 0.7.')
    parser.add_argument('--auto_recipe_beta', default=0.0, type=float,
                        help='Foldability score weight for cosine similarity. '
                             'LLM weights are nearly orthogonal so this is usually 0. Default: 0.0.')
    parser.add_argument('--auto_recipe_gamma', default=0.3, type=float,
                        help='Foldability score weight for singular value energy concentration. Default: 0.3.')
    parser.add_argument('--auto_recipe_target', default='mlp', type=str,
                        choices=['mlp', 'attn_qk_mlp', 'attn_vo_mlp'],
                        help='Which components to compress non-uniformly. '
                             '"mlp": only MLP layers (default, original behaviour). '
                             '"attn_qk_mlp": MLP + attention head-count jointly. '
                             '"attn_vo_mlp": MLP + attention V/O row-dim jointly.')
    parser.add_argument('--repair', nargs='*', default=None,
                        help='Post-merge repair strategies to enable. Pass one or more names: '
                             'energy_preserving, rms_norm_scale, svd_error_compensation, '
                             'adjacent_layer_scale, output_energy_compensation. '
                             'Pass --repair with no args to enable all. Omit to disable all.')
    parser.add_argument('--repair_svd_rank', default=32, type=int,
                        help='Number of singular values for SVD error compensation (scheme 3). Default: 32.')
    parser.add_argument('--repair_scale_clip', default=3.0, type=float,
                        help='Max scale factor for output energy compensation (scheme 5). Default: 3.0.')
    parser.add_argument('--zero_shot_eval', action='store_true')
    parser.add_argument('--goemotions_eval', action='store_true',
                        help='Evaluate model on GoEmotions dataset for fine-grained emotion recognition')
    parser.add_argument('--interactive_eval', action='store_true')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--use_raw_weight', action='store_true',
                        help='Use raw weight values directly for clustering instead of statistical features. '
                             'For ablation study.')
    parser.add_argument('--log_suffix', default='', type=str,
                        help='Suffix to append to log filename for experiment identification. E.g., "_raw_weight".')
    parser.add_argument('--c4_data_path', default=None, type=str,
                        help='Path to local C4 dataset directory. If not specified, will use HuggingFace Hub or cache.')

    args = parser.parse_args()

    model_profile_str = f'{args.model}_wikitext2'
    logger, log_file = setup_logger(args, model_profile_str)

    logger.info(f'Folding model: {model_profile_str}')
    logger.info(f'Matching method: {args.matching_method}')
    logger.info(f'Weight clustering method: {args.weight_clustering_method}')
    logger.info(f'Global pruning rate: {args.pr}')

    # Configure repair strategies
    from core.weight_clustering_utils import POST_MERGE_REPAIRS
    if args.repair is None:
        # --repair not passed: disable all
        for r in POST_MERGE_REPAIRS:
            r['enabled'] = False
        logger.info('Post-merge repair: disabled')
    elif len(args.repair) == 0:
        # --repair with no args: enable all
        for r in POST_MERGE_REPAIRS:
            r['enabled'] = True
        logger.info('Post-merge repair: all strategies enabled')
    else:
        # --repair name1 name2 ...: enable specified strategies
        enabled_names = set(args.repair)
        for r in POST_MERGE_REPAIRS:
            r['enabled'] = r['name'] in enabled_names
        logger.info(f"Post-merge repair: {[r['name'] for r in POST_MERGE_REPAIRS if r['enabled']]}")

    os.makedirs(args.result_path, exist_ok=True)

    device = torch.device(f"cuda:{args.gpus}" if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')

    time_start = time.time()
    logger.info(f'Start time: {time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time_start))}')

    # Load model
    model_name = llm_models_hf_path[args.model]
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    logger.info(f'Loading model: {model_name}')
    model_load_start = time.time()
    model1 = models.__dict__[args.model]()
    model1.eval()
    model1.to(device)
    logger.info(f'Model loaded. Time: {time.time() - model_load_start:.2f} seconds')
    logger.info(f'Model parameters: {count_parameters(model1)}')
    num_params_original_model = count_parameters(model1)

    if args.pr !=0:
        # Dynamic recipe generation based on command-line flags
        llm_recipe = None
        if sum([args.auto_recipe, args.uniform_recipe, args.random_recipe]) > 1:
            raise ValueError('--auto_recipe, --uniform_recipe, and --random_recipe are mutually exclusive.')
        if args.auto_recipe:
            from core.auto_recipe import compute_auto_recipe
            auto_cache_dir = os.path.join(args.result_path, 'auto_recipe_cache')
            logger.info(f'Auto recipe: computing non-uniform compression rates '
                        f'(target_pr={args.pr}, pr_min={args.auto_recipe_pr_min}, '
                        f'pr_max={args.auto_recipe_pr_max}, cache_dir={auto_cache_dir}) ...')
            auto_t0 = time.time()
            llm_recipe = compute_auto_recipe(
                model1,
                model_config_path=args.model_perm_config_path,
                target_pr=args.pr,
                pr_min=args.auto_recipe_pr_min,
                pr_max=args.auto_recipe_pr_max,
                alpha=args.auto_recipe_alpha,
                beta=args.auto_recipe_beta,
                gamma=args.auto_recipe_gamma,
                auto_recipe_target=args.auto_recipe_target,
                cache_dir=auto_cache_dir,
                model_path=model_name,
            )
            logger.info(f'Auto recipe computed in {time.time() - auto_t0:.1f}s. '
                        f'Layers: {len(llm_recipe)}')
        elif args.uniform_recipe:
            from core.auto_recipe import compute_uniform_recipe
            logger.info(f'Uniform recipe: all layers pr={args.pr}, '
                        f'mode={args.auto_recipe_target}')
            llm_recipe = compute_uniform_recipe(
                model1,
                model_config_path=args.model_perm_config_path,
                target_pr=args.pr,
                auto_recipe_target=args.auto_recipe_target,
            )
            logger.info(f'Uniform recipe built. Layers: {len(llm_recipe)}')
        elif args.random_recipe:
            from core.auto_recipe import compute_random_recipe
            logger.info(f'Random recipe: seed={args.random_seed}, '
                        f'target_pr={args.pr}, mode={args.auto_recipe_target}')
            llm_recipe = compute_random_recipe(
                model1,
                model_config_path=args.model_perm_config_path,
                target_pr=args.pr,
                pr_min=args.random_pr_min,
                pr_max=args.random_pr_max,
                random_seed=args.random_seed,
                auto_recipe_target=args.auto_recipe_target,
            )
            logger.info(f'Random recipe built. Layers: {len(llm_recipe)}')
        else:
            logger.info(f'No recipe specified, using uniform global pruning rate pr={args.pr}.')

        pr = args.pr
        save_path = f'{args.result_path}/{model_profile_str}/weight_matching'
        os.makedirs(save_path, exist_ok=True)

        logger.info(f'Start weight clustering with method: {args.weight_clustering_method}')
        clustering_start = time.time()

        # Build repair_kwargs from args
        repair_kwargs = {
            'svd_error_compensation': {'svd_rank': args.repair_svd_rank},
            'output_energy_compensation': {'scale_clip': args.repair_scale_clip},
        }

        if args.weight_clustering_method == 'weight_clustering':
            model2, model_graph, final_module_name = core.weight_clustering(
                model1, device=device, pairing_rate=pr,
                save_path=save_path, verbose=args.verbose,
                model_config_path=args.model_perm_config_path,
                isllm=True, llm_recipe=llm_recipe,
                repair_kwargs=repair_kwargs,
                use_raw_weight=args.use_raw_weight)
        else:
            model2, model_graph, final_module_name = core.weight_clustering_on_the_fly(
                model1, device=device, pairing_rate=pr,
                save_path=None, verbose=args.verbose,
                model_config_path=args.model_perm_config_path,
                isllm=True, llm_recipe=llm_recipe,
                repair_kwargs=repair_kwargs,
                use_raw_weight=args.use_raw_weight)

        logger.info(f'Weight clustering completed. Time: {time.time() - clustering_start:.2f} seconds')

        flag, msg = compare_models(model1, model2)
        logger.info(f'After folding, are model1 and model2 the same model: {flag} {msg}')
    else:
        model2 = model1


    num_params_folded = count_parameters(model2)
    logger.info(f'Number of params in original model: {num_params_original_model}')
    logger.info(f'Number of params in folded model: {num_params_folded}')
    logger.info(f'Sparsity: {1 - num_params_folded / num_params_original_model:.4f}')

    logger.info("Folded model's performance:")
    ppl_start = time.time()
    ppl_test_wikitext = eval_ppl(model2.to(device), tokenizer, device=device)
    logger.info(f'\twikitext2 perplexity of folded model: {ppl_test_wikitext}')
    
    from llmeval import eval_ppl_c4
    ppl_test_c4 = eval_ppl_c4(model2.to(device), tokenizer, device=device, 
                             data_files_path=args.c4_data_path)
    logger.info(f'\tc4 perplexity of folded model: {ppl_test_c4}')
    logger.info(f'PPL evaluation time: {time.time() - ppl_start:.2f} seconds')

    # model_save_start = time.time()
    # model2.save_pretrained(f'{save_path}/model_folded')
    # torch.save(model2.state_dict(), f'{save_path}/model_folded/pytorch_model.bin')
    # logger.info(f'Folded LLM model saved to {save_path}/model_folded')
    # logger.info(f'Model save time: {time.time() - model_save_start:.2f} seconds')

    if args.interactive_eval:
        logger.info("Starting interactive evaluation")
        interactive_eval(model2, tokenizer, device)

    # task_list=["boolq", "rte", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa", "sst", "toxigen","ethics_virtue",  "crows_pairs_english_gender", "crows_pairs_english_race_color","crows_pairs_english_religion"],
   

    if args.zero_shot_eval:
        from llmeval import eval_zero_shot
        zero_shot_start = time.time()
        zero_shot_result = eval_zero_shot(
            model_name, model2, tokenizer,
            task_list=["boolq", "rte", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa"],
            num_fewshot=0, use_accelerate=False, add_special_tokens=False)
        logger.info("Zero-shot evaluation results:")
        logger.info(str(zero_shot_result))
        logger.info(f'Zero-shot evaluation time: {time.time() - zero_shot_start:.2f} seconds')

    if args.goemotions_eval:
        from llmeval import eval_goemotions
        goemotions_start = time.time()
        logger.info("Starting GoEmotions evaluation...")
        
        # 评估简化版（单标签）
        try:
            goemotions_result = eval_goemotions(
                model_name=model_name,
                model=model2,
                tokenizer=tokenizer,
                task_name="goemotions",
                num_fewshot=0,
                limit=None,
                device=device
            )
            logger.info("GoEmotions evaluation results (simplified - single label):")
            logger.info(str(goemotions_result))
        except Exception as e:
            logger.error(f"GoEmotions evaluation failed: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
        
        logger.info(f'GoEmotions evaluation time: {time.time() - goemotions_start:.2f} seconds')

    logger.info("Done")
    logger.info(f'Total time: {time.time() - time_start:.2f} seconds')


if __name__ == '__main__':
    main()

"""
LLM Evaluation Utilities
=======================

This module provides utilities for evaluating Large Language Models (LLMs), including:
- Perplexity evaluation on WikiText-2 dataset
- Zero-shot evaluation on various NLP tasks (BoolQ, Winogrande, ARC)
- Interactive evaluation mode for manual testing

Originally forked from: https://github.com/locuslab/wanda/blob/main/lib/eval.py

Functions:
    - eval_ppl: Evaluate perplexity on WikiText-2
    - eval_ppl_wikitext: Core perplexity evaluation logic
    - eval_ppl_wikitext_train: Perplexity evaluation for training data
    - eval_zero_shot: Zero-shot evaluation on multiple tasks
    - interactive_eval: Interactive mode for manual model testing

Author: Dong Wang (dong.wang@tugraz.at)
Date: 2024-01-30
"""

# Import necessary modules
import time
import torch
import torch.nn as nn

# Import get_loaders function from llmdata module within the same directory
from llmdata import get_loaders 

from collections import defaultdict
import fnmatch


# Function to evaluate perplexity (ppl) on a specified model and tokenizer
def eval_ppl(model, tokenizer, seqlen=2048, device=torch.device("cuda:0")):
    dataset = "wikitext2"
    _, testloader = get_loaders(dataset, seed=0, seqlen=seqlen, tokenizer=tokenizer)
    with torch.no_grad():
        ppl_test = eval_ppl_wikitext(model, testloader, seqlen, 1, device)
    return ppl_test


def eval_ppl_c4(model, tokenizer, seqlen=2048, device=torch.device("cuda:0"), data_files_path=None):
    """
    Evaluate perplexity on C4 validation set.
    
    Args:
        model: The model to evaluate
        tokenizer: Tokenizer object
        seqlen: Sequence length (default: 2048)
        device: Device to run evaluation on
        data_files_path: Optional path to local C4 dataset directory
    """
    from llmdata import get_c4
    _, valenc = get_c4(nsamples=0, seed=0, seqlen=seqlen, tokenizer=tokenizer, 
                      data_files_path=data_files_path)
    with torch.no_grad():
        ppl_test = eval_ppl_wikitext(model, valenc, seqlen, 1, device)
    return ppl_test

# Function to evaluate perplexity (ppl) specifically on the wikitext dataset
def eval_ppl_wikitext(model, testenc, seqlen=2048, bs=1, device=None):
    from tqdm import tqdm
    testenc = testenc.input_ids
    nsamples = testenc.numel() // seqlen
    nlls = []

    for i in tqdm(range(0, nsamples, bs), desc="Evaluating PPL", unit="sample"):
        j = min(i + bs, nsamples)
        inputs = testenc[:, (i * seqlen):(j * seqlen)].to(device)
        inputs = inputs.reshape(j - i, seqlen)

        lm_logits = model(inputs).logits

        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = inputs[:, 1:]

        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1))
        nlls.append(loss.float() * seqlen * (j - i))

    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * seqlen))
    torch.cuda.empty_cache()
    return ppl.item()



# Function to evaluate perplexity (ppl) specifically on the wikitext dataset
def eval_ppl_wikitext_train(model, trainloader, bs=1, device=None):
    # Get input IDs
    # testenc = testenc.input_ids

    # Calculate number of samples
    # nsamples = testenc.numel() // model.seqlen
    nsamples = len(trainloader)

    # List to store negative log likelihoods
    nlls = []
    print(f"nsamples {nsamples}")

    # Loop through each batch
    for i in range(0,nsamples,bs):
        # if i % 50 == 0:
        #     print(f"sample {i}")

        # Calculate end index
        j = min(i+bs, nsamples)

        # Prepare inputs and move to device
        # inputs = testenc[:,(i * model.seqlen):(j * model.seqlen)].to(device)
        inputs = trainloader[i][0].to(device)
        inputs = inputs.reshape(j-i, model.seqlen)

        # Forward pass through the model
        lm_logits = model(inputs).logits

        # Shift logits and labels for next token prediction
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = inputs[:, 1:]

        # Compute loss
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1))

        # Calculate negative log likelihood
        neg_log_likelihood = loss.float() * model.seqlen * (j-i)

        # Append to list of negative log likelihoods
        nlls.append(neg_log_likelihood)

    # Compute perplexity
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))

    # Empty CUDA cache to save memory
    torch.cuda.empty_cache()

    return ppl.item()


def eval_zero_shot(model_name, model, tokenizer, task_list=["boolq","winogrande","arc_challenge","arc_easy"], 
        num_fewshot=0, use_accelerate=False, add_special_tokens=False):
    from lm_eval import tasks, evaluator 
    # print(tasks.ALL_TASKS)
    def pattern_match(patterns, source_list):
        task_names = set()
        for pattern in patterns:
            for matching in fnmatch.filter(source_list, pattern):
                task_names.add(matching)
        return list(task_names)
    # task_names = pattern_match(task_list, tasks.ALL_TASKS)
    task_names = task_list
    model_args = f"pretrained={model_name},cache_dir=./llm_weights"
    limit = None 
    if "70b" in model_name or "65b" in model_name:
        limit = 2000
    if use_accelerate:
        model_args = f"pretrained={model_name},cache_dir=./llm_weights,use_accelerate=True"
    results = evaluator.simple_evaluate(
        model="hf-causal-experimental",
        model_args=model_args,
        tasks=task_names,
        num_fewshot=num_fewshot,
        batch_size=None,
        device=None,
        no_cache=True,
        limit=limit,
        description_dict={},
        decontamination_ngrams_path=None,
        check_integrity=False,
        pretrained_model=model,
        tokenizer=tokenizer, 
        add_special_tokens=add_special_tokens
    )

    return results


def eval_goemotions(model_name, model, tokenizer, task_name="goemotions", 
                   num_fewshot=0, limit=None, device=None):
    """
    Evaluate model on GoEmotions dataset for fine-grained emotion recognition.
    
    Args:
        model_name: HuggingFace model name/path
        model: PreTrainedModel object
        tokenizer: Tokenizer object
        task_name: Task name ("goemotions" or "goemotions_multilabel")
        num_fewshot: Number of few-shot examples
        limit: Limit number of samples (for quick testing)
        device: Device to run evaluation on
    
    Returns:
        dict: Evaluation results
    """
    from lm_eval import tasks, evaluator
    import torch
    
    print(f"\n{'='*70}")
    print(f"GoEmotions Evaluation - Task: {task_name}")
    print(f"{'='*70}")
    
    # 检查任务是否可用
    available_tasks = tasks.ALL_TASKS
    if task_name not in available_tasks:
        raise ValueError(f"Task '{task_name}' not found in available tasks. "
                        f"Available emotion-related tasks: {[t for t in available_tasks if 'emotion' in t.lower() or 'goemotion' in t.lower()]}")
    
    # 构建模型参数
    model_args = f"pretrained={model_name},cache_dir=./llm_weights"
    
    # 执行评估
    print(f"Starting evaluation with {num_fewshot}-shot learning...")
    if limit:
        print(f"Limited to {limit} samples for quick testing")
    
    results = evaluator.simple_evaluate(
        model="hf-causal-experimental",
        model_args=model_args,
        tasks=[task_name],
        num_fewshot=num_fewshot,
        batch_size=1,  # GoEmotions needs smaller batch size due to 27 classes
        device=str(device) if device else None,
        no_cache=True,
        limit=limit,
        description_dict={},
        decontamination_ngrams_path=None,
        check_integrity=False,
        pretrained_model=model,
        tokenizer=tokenizer,
        add_special_tokens=False
    )
    
    # 输出详细结果
    print("\n" + "="*70)
    print("GoEmotions Evaluation Results")
    print("="*70)
    
    if "results" in results:
        for task, metrics in results["results"].items():
            print(f"\nTask: {task}")
            print("-" * 70)
            for metric_name, value in metrics.items():
                if not metric_name.endswith("_stderr"):
                    print(f"  {metric_name}: {value:.4f}")
                else:
                    base_metric = metric_name.replace("_stderr", "")
                    if base_metric in metrics:
                        print(f"  {metric_name}: ±{value:.4f}")
    
    return results


def interactive_eval(model, tokenizer, device):
    print("\nEntering interactive evaluation mode. Type 'quit' to exit.")
    model.to(device)
    while True:
        user_input = input("Enter your prompt: ").strip()
        if user_input.lower() == 'quit':
            break
        inputs = tokenizer(user_input, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=100)
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("\nModel response:")
        print(response)
        print("\n" + "-"*50)
    model.cpu()
    torch.cuda.empty_cache()
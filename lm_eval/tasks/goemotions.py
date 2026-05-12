"""
GoEmotions: A Fine-grained Emotion Dataset
https://arxiv.org/abs/2005.07590

GoEmotions is a dataset of 58,000+ human-annotated Reddit comments labeled with 27 emotion categories.

Homepage: https://github.com/google-research/google-research/tree/master/goemotions
"""
import numpy as np
from lm_eval.base import rf, Task
from lm_eval.metrics import mean, f1_score

_CITATION = """
@article{demszky2020goemotions,
    title={GoEmotions: A Large-scale Dataset of Fine-Grained Emotions},
    author={Demszky, Dorottya and Movshovitz-Attias, Dana and Zou, James and Dai, Andrew and Garg, Nikhil and Jurafsky, Dan},
    journal={arXiv preprint arXiv:2005.07590},
    year={2020}
}
"""

# 27 种情感类别定义
EMOTION_LABELS = [
    "admiration", "amusement", "anger", "annoyance",
    "approval", "caring", "confusion", "curiosity",
    "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude",
    "grief", "joy", "love", "nervousness",
    "optimism", "pride", "realization", "relief",
    "remorse", "sadness", "surprise", "neutral"
]


class GoEmotions(Task):
    """GoEmotions 多类别情感分类任务（简化版 - 单标签）"""
    
    VERSION = 0
    DATASET_PATH = "go_emotions"
    DATASET_NAME = "simplified"  # 使用简化版本（单标签）
    
    def has_training_docs(self):
        return True
    
    def has_validation_docs(self):
        return True
    
    def has_test_docs(self):
        return True
    
    def training_docs(self):
        if self._training_docs is None:
            self._training_docs = list(self.dataset["train"])
        return self._training_docs
    
    def validation_docs(self):
        return self.dataset["validation"]
    
    def test_docs(self):
        return self.dataset["test"]
    
    def doc_to_text(self, doc):
        """构建评估提示"""
        return (
            f"Text: {doc['text']}\n"
            f"Question: What emotion does this text express? Choose from: "
            f"{', '.join(EMOTION_LABELS)}\n"
            f"Answer:"
        )
    
    def doc_to_target(self, doc):
        """获取正确答案"""
        # simplified 版本中，labels 是单个整数的列表，取第一个元素
        return " " + EMOTION_LABELS[doc["labels"][0]]
    
    def construct_requests(self, doc, ctx):
        """为每个情感类别构建请求"""
        requests = []
        for emotion in EMOTION_LABELS:
            ll, _ = rf.loglikelihood(ctx, f" {emotion}")
            requests.append(ll)
        return requests
    
    def process_results(self, doc, results):
        """处理评估结果"""
        # 找到概率最高的情感类别
        pred = np.argmax(results)
        gold = doc["labels"][0]
        
        return {
            "acc": pred == gold,
            "f1_macro": (gold, pred),
        }
    
    def higher_is_better(self):
        return {
            "acc": True,
            "f1_macro": True
        }
    
    def aggregation(self):
        return {
            "acc": mean,
            "f1_macro": lambda items: self._macro_f1(items)
        }
    
    @staticmethod
    def _macro_f1(items):
        """计算宏平均 F1 分数"""
        preds, golds = zip(*items)
        preds = np.array(preds)
        golds = np.array(golds)
        
        # 计算每个类别的 F1
        f1_scores = []
        for label in range(len(EMOTION_LABELS)):
            true_pos = np.sum((preds == label) & (golds == label))
            false_pos = np.sum((preds == label) & (golds != label))
            false_neg = np.sum((preds != label) & (golds == label))
            
            precision = true_pos / (true_pos + false_pos + 1e-8)
            recall = true_pos / (true_pos + false_neg + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            f1_scores.append(f1)
        
        return np.mean(f1_scores)


class GoEmotionsMultilabel(Task):
    """GoEmotions 多标签情感分类任务（完整版）"""
    
    VERSION = 0
    DATASET_PATH = "go_emotions"
    DATASET_NAME = "raw"  # 使用原始版本（多标签）
    
    def has_training_docs(self):
        return True
    
    def has_validation_docs(self):
        return True
    
    def has_test_docs(self):
        return True
    
    def training_docs(self):
        if self._training_docs is None:
            self._training_docs = list(self.dataset["train"])
        return self._training_docs
    
    def validation_docs(self):
        return self.dataset["validation"]
    
    def test_docs(self):
        return self.dataset["test"]
    
    def doc_to_text(self, doc):
        """构建评估提示"""
        return (
            f"Text: {doc['text']}\n"
            f"Question: What emotions does this text express? "
            f"List all applicable emotions from: {', '.join(EMOTION_LABELS)}\n"
            f"Answer:"
        )
    
    def doc_to_target(self, doc):
        """获取正确答案（多标签）"""
        # raw 版本中，labels 是一个列表
        emotion_names = [EMOTION_LABELS[label] for label in doc["labels"]]
        return " " + ", ".join(emotion_names)
    
    def construct_requests(self, doc, ctx):
        """为每个情感类别构建独立请求"""
        requests = []
        for emotion in EMOTION_LABELS:
            # 对每个情感进行二分类判断
            ll_yes, _ = rf.loglikelihood(ctx, f" {emotion}")
            ll_no, _ = rf.loglikelihood(ctx, " none")
            requests.append((ll_yes, ll_no))
        return requests
    
    def process_results(self, doc, results):
        """处理多标签评估结果"""
        gold_labels = set(doc["labels"])
        pred_labels = set()
        
        # 对每个情感类别进行阈值判断
        for i, (ll_yes, ll_no) in enumerate(results):
            if ll_yes > ll_no:
                pred_labels.add(i)
        
        # 计算指标
        tp = len(gold_labels & pred_labels)
        fp = len(pred_labels - gold_labels)
        fn = len(gold_labels - pred_labels)
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        # 准确率（完全匹配）
        exact_match = gold_labels == pred_labels
        
        return {
            "precision": precision,
            "recall": recall,
            "f1_micro": f1,
            "exact_match": exact_match
        }
    
    def higher_is_better(self):
        return {
            "precision": True,
            "recall": True,
            "f1_micro": True,
            "exact_match": True
        }
    
    def aggregation(self):
        return {
            "precision": mean,
            "recall": mean,
            "f1_micro": mean,
            "exact_match": mean
        }

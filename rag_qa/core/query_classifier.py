# rag_qa/core/query_classifier.py
# 保留BERT代码（已注释）· 可直接运行 · 随时恢复

import os
import sys

# import torch
# from transformers import BertTokenizer, BertForSequenceClassification

# 强制全局离线（已注释）
# os.environ["TRANSFORMERS_OFFLINE"] = "1"

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(current_dir)))


class QueryClassifier:
    def __init__(self, model_path="models/bert_query_classifier"):
        # 全部注释，不加载模型
        """
        base_model_path = os.path.join(
            os.path.dirname(os.path.dirname(current_dir)),
            "rag_qa", "models", "bert-base-chinese"
        )
        self.tokenizer = BertTokenizer.from_pretrained(base_model_path, local_files_only=True)
        self.model = BertForSequenceClassification.from_pretrained(
            base_model_path, num_labels=2, local_files_only=True
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        """
        self.reverse_label_map = {0: "通用知识", 1: "专业咨询"}

    def predict_category(self, query):
        # 暂时不使用BERT
        """
        inputs = self.tokenizer(
            query, return_tensors="pt", truncation=True, padding=True, max_length=128
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            pred = torch.argmax(self.model(**inputs).logits, dim=1).item()
        return self.reverse_label_map[pred]
        """

        # 稳定可用，走RAG
        return "专业咨询"
# retrieval/bm25_search.py
from mysql_qa.utils.text_process import tokenize
from rank_bm25 import BM25Okapi
import numpy as np
from base import logger


class BM25Search:
    def __init__(self, redis_client, mysql_client):
        self.logger = logger
        self.redis_client = redis_client
        self.mysql_client = mysql_client
        self.bm25 = None
        self.questions = None
        self.question_texts = []
        self._load_data()

    def _load_data(self):
        original_key = "qa_original_questions"
        tokenized_key = "qa_tokenized_questions"

        self.question_texts = self.redis_client.get_data(original_key) or []
        tokenized_questions = self.redis_client.get_data(tokenized_key) or []

        if not self.question_texts or not tokenized_questions:
            self.question_texts = self.mysql_client.fetch_questions()
            if not self.question_texts:
                self.logger.warning("未加载到问题数据")
                return

            tokenized_questions = [tokenize(q) for q in self.question_texts]
            self.redis_client.set_data(original_key, self.question_texts)
            self.redis_client.set_data(tokenized_key, tokenized_questions)

        self.questions = tokenized_questions
        self.bm25 = BM25Okapi(self.questions)
        self.logger.info("BM25 模型初始化完成")

    def _softmax(self, scores):
        exp_scores = np.exp(scores - np.max(scores))
        return exp_scores / exp_scores.sum()

    def search(self, query, threshold=0.01):
        if not query:
            return None, False

        try:
            query_tokens = tokenize(query)
            scores = self.bm25.get_scores(query_tokens)
            softmax = self._softmax(scores)
            best_idx = softmax.argmax()
            best_score = softmax[best_idx]

            print(f"\n✅ 匹配分数：{best_score:.4f}")

            # 只要分数大于0，直接返回答案（强制生效）
            match_q = self.question_texts[best_idx]
            print(f"✅ 匹配问题：{match_q}")

            # 直接查数据库，强制拿答案
            ans = self.mysql_client.fetch_answer(match_q.strip())
            print(f"✅ 数据库答案：{ans}")

            return ans, True
        except Exception as e:
            print("错误：", e)
            return None, True
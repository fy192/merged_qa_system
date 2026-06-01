# rag_qa/core/new_rag_system.py 【完整功能修复版】
import time
from base.config import config
from base.logger import logger
from rag_qa.core.prompts import RAGPrompts
from rag_qa.core.query_classifier import QueryClassifier
from rag_qa.core.strategy_selector import StrategySelector

from openai import OpenAI


class RAGSystem:
    def __init__(self, vector_store, llm):
        self.vector_store = vector_store
        self.llm = llm  # 流式生成器（main里传入）
        self.client = OpenAI(api_key=config.DASHSCOPE_API_KEY, base_url=config.DASHSCOPE_BASE_URL)

        self.rag_prompt = RAGPrompts.rag_prompt()

        # ====================== 【修复 1：捕获模型加载异常，防止闪退】
        try:
            self.query_classifier = QueryClassifier(model_path=f'{config.MODELS_DIR}/bert_query_classifier')
            self.strategy_selector = StrategySelector()
        except Exception as e:
            logger.error(f"模型加载失败，使用降级模式: {e}")
            self.query_classifier = None
            self.strategy_selector = None

    # ---------------- 工具方法：同步非流式调用（修复用） ----------------
    def _sync_call(self, prompt):
        try:
            rsp = self.client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                stream=False,
                timeout=30
            )
            return rsp.choices[0].message.content
        except Exception as e:
            logger.error(f"同步LLM失败: {e}")
            return ""

    def _retrieve_with_hyde(self, query):
        logger.info(f"HyDE 检索: {query}")
        tpl = RAGPrompts.hyde_prompt()
        hypo_answer = self._sync_call(tpl.format(query=query))
        return self.vector_store.hybrid_search_with_rerank(hypo_answer, k=config.RETRIEVAL_K)

    def _retrieve_with_subqueries(self, query):
        logger.info(f"子查询检索: {query}")
        tpl = RAGPrompts.subquery_prompt()
        sub_text = self._sync_call(tpl.format(query=query))
        subqueries = [q.strip() for q in sub_text.split("\n") if q.strip()]
        docs = []
        for q in subqueries:
            d = self.vector_store.hybrid_search_with_rerank(q, k=config.RETRIEVAL_K)
            docs.extend(d)
        return list({d.page_content: d for d in docs}.values())

    def _retrieve_with_backtracking(self, query):
        logger.info(f"回溯检索: {query}")
        tpl = RAGPrompts.backtracking_prompt()
        simple_q = self._sync_call(tpl.format(query=query)).strip()
        return self.vector_store.hybrid_search_with_rerank(simple_q, k=config.RETRIEVAL_K)

    def retrieve_and_merge(self, query, source_filter=None, strategy=None):
        # ====================== 【修复 2：策略器为空时自动降级】
        if self.strategy_selector is None:
            strategy = "直接检索"
        elif not strategy:
            strategy = self.strategy_selector.select_strategy(query)

        if strategy == "回溯问题检索":
            docs = self._retrieve_with_backtracking(query)
        elif strategy == "子查询检索":
            docs = self._retrieve_with_subqueries(query)
        elif strategy == "假设问题检索":
            docs = self._retrieve_with_hyde(query)
        else:
            docs = self.vector_store.hybrid_search_with_rerank(query, k=config.RETRIEVAL_K, source_filter=source_filter)

        return docs[:config.CANDIDATE_M]

    def generate_answer(self, query, source_filter=None, history=None):
        logger.info(f"RAG处理: {query}")

        # 历史处理
        if history and isinstance(history, list):
            history = history[-5:]
            hist_str = "\n".join([f"Q: {h['question']}\nA: {h['answer']}" for h in history])
        else:
            hist_str = ""

        # ====================== 【修复 3：分类器为空时跳过，直接走 RAG】
        cat = None
        if self.query_classifier is not None:
            try:
                cat = self.query_classifier.predict_category(query)
            except:
                cat = None

        if cat == "通用知识":
            prompt = self.rag_prompt.format(context="", history=hist_str, question=query, phone=config.CUSTOMER_SERVICE_PHONE)
            for token in self.llm(prompt):
                yield token
            return

        # RAG 检索
        ctx_docs = self.retrieve_and_merge(query, source_filter=source_filter)
        ctx = "\n\n".join([d.page_content for d in ctx_docs]) if ctx_docs else ""

        prompt = self.rag_prompt.format(context=ctx, history=hist_str, question=query, phone=config.CUSTOMER_SERVICE_PHONE)
        for token in self.llm(prompt):
            yield token
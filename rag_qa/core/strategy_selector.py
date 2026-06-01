# rag_qa/core/strategy_selector.py
# 检索策略选择器（LLM 动态选择）
# 可选策略：直接检索 / 假设问题检索(HyDE) / 子查询检索 / 回溯问题检索

import os
import sys
from langchain_core.prompts import PromptTemplate
from openai import OpenAI

# 路径修复
current_dir = os.path.dirname(os.path.abspath(__file__))
rag_qa_path = os.path.dirname(current_dir)
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)

from base.config import config
from base.logger import logger


class StrategySelector:
    def __init__(self):
        # 初始化大模型客户端
        self.client = OpenAI(
            api_key=config.DASHSCOPE_API_KEY,
            base_url=config.DASHSCOPE_BASE_URL
        )
        # 策略选择提示词
        self.strategy_prompt = self._get_strategy_prompt()

    def call_dashscope(self, prompt):
        """调用通义千问API"""
        try:
            completion = self.client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个策略选择助手，只返回策略名称，不返回任何其他内容"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1
            )
            return completion.choices[0].message.content.strip() if completion.choices else "直接检索"
        except Exception as e:
            logger.error(f"策略选择 LLM 调用失败: {e}")
            return "直接检索"

    def _get_strategy_prompt(self):
        """获取策略选择模板"""
        return PromptTemplate(
            template="""
你是一个智能助手，负责分析用户查询 {query}，并从以下四种检索增强策略中选择一个最适合的策略，直接返回策略名称，不需要解释过程。

以下是几种检索增强策略及其适用场景：

1. **直接检索：**
   描述：对用户查询直接进行检索，不进行任何增强处理。
   适用场景：查询意图明确，需要从知识库中检索特定信息。
   示例：AI 学科学费是多少？→ 直接检索

2. **假设问题检索（HyDE）：**
   描述：用 LLM 生成假设答案，再基于假设答案检索。
   适用场景：查询抽象，直接检索效果差。
   示例：人工智能在教育领域的应用有哪些？→ 假设问题检索

3. **子查询检索：**
   描述：复杂查询拆成多个子查询，分别检索再合并。
   适用场景：查询涉及多实体、多条件、多比较。
   示例：比较 Milvus 和 Zilliz Cloud 的优缺点 → 子查询检索

4. **回溯问题检索：**
   描述：把复杂问题简化为更基础、更容易检索的核心问题。
   适用场景：问题复杂、场景化强、需要简化意图。
   示例：100亿数据能存入 Milvus 吗？→ 回溯问题检索

根据用户查询 {query}，只返回最适合的策略名称，不要输出任何其他内容。
""",
            input_variables=["query"],
        )

    def select_strategy(self, query):
        """对外接口：选择检索策略"""
        prompt = self.strategy_prompt.format(query=query)
        strategy = self.call_dashscope(prompt)
        logger.info(f"策略选择 | 问题：{query} | 策略：{strategy}")
        return strategy


if __name__ == '__main__':
    selector = StrategySelector()
    test_query = "比较AI和JAVA的学习难度与就业前景"
    best_strategy = selector.select_strategy(test_query)
    print(f"测试问题：{test_query}")
    print(f"选择策略：{best_strategy}")
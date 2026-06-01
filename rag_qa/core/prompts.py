# rag_qa/core/prompts.py
# 提示词模板管理模块
# 作用：统一管理 RAG 系统所有的 Prompt 模板，便于维护和修改

# 导入 LangChain 提示词模板工具
from langchain_core.prompts import PromptTemplate


# ==============================
# RAG 提示词模板管理类
# 封装所有系统用到的提示词
# ==============================
class RAGPrompts:

    # ==============================
    # 1. 主 RAG 问答提示词（核心）
    # 功能：根据上下文 + 用户问题生成最终回答
    # ==============================
    @staticmethod
    def rag_prompt():
        """
        主问答模板（支持对话历史）
        - 有上下文就按上下文回答
        - 没有上下文就用模型知识回答
        - 无法回答时返回客服电话
        """
        return PromptTemplate(
            template="""  
            你是一个智能助手，帮助用户回答问题。请参考用户的助手的对话历史和上下文回答问题。
            如果提供了上下文，请基于上下文回答；如果没有上下文，请直接根据你的知识回答。  
            如果答案来源于检索到的文档，请在回答中说明。

            对话历史: {history}
            上下文: {context}  
            问题: {question}  

            如果无法回答，请回复：“信息不足，无法回答，请联系人工客服，电话：{phone}。”  
            回答:  
            """,
            input_variables=["context", "history", "question", "phone"],
        )

    # ==============================
    # 2. HyDE 假设答案生成模板
    # ==============================
    @staticmethod
    def hyde_prompt():
        return PromptTemplate(
            template="""  
            假设你是用户，想了解以下问题，请生成一个简短的假设答案：  
            问题: {query}  
            假设答案:  
            """,
            input_variables=["query"],
        )

    # ==============================
    # 3. 复杂问题拆分子查询模板
    # ==============================
    @staticmethod
    def subquery_prompt():
        return PromptTemplate(
            template="""  
            将以下复杂查询分解为多个简单子查询，每行一个子查询：  
            查询: {query}  
            子查询:  
            """,
            input_variables=["query"],
        )

    # ==============================
    # 4. 问题简化回溯模板
    # ==============================
    @staticmethod
    def backtracking_prompt():
        return PromptTemplate(
            template="""  
            将以下复杂查询简化为一个更简单的问题：  
            查询: {query}  
            简化问题:  
            """,
            input_variables=["query"],
        )
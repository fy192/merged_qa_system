import os
import sys
import argparse

# 路径修复（确保能找到 base 模块）
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from base.config import config
from base.logger import logger
from rag_qa.core.document_processor import process_documents
from rag_qa.core.vector_store import VectorStore
from rag_qa.core.rag_system import RAGSystem
from rag_qa.core.query_classifier import QueryClassifier
from openai import OpenAI


def main(query_mode=True, directory_path="data"):
    # 初始化 DashScope API 客户端
    client = None
    try:
        client = OpenAI(
            api_key=config.DASHSCOPE_API_KEY,
            base_url=config.DASHSCOPE_BASE_URL
        )
        logger.info("✅ LLM 客户端初始化成功")
    except Exception as e:
        logger.error(f"❌ 初始化 OpenAI 客户端失败: {e}")
        if query_mode:
            print("错误：无法初始化语言模型客户端，无法进入查询模式。")
            return

    # LLM 调用函数
    def call_dashscope(prompt):
        if not client:
            logger.error("LLM 客户端未初始化")
            return "错误: LLM 客户端不可用"
        try:
            completion = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个有用的助手."},
                    {"role": "user", "content": prompt},
                ]
            )
            if completion.choices:
                return completion.choices[0].message.content
            logger.error("LLM 返回空响应")
            return "错误：模型返回空结果"
        except Exception as e:
            logger.error(f"LLM 调用失败: {e}")
            return f"错误：调用模型失败 - {str(e)}"

    # 初始化向量库
    try:
        vector_store = VectorStore(
            collection_name=config.MILVUS_COLLECTION_NAME,
            host=config.MILVUS_HOST,
            port=config.MILVUS_PORT,
            database=config.MILVUS_DATABASE_NAME,
        )
        logger.info("✅ 向量库连接成功")
    except Exception as e:
        logger.error(f"❌ 向量库初始化失败: {e}")
        print("错误：无法连接向量数据库，程序退出。")
        return

    # ======================
    # 初始化意图分类器（BERT）
    # ======================
    try:
        classifier = QueryClassifier()
        logger.info("✅ 意图分类器初始化成功")
    except Exception as e:
        logger.error(f"❌ 意图分类器初始化失败: {e}")
        classifier = None

    # ======================
    # 模式1：数据入库
    # ======================
    if not query_mode:
        logger.info("📂 进入数据处理模式")
        total = 0
        for source in config.VALID_SOURCES:
            target_dir = os.path.join(directory_path, f"{source}_data")
            if not os.path.exists(target_dir):
                logger.warning(f"目录不存在: {target_dir}")
                continue

            logger.info(f"正在处理: {target_dir}")
            try:
                chunks = process_documents(
                    target_dir,
                    config.PARENT_CHUNK_SIZE,
                    config.CHILD_CHUNK_SIZE,
                    config.CHUNK_OVERLAP,
                )
                if chunks:
                    vector_store.add_documents(chunks)
                    total += len(chunks)
                    logger.info(f"✅ 处理完成，入库 {len(chunks)} 块")
            except Exception as e:
                logger.error(f"处理失败: {e}")
        logger.info(f"📊 全部数据处理完成，总入库: {total} 块")
        return

    # ======================
    # 模式2：交互式问答
    # ======================
    if not client:
        print("错误：查询模式需要 LLM 客户端")
        return

    try:
        rag_system = RAGSystem(vector_store, call_dashscope)
        logger.info("✅ RAG 系统初始化完成")
    except Exception as e:
        logger.error(f"❌ RAG 系统初始化失败: {e}")
        return

    valid_sources = config.VALID_SOURCES
    print("\n🚀 EduRAG 交互式查询系统已启动！")
    print(f"支持学科：{valid_sources}")
    print("输入 'exit' 退出\n")

    while True:
        query = input("\n请输入问题：").strip()
        if not query:
            continue
        if query.lower() == "exit":
            print("👋 再见！")
            break

        # ======================
        # 意图识别（智能路由）
        # ======================
        intent = "通用知识"
        if classifier:
            intent = classifier.predict_category(query)
        logger.info(f"🧠 用户意图分类: {intent}")
        print(f"✅ 识别意图: {intent}")

        source_filter = input(f"学科过滤 ({'/'.join(valid_sources)})，默认不过滤：").strip()
        if source_filter and source_filter not in valid_sources:
            print(f"⚠️ 无效学科，使用全局检索")
            source_filter = None

        print("⏳ 思考中...")
        try:
            # ======================
            # 智能路由：
            # 专业咨询 → RAG检索
            # 通用知识 → 直接LLM
            # ======================
            if intent == "专业咨询":
                ans = rag_system.generate_answer(query, source_filter=source_filter)
            else:
                ans = call_dashscope(query)

            print("-" * 50)
            print(f"🗨️ 问题：{query}")
            print(f"🤖 回答：{ans}")
            print("-" * 50)
        except Exception as e:
            logger.error(f"处理失败: {e}")
            print("❌ 服务异常，请稍后重试")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EduRAG 系统主程序")
    parser.add_argument("--data-processing", action="store_true", help="数据处理模式")
    parser.add_argument("--data-dir", default="./data", help="数据目录")
    args = parser.parse_args()
    main(query_mode=not args.data_processing, directory_path=args.data_dir)
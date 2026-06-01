# rag_qa/core/vector_store.py
# 小模型版：bge-small-zh-v1.5 + 国内镜像
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 国内镜像
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys

# 第三方库
from milvus_model.hybrid import BGEM3EmbeddingFunction
from pymilvus import MilvusClient, DataType, AnnSearchRequest, WeightedRanker
from langchain_core.documents import Document

# 项目基础模块
from base.config import config
from base.logger import logger

# ======================
# 修复路径
# ======================
local_path = os.path.abspath(os.path.dirname(__file__))
rag_qa_path = os.path.abspath(os.path.dirname(local_path))
project_root = os.path.dirname(rag_qa_path)
sys.path.insert(0, project_root)

# ==============================
# 向量库封装类（小模型版）
# ==============================
class VectorStore:
    def __init__(self,
                 collection_name=None,
                 host=None,
                 port=None,
                 database=None):
        # 1. 配置加载
        self.collection_name = collection_name or config.MILVUS_COLLECTION_NAME
        self.host = host or config.MILVUS_HOST
        self.port = port or config.MILVUS_PORT
        self.database = database or config.MILVUS_DATABASE_NAME
        self.logger = logger

        # 3. 设备自动适配
        import torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_fp16 = self.device != "cpu"

        # 4. 禁用重排序
        self.reranker = None
        self.logger.info("✅ 重排序已禁用，系统直接启动")

        # 5. 初始化 小模型 bge-small-zh-v1.5（国内镜像）
        try:
            # 关键：用小模型，不用m3
            self.embedding_function = BGEM3EmbeddingFunction(
                model_name_or_path="BAAI/bge-small-zh-v1.5",
                use_fp16=self.use_fp16,
                device=self.device
            )
            self.dense_dim = self.embedding_function.dim["dense"]
            self.logger.info(f"✅ bge-small-zh-v1.5 加载成功，向量维度：{self.dense_dim}")
        except Exception as e:
            self.logger.error(f"❌ 模型加载失败：{e}")
            raise

        # 6. Milvus 客户端
        try:
            self.client = MilvusClient(
                uri=f"http://{self.host}:{self.port}",
                db_name=self.database
            )
            self.logger.info(f"✅ Milvus 连接成功：{self.host}:{self.port}/{self.database}")
        except Exception as e:
            self.logger.error(f"❌ Milvus 连接失败：{e}")
            raise

        # 7. 初始化集合
        self._create_or_load_collection()

    # ==============================
    # 创建或加载 Milvus 集合
    # ==============================
    def _create_or_load_collection(self):
        if not self.client.has_collection(self.collection_name):
            self.logger.info(f"集合 {self.collection_name} 不存在，开始创建...")

            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
            schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=100)
            schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
            schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=self.dense_dim)
            schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
            schema.add_field(field_name="parent_id", datatype=DataType.VARCHAR, max_length=100)
            schema.add_field(field_name="parent_content", datatype=DataType.VARCHAR, max_length=65535)
            schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=50)
            schema.add_field(field_name="timestamp", datatype=DataType.VARCHAR, max_length=50)

            index_params = self.client.prepare_index_params()
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_index",
                index_type="IVF_FLAT",
                metric_type="IP",
                params={"nlist": 128}
            )
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_index",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={"drop_ratio_build": 0.2}
            )

            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params
            )
            self.logger.info(f"✅ 集合创建完成：{self.collection_name}")

        else:
            self.logger.info(f"✅ 集合已存在，直接加载：{self.collection_name}")

        self.client.load_collection(self.collection_name)

    # ==============================
    # 写入文档到向量库
    # ==============================
    def add_documents(self, documents):
        texts = [doc.page_content for doc in documents]
        self.logger.info(f"准备生成向量，文档数量：{len(texts)}")

        embeddings = self.embedding_function(texts)

        data = []
        for i, doc in enumerate(documents):
            doc_id = doc.metadata["id"]
            sparse_row = embeddings['sparse'][i]
            sparse_dict = {idx: val for idx, val in zip(sparse_row.indices, sparse_row.data)}

            data.append({
                "id": doc_id,
                "text": doc.page_content,
                "dense_vector": embeddings["dense"][i],
                "sparse_vector": sparse_dict,
                "parent_id": doc.metadata["parent_id"],
                "parent_content": doc.metadata["parent_content"],
                "source": doc.metadata.get("source", "unknown"),
                "timestamp": doc.metadata.get("timestamp", "unknown")
            })

        if data:
            self.client.upsert(
                collection_name=self.collection_name,
                data=data
            )
            self.logger.info(f"✅ 成功写入向量库：{len(data)} 条")

    # ==============================
    # 混合检索（无重排序）
    # ==============================
    def hybrid_search_with_rerank(self, query, k=config.RETRIEVAL_K, source_filter=None):
        query_embeddings = self.embedding_function([str(query)])
        dense_query_vector = query_embeddings["dense"][0]

        sparse_row = query_embeddings["sparse"][0]
        sparse_query_vector = {idx: val for idx, val in zip(sparse_row.indices, sparse_row.data)}

        filter_expr = f"source == '{source_filter}'" if source_filter else ""

        dense_req = AnnSearchRequest(
            data=[dense_query_vector],
            anns_field="dense_vector",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=k,
            expr=filter_expr
        )

        sparse_req = AnnSearchRequest(
            data=[sparse_query_vector],
            anns_field="sparse_vector",
            param={"metric_type": "IP", "params": {}},
            limit=k,
            expr=filter_expr
        )

        ranker = WeightedRanker(0.7, 1.0)

        results = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_req, sparse_req],
            ranker=ranker,
            limit=k,
            output_fields=["text", "parent_id", "parent_content", "source", "timestamp"]
        )[0]

        sub_chunks = [self._doc_from_hit(hit["entity"]) for hit in results]
        parent_docs = self._get_unique_parent_docs(sub_chunks)

        final_docs = parent_docs[:config.CANDIDATE_M]
        self.logger.info(f"最终返回父块数量：{len(final_docs)}")
        return final_docs

    # ==============================
    # 工具函数
    # ==============================
    def _doc_from_hit(self, hit):
        return Document(
            page_content=hit.get("text"),
            metadata={
                "parent_id": hit.get("parent_id"),
                "parent_content": hit.get("parent_content"),
                "source": hit.get("source"),
                "timestamp": hit.get("timestamp")
            }
        )

    def _get_unique_parent_docs(self, sub_chunks):
        parent_contents = set()
        unique_docs = []
        for chunk in sub_chunks:
            parent_content = chunk.metadata.get("parent_content", chunk.page_content)
            if parent_content and parent_content not in parent_contents:
                unique_docs.append(
                    Document(page_content=parent_content, metadata=chunk.metadata)
                )
                parent_contents.add(parent_content)
        return unique_docs
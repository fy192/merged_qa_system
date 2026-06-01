# base/config.py
import configparser
import os
import logging
from pathlib import Path

# 禁用 configparser 插值敏感字符警告
configparser._OLD_INTERPOLATION = configparser.BasicInterpolation

class Config:
    # 单例实例
    _instance = None

    def __new__(cls, config_file=None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_config(config_file)
        return cls._instance

    def _load_config(self, config_file):
        """加载配置：路径 → 环境变量 → config.ini → 默认值"""
        # 1. 项目根目录（自动适配，更稳）
        self.PROJECT_ROOT = Path(__file__).parent.parent.resolve()

        # 2. 目录路径（统一用 Path，避免拼接错误）
        self.LOG_DIR = self.PROJECT_ROOT / "logs"
        self.DATA_DIR = self.PROJECT_ROOT / "rag_qa" / "data"
        self.MODELS_DIR = self.PROJECT_ROOT / "rag_qa" / "models"
        self.EDU_DOCUMENT_LOADERS_DIR = self.PROJECT_ROOT / "rag_qa" / "edu_document_loaders"

        # 确保目录存在（自动建目录，不用手动 mkdir）
        for dir_path in [self.LOG_DIR, self.DATA_DIR, self.MODELS_DIR]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # 3. 配置文件路径
        if config_file is None:
            config_file = self.PROJECT_ROOT / "config.ini"
        self.config_path = Path(config_file)

        # 4. 读取 ini（指定编码，中文不乱码；严格模式提前报错）
        self.config = configparser.ConfigParser(
            interpolation=configparser.ExtendedInterpolation(),
            strict=True
        )
        loaded = self.config.read(self.config_path, encoding="utf-8")
        if not loaded:
            logging.warning(f"未找到配置文件或加载失败: {self.config_path}，将使用默认值")

        # -------------------------- MySQL --------------------------
        self.MYSQL_HOST = os.getenv("MYSQL_HOST", self.config.get("mysql", "host", fallback="localhost"))
        self.MYSQL_USER = os.getenv("MYSQL_USER", self.config.get("mysql", "user", fallback="edu_rag"))
        self.MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", self.config.get("mysql", "password", fallback="123456"))
        self.MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", self.config.get("mysql", "database", fallback="subjects_kg"))

        # -------------------------- Redis --------------------------
        self.REDIS_HOST = os.getenv("REDIS_HOST", self.config.get("redis", "host", fallback="localhost"))
        self.REDIS_PORT = int(os.getenv("REDIS_PORT", self.config.getint("redis", "port", fallback=6379)))
        self.REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", self.config.get("redis", "password", fallback="1234"))
        self.REDIS_DB = int(os.getenv("REDIS_DB", self.config.getint("redis", "db", fallback=0)))

        # -------------------------- Milvus --------------------------
        self.MILVUS_HOST = os.getenv("MILVUS_HOST", self.config.get("milvus", "host", fallback="localhost"))
        self.MILVUS_PORT = os.getenv("MILVUS_PORT", self.config.get("milvus", "port", fallback="19530"))
        self.MILVUS_DATABASE_NAME = os.getenv("MILVUS_DATABASE_NAME", self.config.get("milvus", "database_name", fallback="itcast"))
        self.MILVUS_COLLECTION_NAME = os.getenv("MILVUS_COLLECTION_NAME", self.config.get("milvus", "collection_name", fallback="edurag_xian_1"))

        # -------------------------- LLM（DashScope） --------------------------
        self.LLM_MODEL = self.config.get("llm", "model", fallback="qwen-plus")
        self.DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", self.config.get("llm", "dashscope_api_key", fallback=""))
        self.DASHSCOPE_BASE_URL = self.config.get("llm", "dashscope_base_url", fallback="https://dashscope.aliyuncs.com/compatible-mode/v1")

        # -------------------------- 检索参数 --------------------------
        self.PARENT_CHUNK_SIZE = self.config.getint("retrieval", "parent_chunk_size", fallback=1200)
        self.CHILD_CHUNK_SIZE = self.config.getint("retrieval", "child_chunk_size", fallback=300)
        self.CHUNK_OVERLAP = self.config.getint("retrieval", "chunk_overlap", fallback=50)
        self.RETRIEVAL_K = self.config.getint("retrieval", "retrieval_k", fallback=5)
        self.CANDIDATE_M = self.config.getint("retrieval", "candidate_m", fallback=2)

        # -------------------------- 应用配置 --------------------------
        # 安全地解析列表（不用 eval，避免注入风险）
        valid_sources_str = self.config.get("app", "valid_sources", fallback='["ai", "java", "test", "ops", "bigdata"]')
        self.VALID_SOURCES = [s.strip() for s in valid_sources_str.strip("[]").split(",") if s.strip()]
        self.CUSTOMER_SERVICE_PHONE = self.config.get("app", "customer_service_phone", fallback="12345678")

        # 日志文件
        self.LOG_FILE = self.LOG_DIR / "app.log"

# 全局单例，其他模块直接 import config 即可
config = Config()

if __name__ == "__main__":
    # 测试：运行此文件可验证配置是否正常加载
    print("=== 配置测试 ===")
    print("PROJECT_ROOT:", config.PROJECT_ROOT)
    print("MYSQL_USER:", config.MYSQL_USER)
    print("DASHSCOPE_API_KEY:", config.DASHSCOPE_API_KEY[:5] + "***" if config.DASHSCOPE_API_KEY else "未设置")
    print("VALID_SOURCES:", config.VALID_SOURCES)
    print("LOG_FILE:", config.LOG_FILE)
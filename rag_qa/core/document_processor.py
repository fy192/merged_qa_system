import os
from typing import List
from langchain_core.documents import Document
from base.logger import logger

# 导入自定义工具（你现在已经有这两个文件了）
from rag_qa.edu_text_spliter import ChineseRecursiveTextSplitter
from rag_qa.edu_document_loaders import OCRPDFLoader, OCRDOCLoader, OCRPPTLoader, OCRIMGLoader

# 文件类型 → 加载器 映射
LOADER_MAPPING = {
    ".pdf": OCRPDFLoader,     # PDF（含扫描版，支持OCR）
    ".docx": OCRDOCLoader,   # Word
    ".pptx": OCRPPTLoader,   # PPT
    ".jpg": OCRIMGLoader,    # 图片
    ".png": OCRIMGLoader,    # 图片
    ".jpeg": OCRIMGLoader,
    ".txt": None,
    ".md": None,
}

def load_document(file_path: str) -> List[Document]:
    """加载单个文档，支持OCR"""
    ext = os.path.splitext(file_path)[-1].lower()
    docs = []

    try:
        # 普通文本文件
        if ext in [".txt", ".md"]:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
            return [Document(page_content=text, metadata={"source": file_path})]

        # OCR 类文件
        if ext in LOADER_MAPPING and LOADER_MAPPING[ext]:
            loader = LOADER_MAPPING[ext](file_path)
            docs = loader.load()
            logger.info(f"OCR 加载成功：{file_path}")
            return docs

        logger.warning(f"不支持的文件类型：{file_path}")

    except Exception as e:
        logger.error(f"加载文件失败 {file_path}：{e}")

    return docs

def process_documents(
    dir_path: str,
    parent_chunk_size: int = 1024,
    child_chunk_size: int = 300,
    chunk_overlap: int = 100
) -> List[Document]:
    """
    批量处理文件夹下所有文档
    """
    all_docs = []

    if not os.path.exists(dir_path):
        logger.error(f"目录不存在：{dir_path}")
        return []

    for root, dirs, files in os.walk(dir_path):
        for file in files:
            file_path = os.path.join(root, file)
            docs = load_document(file_path)
            all_docs.extend(docs)

    if not all_docs:
        return []

    # 中文友好分块
    splitter = ChineseRecursiveTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=chunk_overlap
    )

    split_docs = splitter.split_documents(all_docs)
    logger.info(f"文档处理完成，共切分 {len(split_docs)} 块")
    return split_docs
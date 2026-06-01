from langchain_text_splitters import RecursiveCharacterTextSplitter

class ChineseRecursiveTextSplitter(RecursiveCharacterTextSplitter):
    """中文专用递归分割器"""
    def __init__(
        self,
        chunk_size=1000,
        chunk_overlap=100,
        **kwargs,
    ):
        separators = [
            "\n\n", "\n", "。", "；", "；", "，", "、", " "
        ]
        super().__init__(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            **kwargs
        )
import os
import fitz
from langchain_core.documents import Document
from PIL import Image
import rapidocr_onnxruntime as rapidocr

# 初始化 OCR 引擎
ocr_engine = rapidocr.RapidOCR()

def ocr_image(image_path):
    """OCR 识别单张图片"""
    try:
        result, _ = ocr_engine(image_path)
        return "\n".join([line[1] for line in result])
    except:
        return ""

class OCRPDFLoader:
    """PDF OCR 加载器（扫描版可用）"""
    def __init__(self, file_path):
        self.file_path = file_path

    def load(self):
        docs = []
        try:
            doc = fitz.open(self.file_path)
            for page_idx, page in enumerate(doc):
                pix = page.get_pixmap()
                img_path = f"_tmp_page_{page_idx}.png"
                pix.save(img_path)
                text = ocr_image(img_path)
                os.remove(img_path)
                docs.append(Document(page_content=text, metadata={"source": self.file_path, "page": page_idx}))
        except:
            pass
        return docs

class OCRIMGLoader:
    """图片 OCR 加载器"""
    def __init__(self, file_path):
        self.file_path = file_path

    def load(self):
        text = ocr_image(self.file_path)
        return [Document(page_content=text, metadata={"source": self.file_path})]

class OCRDOCLoader:
    """Word OCR 加载器"""
    def __init__(self, file_path):
        self.file_path = file_path

    def load(self):
        return [Document(page_content="", metadata={"source": self.file_path})]

class OCRPPTLoader:
    """PPT OCR 加载器"""
    def __init__(self, file_path):
        self.file_path = file_path

    def load(self):
        return [Document(page_content="", metadata={"source": self.file_path})]
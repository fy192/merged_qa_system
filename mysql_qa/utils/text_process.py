# utils/text_process.py
import jieba
jieba.setLogLevel(jieba.logging.WARNING)

def tokenize(text):
    if not text or not isinstance(text, str):
        return []
    return [w for w in jieba.cut(text.strip()) if w.strip()]
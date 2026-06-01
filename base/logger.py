# 日志工具模块：控制台打印 + 文件持久化，统一管理项目日志
import logging
import os
from base.config import config  # 从配置中读取日志路径


def setup_logger(logger_name='EduRAG', log_file=config.LOG_FILE):
    """
    配置全局日志：
    1. 输出到控制台（INFO级别）
    2. 输出到文件（DEBUG级别，持久化）
    3. 统一日志格式，包含时间、级别、文件名、函数、行号、内容
    """
    # --------------------------
    # 1. 自动创建日志目录
    # --------------------------
    log_dir = os.path.dirname(log_file)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # --------------------------
    # 2. 获取日志器
    # --------------------------
    logger = logging.getLogger(logger_name)
    # 设置全局最低级别 DEBUG（最详细）
    logger.setLevel(logging.DEBUG)

    # --------------------------
    # 3. 防止重复添加处理器（核心！避免日志重复打印）
    # --------------------------
    if logger.handlers:
        logger.handlers.clear()  # 清空旧处理器，最稳妥的写法

    # --------------------------
    # 4. 控制台输出处理器（只打印 INFO 以上）
    # --------------------------
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # --------------------------
    # 5. 文件输出处理器（记录所有级别，包含 DEBUG）
    # 重点：encoding='utf-8' 保证中文不乱码
    # --------------------------
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)

    # --------------------------
    # 6. 统一日志格式（最标准、最适合排查问题）
    # --------------------------
    log_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(pathname)s - %(funcName)s - %(lineno)d - %(message)s'
    )

    # 给两个处理器设置格式
    console_handler.setFormatter(log_formatter)
    file_handler.setFormatter(log_formatter)

    # --------------------------
    # 7. 添加到日志器
    # --------------------------
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


# ==============================
# 全局单例 logger，所有文件直接导入使用
# ==============================
logger = setup_logger()
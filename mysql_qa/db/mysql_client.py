# db/mysql_client.py
import pymysql
import pandas as pd
# 直接用全局单例 config，不再重复实例化！
from base import config, logger


class MySQLClient:
    def __init__(self):
        self.logger = logger
        try:
            # 🔥 优化点：全局 config 单例，只实例化一次
            self.connection = pymysql.connect(
                host=config.MYSQL_HOST,
                user=config.MYSQL_USER,
                password=config.MYSQL_PASSWORD,
                database=config.MYSQL_DATABASE,
                charset='utf8mb4'  # 🔥 优化：支持中文表情
            )
            self.cursor = self.connection.cursor()
            self.logger.info("✅ MySQL 连接成功")
        except pymysql.MySQLError as e:
            self.logger.error(f"❌ MySQL 连接失败: {e}")
            raise

    def create_table(self):
        create_table_query = '''
        CREATE TABLE IF NOT EXISTS jpkb (
            id INT AUTO_INCREMENT PRIMARY KEY,
            subject_name VARCHAR(100),
            question VARCHAR(2000),
            answer TEXT
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        '''
        try:
            self.cursor.execute(create_table_query)
            self.connection.commit()
            self.logger.info("✅ 表 jpkb 创建成功")
        except pymysql.MySQLError as e:
            self.logger.error(f"❌ 表创建失败: {e}")
            raise

    def insert_data(self, csv_path):
        try:
            data = pd.read_csv(csv_path, engine='python', on_bad_lines='skip')
            # 🔥 优化：自动兼容你的 CSV 表头（question/answer 或 问题/答案）
            for _, row in data.iterrows():
                subject = row.get('学科名称', 'AI学科')
                question = row.get('问题') or row.get('question')
                answer = row.get('答案') or row.get('answer')

                insert_query = """
                INSERT INTO jpkb (subject_name, question, answer)
                VALUES (%s, %s, %s)
                """
                self.cursor.execute(insert_query, (subject, question, answer))

            self.connection.commit()
            self.logger.info(f"✅ 成功插入 {len(data)} 条数据")
        except Exception as e:
            self.logger.error(f"❌ 数据插入失败: {e}")
            self.connection.rollback()
            raise

    def fetch_questions(self):
        try:
            self.cursor.execute("SELECT question FROM jpkb")
            results = self.cursor.fetchall()
            self.logger.info(f"✅ 成功获取 {len(results)} 个问题")
            return [res[0] for res in results]  # 🔥 优化：直接返回列表
        except pymysql.MySQLError as e:
            self.logger.error(f"❌ 查询问题失败: {e}")
            return []

    def fetch_answer(self, question):
        try:
            self.cursor.execute(
                "SELECT answer FROM jpkb WHERE question=%s",
                (question,)
            )
            result = self.cursor.fetchone()
            return result[0] if result else None
        except pymysql.MySQLError as e:
            self.logger.error(f"❌ 获取答案失败: {e}")
            return None

    def close(self):
        try:
            self.connection.close()
            self.logger.info("✅ MySQL 连接已安全关闭")
        except pymysql.MySQLError as e:
            self.logger.error(f"❌ 关闭连接失败: {e}")


if __name__ == '__main__':
    mysql_client = MySQLClient()
    mysql_client.create_table()
    # 🔥 优化：使用绝对路径，永远不报错
    import os
    csv_path = os.path.join(os.path.dirname(__file__), '../data/JP学科知识问答.csv')
    mysql_client.insert_data(csv_path)
    mysql_client.close()
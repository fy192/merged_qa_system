# mysql_qa/cache/redis_client.py
import redis
import json
from base import config, logger

class RedisClient:
    def __init__(self):
        self.logger = logger
        self.client = None
        try:
            self.client = redis.Redis(
                host=config.REDIS_HOST,
                port=config.REDIS_PORT,
                password=None,
                db=config.REDIS_DB,
                decode_responses=True,
                encoding="utf-8",
                protocol=2   # ✅ 强制用 RESP2，不发 HELLO，兼容 Redis 3.x
            )
            self.client.ping()
            self.logger.info("✅ Redis 连接成功")
        except Exception as e:
            self.logger.error(f"❌ Redis 连接失败: {e}")

    # 下面方法你原样保留即可
    def get_data(self, key):
        data = self.client.get(key) if self.client else None
        if data:
            try:
                return json.loads(data)
            except:
                return data
        return None

    def set_data(self, key, value, ex=3600):
        if not self.client:
            return
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        self.client.set(key, value, ex=ex)

    def get_answer(self, question):
        return self.get_data(f"answer:{question}")

    def get(self, key):
        return self.client.get(key) if self.client else None

    def set(self, key, value, ex=3600):
        if self.client:
            self.client.set(key, value, ex=ex)

    def delete(self, key):
        pass

    def close(self):
        pass
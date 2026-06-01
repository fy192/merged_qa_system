# 导入 FastAPI 相关模块，用于构建 API 和 WebSocket
from fastapi import FastAPI, WebSocket, HTTPException
# 导入 CORS 中间件，支持跨域请求
from fastapi.middleware.cors import CORSMiddleware
# 导入静态文件服务与文件响应
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
# 导入系统操作模块
import os
# 导入 Pydantic 模型，用于请求验证
from pydantic import BaseModel
# 导入异步事件循环模块
import asyncio
# 导入 JSON 处理模块
import json
# 导入 UUID 模块，生成唯一会话 ID
import uuid
# 导入类型注解模块
from typing import Optional
# 导入时间模块
import time
# 导入正则表达式模块
import re
# 导入你的问答系统
from new_main import IntegratedQASystem

# 创建 FastAPI 应用实例
app = FastAPI(title="问答系统API", description="集成MySQL和RAG的智能问答系统")

# 配置 CORS 跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 准备静态目录
os.makedirs("static", exist_ok=True)
# 挂载静态文件
app.mount("/static", StaticFiles(directory="static"), name="static")

# 全局问答系统（只初始化一次）
qa_system = IntegratedQASystem()

# 定义问候语
GREETING_PATTERNS = [
    {"pattern": r"^(你好|您好|hi|hello)", "response": "你好！我是黑马程序员，专注于为学生答疑解惑，很高兴为你服务！"},
    {"pattern": r"^(你是谁|您是谁|你叫什么|你的名字|who are you)", "response": "我是黑马程序员，你的智能学习助手！"},
    {"pattern": r"^(在吗|在不在|有人吗)", "response": "我在！随时为你解答问题！"},
    {"pattern": r"^(干嘛呢|你在干嘛|做什么)", "response": "我正在待命，随时为你解答 IT 学习相关的问题！"}
]

# ====================== 请求模型 ======================
class QueryRequest(BaseModel):
    query: str
    source_filter: Optional[str] = None
    session_id: Optional[str] = None

class QueryResponse(BaseModel):
    answer: str
    is_streaming: bool
    session_id: str
    processing_time: float

# ====================== 首页（返回聊天页面） ======================
@app.get("/")
async def root():
    return FileResponse("static/index.html")

# ====================== 会话管理 ======================
@app.post("/api/create_session")
async def create_session():
    session_id = str(uuid.uuid4())
    return {"session_id": session_id}

# ====================== 历史记录 ======================
@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    try:
        history = qa_system.get_session_history(session_id)
        return {"session_id": session_id, "history": history}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取历史记录失败: {str(e)}")

@app.delete("/api/history/{session_id}")
async def clear_history(session_id: str):
    success = qa_system.clear_session_history(session_id)
    if success:
        return {"status": "success", "message": "历史记录已清除"}
    else:
        raise HTTPException(status_code=500, detail="清除历史记录失败")

# ====================== 问候语判断 ======================
def check_greeting(query: str) -> Optional[str]:
    query_text = query.strip()
    for pattern_info in GREETING_PATTERNS:
        if re.match(pattern_info["pattern"], query_text, re.IGNORECASE):
            return pattern_info["response"]
    return None

# ====================== 非流式查询接口 ======================
@app.post("/api/query")
async def query(request: QueryRequest):
    start_time = time.time()
    session_id = request.session_id or str(uuid.uuid4())

    # 问候语
    greeting = check_greeting(request.query)
    if greeting:
        return {
            "answer": greeting,
            "is_streaming": False,
            "session_id": session_id,
            "processing_time": time.time() - start_time
        }

    # 调用问答系统
    full_answer = ""
    for token, is_end in qa_system.query(request.query, request.source_filter, session_id):
        full_answer += token

    return {
        "answer": full_answer,
        "is_streaming": False,
        "session_id": session_id,
        "processing_time": time.time() - start_time
    }

# ====================== 流式查询 WebSocket ======================
@app.websocket("/api/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            req = json.loads(data)
            query = req.get("query")
            source_filter = req.get("source_filter")
            session_id = req.get("session_id", str(uuid.uuid4()))
            start_time = time.time()

            # 问候语
            greet = check_greeting(query)
            if greet:
                await websocket.send_json({"type": "token", "token": greet})
                await websocket.send_json({
                    "type": "end",
                    "session_id": session_id,
                    "is_complete": True,
                    "processing_time": time.time() - start_time
                })
                continue

            # 流式回答
            for token, is_complete in qa_system.query(query, source_filter, session_id):
                if token:
                    await websocket.send_json({
                        "type": "token",
                        "token": token,
                        "session_id": session_id
                    })
                if is_complete:
                    await websocket.send_json({
                        "type": "end",
                        "session_id": session_id,
                        "is_complete": True,
                        "processing_time": time.time() - start_time
                    })
                await asyncio.sleep(0.01)

    except Exception as e:
        print("WebSocket 错误:", str(e))

# ====================== 系统接口 ======================
@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.get("/api/sources")
async def get_sources():
    return {"sources": qa_system.config.VALID_SOURCES}

# ====================== 启动 ======================
if __name__ == "__main__":
    import uvicorn
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 8080))
    uvicorn.run("app:app", host=host, port=port, reload=False)
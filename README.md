# merged_qa_system

基于 FastAPI + Milvus + MySQL + Redis 构建的混合检索 RAG 智能问答系统。

---

## Tech Stack

- FastAPI
- LangChain
- Milvus
- MySQL
- Redis
- BM25
- WebSocket
- RAGAS

---

## Features

- Hybrid Search
- FAQ + RAG 双链路
- WebSocket 流式输出
- 多轮对话记忆
- HyDE Query 优化
- RAGAS 自动评估

---

## System Architecture

```mermaid
flowchart TD

A[User Query] --> B[Hybrid Search]

B --> C1[BM25 FAQ Retrieval]
B --> C2[Milvus Vector Retrieval]

C1 --> D{Similarity Threshold}

D -->|High Score| E[FAQ Answer]

D -->|Low Score| F[RAG Pipeline]

C2 --> F

F --> G[Context Retrieval]

G --> H[LLM Generation]

H --> I[WebSocket Stream Output]

I --> J[Frontend UI]
```

---

## Project Structure

```text
hybrid-rag-qa-system/
├── app.py
├── mysql_qa/
├── rag_qa/
├── static/
├── base/
└── requirements.txt
```

---

## Run Project

```bash
pip install -r requirements.txt

python app.py
```

---

## Demo

### Chat Interface

![demo](screenshots/chat_demo.png)
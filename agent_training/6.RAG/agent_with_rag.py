# -*- coding: utf-8 -*-
"""RAG 第 2 课：真检索版。

和第 1 课（agent_with_rag_v1.py）相比，agent 主体代码一行没改，
只把 search_docs 的函数体从"2字字符串匹配"换成"云 embedding + chromadb 向量检索"。
"""

import os
from pathlib import Path
import chromadb
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from dotenv import load_dotenv
from embed import embed

load_dotenv(override=True)

API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
LLM_NAME = os.getenv("LLM_NAME")

DB_DIR = Path(__file__).parent / "chroma_db"
COLLECTION = "company_docs"

# 复用同一个 chromadb 客户端（本地文件库）
_chroma = chromadb.PersistentClient(path=str(DB_DIR))
_collection = _chroma.get_collection(COLLECTION)


@tool
def search_docs(query: str) -> str:
    """在公司制度文档中检索相关内容。query 是提炼后的检索关键词或问题。"""
    # ① 问题向量化（和建索引用同一个 embedding 模型）
    q_vec = embed([query])[0]
    # ② 找最相近的 3 条
    res = _collection.query(query_embeddings=[q_vec], n_results=3)
    docs = res["documents"][0]
    if not docs:
        return "未检索到相关资料"
    return "\n\n".join(f"[{i+1}] {d}" for i, d in enumerate(docs))


llm = init_chat_model(
    model=LLM_NAME,
    model_provider="openai",
    api_key=API_KEY,
    base_url=BASE_URL,
)

agent = create_agent(
    model=llm,
    tools=[search_docs],
    system_prompt=(
        "你是一个公司制度问答助手。回答前必须先调用 search_docs 检索资料，"
        "只根据检索到的内容回答，并标注引用的编号（如 [1]）。"
        "如果资料里没有相关内容，就明确说'资料中没有相关规定'，不要凭空猜测。"
    ),
)


def ask(question: str):
    print(f"\n【问】{question}")
    result = agent.invoke({"messages": [HumanMessage(content=question)]})
    for m in result["messages"]:
        for tc in getattr(m, "tool_calls", []):
            print(f"  ⟳ 检索: {tc['name']}({tc['args']})")
        if m.__class__.__name__ == "ToolMessage":
            print(f"  ✓ 返回: {m.content[:150]}")
    print("【答】", result["messages"][-1].content)


if __name__ == "__main__":
    ask("出差完钱怎么报？")          # 语义匹配：「钱怎么报」vs「报销流程」
    ask("公司食堂几点开饭？")        # 拒答测试

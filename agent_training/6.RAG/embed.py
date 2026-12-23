# -*- coding: utf-8 -*-
"""云 embedding 封装：阿里云百炼（LangChain OpenAIEmbeddings）。

建索引和提问必须用同一个 embedding 模型（同一把尺子）。
"""

import os
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv(override=True)

API_KEY = os.environ["EMBEDDING_API_KEY"]
BASE_URL = os.environ["EMBEDDING_BASE_URL"]
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")

_embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=API_KEY,
    base_url=BASE_URL,
    check_embedding_ctx_length=False,   # 阿里云不支持 LangChain 本地 token 计数，必须关
    chunk_size=10,                      # 批次上限
)


def embed(texts: list[str]) -> list[list[float]]:
    """把一组文本变成向量。返回顺序与输入一致。"""
    return _embeddings.embed_documents(texts)


def embed_query(text: str) -> list[float]:
    """把单条查询文本变成向量。"""
    return _embeddings.embed_query(text)

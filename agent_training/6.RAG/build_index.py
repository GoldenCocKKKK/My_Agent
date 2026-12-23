# -*- coding: utf-8 -*-
"""离线建索引：切块 → 云 embedding → 存进 chromadb。

只跑一次。文档更新后重新跑一次即可。
"""

import os
from pathlib import Path
import chromadb
from embed import embed

# 知识库目录：把你的 .txt / .md 文档放进来
DOCS_DIR = Path(__file__).parent / "docs"
DB_DIR = Path(__file__).parent / "chroma_db"
COLLECTION = "company_docs"

# 切块参数：中文按 300-500 字，overlap 保留上下文
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """按字符切块，尽量在段落/句号处断开，避免切断句子。"""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == len(text):
            break
        # 往回找最近的段落或句号，优先在那里切
        cut = max(piece.rfind("\n"), piece.rfind("。"), piece.rfind("；"))
        if cut > size // 2:
            start = start + cut + 1
        else:
            start = end - overlap
    return chunks


def load_docs() -> list[tuple[str, str]]:
    """读取 docs 目录下所有 .txt / .md，返回 (来源名, 内容)。"""
    DOCS_DIR.mkdir(exist_ok=True)
    files = sorted(list(DOCS_DIR.glob("*.txt")) + list(DOCS_DIR.glob("*.md")))
    if not files:
        raise RuntimeError(f"请把文档放进 {DOCS_DIR}（.txt 或 .md）")
    return [(f.name, f.read_text(encoding="utf-8")) for f in files]


def main():
    # 1. 加载 + 切块
    chunks = []
    metadatas = []
    ids = []
    for source, text in load_docs():
        for i, chunk in enumerate(split_text(text)):
            ids.append(f"{source}#{i}")
            metadatas.append({"source": source, "chunk": i})
            chunks.append(f"【{source}】\n{chunk}")

    print(f"切块完成：{len(chunks)} 个 chunk")

    # 2. 向量化（分批，避免单次请求过大）
    vectors = []
    batch = 20
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        vectors.extend(embed(part))
        print(f"  向量化 {min(i + batch, len(chunks))}/{len(chunks)}")

    # 3. 建库（重写集合，避免重复累积）
    client = chromadb.PersistentClient(path=str(DB_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION)
    collection.add(ids=ids, documents=chunks, embeddings=vectors, metadatas=metadatas)

    print(f"\n建库完成：{len(chunks)} 条 → {DB_DIR}")


if __name__ == "__main__":
    main()

import os
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv(override=True)

API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
LLM_NAME = os.getenv("LLM_NAME")

# ===== 假知识库：模拟公司制度文档 =====
DOCS = [
    "[1] 报销流程：员工出差后需提交发票和出差申请单，经部门经理审批后，"
    "由财务部在 5 个工作日内打款。",
    "[2] 年假规定：入职满一年可享 5 天年假，每多一年增加 1 天，最多 15 天。",
    "[3] 办公用品申领：每月 1 日统一发放，需在月底前提交申领表。",
]


# ===== RAG 工具：检索 + 返回证据 =====
@tool
def search_docs(query: str) -> str:
    """在公司制度文档中检索相关内容。query 是提炼后的检索关键词。"""
    # 第 1 课用最笨的关键词匹配：只要文档里包含 query 里任一关键词就命中
    # 中文没有空格，所以先按 2 字切分做粗匹配
    keywords = [query[i:i + 2] for i in range(0, len(query) - 1, 2)]
    hits = [d for d in DOCS if any(k in d for k in keywords)]
    return "\n\n".join(hits) if hits else "未检索到相关资料"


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

    # 打印工具调用轨迹，看检索到底命中了什么
    for m in result["messages"]:
        for tc in getattr(m, "tool_calls", []):
            print(f"  ⟳ 检索: {tc['name']}({tc['args']})")
        if m.__class__.__name__ == "ToolMessage":
            print(f"  ✓ 返回: {m.content[:120]}")

    print("【答】", result["messages"][-1].content)


# ===== 测试：一个能答、一个必须拒答 =====
ask("出差报销怎么走？")
ask("公司食堂几点开饭？")

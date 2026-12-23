import os
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain.agents.middleware import before_model
from langchain.tools import tool, ToolRuntime
from langgraph.store.memory import InMemoryStore
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv
from dataclasses import dataclass

load_dotenv(override=True)

API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
LLM_NAME = os.getenv("LLM_NAME")

llm = init_chat_model(
    model=LLM_NAME,
    model_provider="openai",
    api_key=API_KEY,
    base_url=BASE_URL,
)


@dataclass
class UserContext:
    user_id: str


# ===== 写入：做成工具，让模型自己判断什么时候调用 =====
@tool
def save_favor(favor: str, runtime: ToolRuntime[UserContext]) -> str:
    """保存用户的喜好。当用户说'我喜欢xxx'或'记住我喜欢xxx'时必须调用此工具。
    favor 是喜好内容，例如'吃苹果'。"""
    if runtime.store is None:
        return "store为空"
    namespace = ("users", runtime.context.user_id)
    runtime.store.put(namespace, "favor", {"text": favor})
    return f"已保存喜好：{favor}"


# ===== 读取：做成 @before_model 中间件，每次自动注入到 prompt =====
@before_model
def inject_favor(state, runtime):
    if runtime.store is None:
        return None
    namespace = ("users", runtime.context.user_id)
    item = runtime.store.get(namespace, "favor")
    if not item:
        return None                                   # 没有事实，不改动
    fact = SystemMessage(content=f"已知用户喜好：{item.value['text']}")
    return {"messages": [fact] + state["messages"]}   # 插到最前面


store = InMemoryStore()

agent = create_agent(
    model=llm,
    tools=[save_favor],
    middleware=[inject_favor],
    checkpointer=InMemorySaver(),
    store=store,
    context_schema=UserContext,                       # ← 声明后才能用 runtime.context
    system_prompt=(
        "你是一个中文助手。当用户表达喜好或说'记住xxx'时，"
        "必须调用 save_favor 工具保存，不要只在话里说'已保存'。"
    ),
)

context = UserContext(user_id="student-001")
config1 = {"configurable": {"thread_id": "user_001"}}
config2 = {"configurable": {"thread_id": "user_002"}}

result1 = agent.invoke(
    {"messages": [HumanMessage("我喜欢吃苹果")]},      # ← messages 是列表
    config=config1,
    context=context,
)
print("会话 1:", result1["messages"][-1].content)

result2 = agent.invoke(
    {"messages": [HumanMessage("我喜欢吃什么？")]},    # ← 不同 thread，但同一个 context
    config=config2,
    context=context,
)
print("会话 2:", result2["messages"][-1].content)

print("\n=== store 里的数据 ===")
for it in store.search(("users", "student-001")):
    print(it.key, "->", it.value)

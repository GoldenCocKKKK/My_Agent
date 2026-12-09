import os
import time
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage
from langchain_core.tools import tool
from dotenv import load_dotenv
from rich import print as rprint
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

start_time = time.time()
load_dotenv(override=True)

# 从环境变量读取配置
API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
LLM_NAME = os.getenv("LLM_NAME")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")
AGENT_ROLE = os.getenv("AGENT_ROLE")
AGENT_HELLO = os.getenv("AGENT_HELLO")
MAX_HISTORY = int(os.getenv("MAX_HISTORY", "3"))
MAX_PAIRS_HISTORY = MAX_HISTORY
EXIT_WORD = "quit"
STARTED = False

def print_updates(chunk):
    """只显示进度提示：调用工具 / 工具返回。最终回答交给打字机，不在这里打印。"""
    for node, payload in chunk.items():
        if not payload or "messages" not in payload:   # 检查点/中间件节点的空更新，跳过
            continue
        for msg in payload["messages"]:
            if node == "model":
                # 模型决定调工具时，content 是空的，只有 tool_calls
                for tc in getattr(msg, "tool_calls", []):
                    args = tc["args"]
                    args_text = ", ".join(f"{k}={v!r}" for k, v in args.items())
                    print(f"  ⟳ 正在调用 {tc['name']}({args_text})", flush=True)
            elif node == "tools":
                # 工具节点：打印返回结果（截断，避免太长）
                if msg.content:
                    text = str(msg.content)
                    if len(text) > 80:
                        text = text[:80] + "..."
                    print(f"  ✓ 返回: {text}", flush=True)

def print_messages(chunk):
    """正常模式：chunk 是元组 (msg, metadata)，逐字打印正文。"""
    global STARTED
    msg, metadata = chunk                          # 元组解包
    if metadata.get("langgraph_node") != "model":
        return
    if getattr(msg, "tool_call_chunks", None):
        return
    if not msg.content:
        return
    STARTED = True                                 # 标记有正文输出过（用于收尾换行）
    print(msg.content, end="", flush=True)


llm = init_chat_model(
    model=LLM_NAME,
    model_provider="openai",
    api_key = API_KEY,
    base_url = BASE_URL, 
    #max_input_tokens = 1000000,
)

sqlsaver = SqliteSaver(sqlite3.connect("checkpoints.db", check_same_thread=False))

agent = create_agent(
    model=llm,
    tools=[],
    #checkpointer=InMemorySaver(),
    checkpointer=sqlsaver,
    middleware=[
        SummarizationMiddleware(
            model=llm,                       # 用同一个模型生成摘要
            trigger=[
                {"tokens": 5000},  # 条件 A：token≥5000
                {"messages": 10},   # 条件 B：消息≥10
                #{"fraction": 0.8},   # 条件 C：上下文消耗超过80%
            ], 
            keep=("messages", 4),            # 摘要后保留最近 4 条
        ),
    ],
)

config = {"configurable" :{"thread_id" : "user_001"}}

def ask(question):
    """发一个问题，流式输出回答。三轮共用同一个 config，历史自动接上。"""
    for mode, chunk in agent.stream(
        {"messages": [HumanMessage(content=question)]},
        stream_mode=["updates", "messages"],
        config=config,
    ):
        if mode == "updates":
            print_updates(chunk)
        elif mode == "messages":
            print_messages(chunk)
    if STARTED:
        print()  # 打字机结束后换行


print("【第 1 轮】")
ask("你好，我是慧娜的男朋友")

print("【第 2 轮】")
ask("你好，我的名字叫金宝")

print("【第 3 轮】")
ask("你好，金宝和慧娜是什么关系哦")

sqlsaver.conn.close()

# 用时监测
end_time = time.time()
elapsed_time = end_time - start_time
print(f"执行耗时: {elapsed_time:.2f} 秒")
print()
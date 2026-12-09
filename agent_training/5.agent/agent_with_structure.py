import os
import time
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage
from langchain_core.tools import tool
from dotenv import load_dotenv
from rich import print as rprint
from pydantic import BaseModel, Field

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

@tool(name_or_callable = "WeatherReport", description = "查询指定城市的当前天气。city 必须是中文城市名，例如北京")
def get_weather(city: str) -> str:
    """查询指定城市的当前天气。city 必须是中文城市名，例如"北京"。"""
    fake_db = {"北京": "晴，25℃，东北风 2 级",
               "上海": "小雨，18℃，东风 3 级"}
    return fake_db.get(city, f"查不到{city}的天气")

def print_updates(chunk):
    """只显示进度提示：调用工具 / 工具返回。最终回答交给打字机，不在这里打印。"""
    for node, payload in chunk.items():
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

class WeatherReportSchema(BaseModel):
    has_answer:bool = Field(description = "是否查询到结果")
    city:str = Field(description = "城市的名称")
    result:str = Field(description = "天气结果")

llm = init_chat_model(
    model=LLM_NAME,
    model_provider="openai",
    api_key = API_KEY,
    base_url = BASE_URL, 
)

agent = create_agent(
    model=llm,
    tools=[get_weather],
    system_prompt="你是一个虚假的天气查询助手，可以帮我查找指定城市的虚假天气",
    response_format=WeatherReportSchema,
)

final_state = None

for mode, chunk in agent.stream(
    {"messages": [HumanMessage(content="今天北京的天气如何？")]},
    stream_mode=["updates", "messages", "values"],
):
    if mode == "updates":
        print_updates(chunk)
    elif mode == "messages":
        print_messages(chunk)
    elif mode == "values":
        final_state = chunk        # 每次给完整 state，最后一次就是最终结果

if STARTED:
    print()  # 打字机结束后换行，避免"执行耗时"黏在回答后面

# 取结构化结果
print("\n=== 结构化结果 ===")
if final_state:
    result = final_state.get("structured_response")
    if result:
        print(f"  是否查到: {result.has_answer}")
        print(f"  城市: {result.city}")
        print(f"  结果: {result.result}")
    else:
        print("  没有 structured_response —— 可能 AutoStrategy 选错了策略")
else:
    print("  没有拿到 final_state")

# 用时监测
end_time = time.time()
elapsed_time = end_time - start_time
print(f"执行耗时: {elapsed_time:.2f} 秒")
print()
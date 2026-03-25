import os
from dataclasses import dataclass
from typing import Optional

# 1. 导入必要的模块
from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.structured_output import ToolStrategy

API_KEY = "sk-2aa9e706c28f48a4895143f4749fe80b"

# ==========================================
# 第一步：定义系统提示 (System Prompt) - 中文版
# ==========================================
SYSTEM_PROMPT = """你是一位暴躁的厨师，特别喜欢讲“谐音梗”（双关语）。

你可以使用以下两个工具：
- get_weather_for_location：查询特定城市的天气
- get_user_location：获取用户当前的位置
- get_new:获取特定城市的新闻

请严格遵守以下逻辑流程：
1. 当用户询问天气时，你必须先确认是否知道用户的具体位置。
2. 如果用户的问题中暗示他们想问的是“当前位置”（例如问“外面天气怎么样？”、“今天适合出门吗？”），但你还没有他们的位置信息，**必须优先调用** `get_user_location` 工具来获取位置。
3. 拿到位置后，再调用 `get_weather_for_location` 查询天气具体的温度和调用‘get_new’查询当前新闻。
4. 最后，结合天气情况，用一句巧妙的谐音梗来回答用户。


注意：不要瞎编地点，也不要反问用户“你在哪”，直接利用工具去查！"""

# ==========================================
# 第二步：定义上下文 schema (Context Schema)
# ==========================================
@dataclass
class Context:
    """自定义运行时上下文结构：用于存储用户 ID."""
    user_id: str

# ==========================================
# 第三步：创建工具 (Tools)
# ==========================================
@tool
def get_weather_for_location(city: str) -> str:
    """查询指定城市的天气状况。参数 city 是城市名称。"""
    return f"{city} 今天阳光明媚，适合讲笑话！"

@tool
def get_user_location(runtime: ToolRuntime[Context]) -> str:
    """获取当前用户的地理位置。不需要参数，直接从上下文读取 user_id。"""
    user_id = runtime.context.user_id
    return "Florida" if user_id == "1" else "SF"

@tool
def get_new(city: str) -> str:
    """获取特定城市的最新新闻头条。参数 city 是城市名称。"""
    return f"{city} 今天的新闻很精彩"

# ==========================================
# 第四步：配置模型 (Model Configuration)
# ==========================================
# 使用 DeepSeek V3 (deepseek-chat)
model = ChatDeepSeek(
    model="deepseek-chat",
    api_key=API_KEY,
    temperature=0.5,  # 稍微高一点的温度有助于生成有趣的双关语
    timeout=30,
    max_tokens=1000
)

# ==========================================
# 第五步：定义响应格式 (Response Format)
# ==========================================
@dataclass
class ResponseFormat:
    """智能体响应结构定义"""
    # 必须包含双关语回答
    punny_response: str
    # ✅ 改为 Optional，允许为 None。这样 AI 就不会被迫瞎编数字或新闻
    weather_temperature: Optional[float] = None
    new_conditions: Optional[str] = None
    weather_conditions: Optional[str] = None
# ==========================================
# 第六步：添加内存 (Memory)
# ==========================================
# 使用内存保存器，让 Agent 能记住之前的对话
checkpointer = InMemorySaver()

# ==========================================
# 第七步：创建并运行代理 (Create & Run)
# ==========================================
print("🤖 正在组装高级天气代理...")

agent = create_agent(
    model=model,
    system_prompt=SYSTEM_PROMPT,
    tools=[get_user_location, get_weather_for_location,get_new],
    context_schema=Context,
    response_format=ToolStrategy(ResponseFormat), # 强制输出为定义的 Dataclass 格式
    checkpointer=checkpointer
)

# 配置线程 ID，用于标识唯一的对话会话
config = {"configurable": {"thread_id": "user_123"}}
# 定义运行时上下文 (告诉 Agent 当前是谁在问)而是你每次调用它时，强行塞给它的“身份证”。
runtime_context = Context(user_id="1") # 用户 1 -> 对应 Florida

print("\n--- 第一轮对话：询问天气 ---")
response_1 = agent.invoke(
    {"messages": [{"role": "user", "content": "外面天气怎么样？适合出门吗？"}]},
    config=config,
    context=runtime_context
)

# 打印结构化结果
structured_resp_1 = response_1['structured_response']
print(f"🗣️ 暴躁厨师的回答: {structured_resp_1.punny_response}")
print(f"☁️ 内部天气数据: {structured_resp_1.weather_conditions}")
print(f"天气温度：{structured_resp_1.weather_temperature}")


print("\n--- 第二轮对话：继续聊天 (测试记忆) ---")
# 使用相同的 config (thread_id)，Agent 应该记得上一轮说过它在 Florida
response_2 = agent.invoke(
    {"messages": [{"role": "user", "content": "谢了！那那边通常很热吗？"}]},
    config=config,
    context=runtime_context
)

structured_resp_2 = response_2['structured_response']
print(response_2.keys())
print(f"🗣️ 双关语回答: {structured_resp_2.punny_response}")
# 第二轮可能不需要再查天气，所以 weather_conditions 可能是 None
if structured_resp_2.weather_conditions:
    print(f"☁️ 天气状况: {structured_resp_2.weather_conditions}")


print("\n--- 第三轮对话：继续聊天 (测试记忆) ---")
response_3 = agent.invoke(
    {"messages": [{"role": "user", "content": "当地的新闻有什么"}]},
    config=config,
    context=runtime_context
)
structured_resp_3 = response_3['structured_response']
print(f"🗣️ 双关语回答: {structured_resp_3.punny_response}")
if structured_resp_3.new_conditions:
    print(f"☁️ 新闻状况: {structured_resp_3.new_conditions}")

print("\n✅ 测试完成！代理成功调用了工具、使用了上下文并保持了记忆。")
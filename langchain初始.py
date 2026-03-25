import os
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from datetime import datetime

# 1. 初始化模型
api_key = "sk-2aa9e706c28f48a4895143f4749fe80b"
model = ChatDeepSeek(
    model="deepseek-chat",
    api_key=api_key,
    temperature=0.0)

# 2. 创建消息
messages = [
    SystemMessage("你是一个时钟"),
    HumanMessage(content="你好！告诉我当前时间是？")
]

# 3.定义工具
@tool
def get_time(dummy: str = "now"):
    """获取当前系统时间。当用户询问时间、几点、日期时使用此工具。"""
    now = datetime.now()
    # ✅ 修正：忽略传入的 dummy 参数（因为它可能是 'now' 而不是格式串），直接使用固定格式
    return now.strftime("%Y年%m月%d日 %H:%M:%S")

# 4. 绑定工具LangChain 的 bind_tools 方法期望接收一个 列表 (List)，
# 即使你只有一个工具，也必须把它放在列表里 []。
model_get_time = model.bind_tools([get_time])

# 5.调用
print("请问当前的时间是")
response = model_get_time.invoke(messages)

try:
    # 检验AIMessage是否有返回tool_calls
    if response.tool_calls:
        tool_call = response.tool_calls[0]
        tool_call_name = tool_call['name']
        tool_call_id = tool_call['id']
        tool_call_args = tool_call['args']

        if tool_call_name == "get_time":
            # 执行真正的python函数,将tool_call_args放进工具函数调用
            result = get_time.invoke(tool_call_args)
            # 将原来的数据传入信息
            messages.append(response)
        # 将toolmessage加入信息
            messages.append(ToolMessage(result,tool_call_id = tool_call_id))

            final_response = model_get_time.invoke(messages)

            for chunk in model_get_time.stream(messages):
                # 注意：stream 返回的 chunk 可能有 content 为 None 的情况，做个保护
                if hasattr(chunk, 'content') and chunk.content:
                    print(chunk.content, end="", flush=True)


except Exception as e:
    print(f"❌ 发生未知错误")
    print(f"💡 详细信息：{e}")







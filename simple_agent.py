from langchain_deepseek import ChatDeepSeek
from langchain.tools import tool
import os
from dotenv import load_dotenv
# 1. 配置你的 API Key
# 1. 初始化配置
load_dotenv()
api_key=os.getenv("DEEPSEEK_API_KEY")

# 2. 初始化 DeepSeek 模型
# 使用 deepseek-chat (V3) 或 deepseek-reasoner (R1)
model = ChatDeepSeek(
    model="deepseek-chat",
    api_key=api_key,
    temperature=0.5  # 稍微增加一点创造性
)

# 1. 定义工具
@tool
def get_weather(city: str):
    """查询城市天气"""
    print(f"🔧 [系统] 正在执行函数 get_weather，参数：{city}")  # 打印证明函数真的运行了
    return f"{city} 今天晴天，气温 25 度"


# 2. 绑定工具
model_with_tools = model.bind_tools([get_weather])

# 3. 调用
print(f"👤 用户:北京天气如何？")
response = model_with_tools.invoke("北京天气如何？")

# 4. 手动执行逻辑 (这就是 create_agent 帮你做的事)
if response.tool_calls:
    print("\n🤖 模型意图：调用工具")
    tool_call = response.tool_calls[0]

    func_name = tool_call['name']
    func_args = tool_call['args']

    print(f"   - 工具名: {func_name}")
    print(f"   - 参数: {func_args}")

    # 🔥 核心步骤：手动查找并执行函数
    # 在实际生产中，你会建立一个映射表 { 'get_weather': get_weather }
    if func_name == "get_weather":
        # 执行真正的 Python 函数
        result = get_weather.invoke(func_args)
        print(f"   - 执行结果: {result}")

        # 把结果再次发给模型，让它生成最终回复
        print("\n⏳ 正在让模型根据结果生成最终回答...")
        final_response = model_with_tools.invoke(
            [
                {"role": "user", "content": "北京天气如何？"},
                response,  # 模型之前的“调用请求”
                {"role": "tool", "content": result, "tool_call_id": tool_call['id']}  # 把结果喂回去
            ]
        )
        print(f"🤖 最终回答: {final_response.content}")
    else:
        print("❌ 未知的工具")
else:
    print(f"🤖 模型直接回答: {response.content}")
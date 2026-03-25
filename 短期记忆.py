from langchain.agents import create_agent, AgentState
from langchain.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langchain.agents.middleware import before_model
from langgraph.runtime import Runtime
from langgraph.checkpoint.memory import InMemorySaver
from typing import Any


# 1. 定义“守门员”：在 AI 思考前运行
@before_model
def trim_messages_middleware(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    messages = state["messages"]

    # 如果消息少于等于 4 条，就不动它（留点余地）
    if len(messages) <= 4:
        return None

    print(f"🔪 触发修剪！当前消息数: {len(messages)}，只保留最后 3 条。")

    # 策略：保留最后 3 条
    keep_count = 3
    recent_messages = messages[-keep_count:]

    # 返回指令：先清空所有旧消息，再放入保留的这几条
    return {
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),  # 清空
            *recent_messages  # 放入新的
        ]
    }


# 2. 创建 Agent，绑定中间件
agent = create_agent(
    model="gpt-4o-mini",  # 替换为你可用的模型
    tools=[],
    middleware=[trim_messages_middleware],
    checkpointer=InMemorySaver()
)

config = {"configurable": {"thread_id": "trim_test"}}
# 3. 开始聊天测试
print("--- 第 1 轮：我叫 Bob ---")
agent.invoke({"messages": "你好，我叫 Bob"}, config)

print("\n--- 第 2 轮：我喜欢猫 ---")
agent.invoke({"messages": "我特别喜欢猫"}, config)

print("\n--- 第 3 轮：今天天气不错 ---")
agent.invoke({"messages": "今天天气真不错"}, config)

print("\n--- 第 4 轮：刚才说了什么？(此时应该还在窗口内) ---")
res = agent.invoke({"messages": "我刚才说了什么？"}, config)
print(f"AI 回答: {res['messages'][-1].content}")

print("\n--- 第 5 轮：再聊点别的 (触发修剪) ---")
agent.invoke({"messages": "我想吃火锅"}, config)
agent.invoke({"messages": "火锅要辣的吗？"}, config)

print("\n--- 第 6 轮：我叫什么名字？(应该被忘掉了) ---")
res = agent.invoke({"messages": "我叫什么名字？"}, config)
print(f"AI 回答: {res['messages'][-1].content}")
# 预期结果：AI 会说“我不记得了”或者瞎猜，因为它把第一条“我叫 Bob”删掉了。
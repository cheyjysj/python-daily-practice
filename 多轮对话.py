import os
from dotenv import load_dotenv
from openai import OpenAI

from test_deepseek import response

# 1. 初始化配置
load_dotenv()

api_key=os.getenv("DEEPSEEK_API_KEY"),
base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

if not api_key:
    raise ValueError(" 致命错误：未找到 DEEPSEEK_API_KEY！请检查 .env 文件。")

client = OpenAI(api_key=api_key,base_url=base_url)
# 2. 【核心】初始化消息列表 (这就是“记忆”)
# TODO: 创建一个列表，里面先放一个 system role 的字典
messages = [
    {"role": "system", "content": input("助手类型：")}
]

print("🤖 记忆型机器人已就绪 (输入 'exit' 退出)")
print("-" * 30)

while True:
    # 3. 获取用户输入
    # 提示：处理 KeyboardInterrupt (Ctrl+C) 会让体验更好，但基础版直接 input 也可以
    try:
        user_input = input()
    except (KeyboardInterrupt, EOFError):
        print("\n👋 检测到中断，再见！")
        break
    # 4. 退出条件判断
    if user_input.lower() == ["exit","quit","q"]:
        break

    # 5. 跳过空输入
    if not user_input:
        continue

    # 6. 【关键步骤 A】将用户的新问题加入历史记录
    # TODO: 使用 append 方法，将 user 角色的消息加入 messages 列表
    messages.append({"role": "user", "content": user_input})

    try:
        # 7. 发送包含完整历史记录的请求
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            temperature=0.7,
            max_tokens=200,
        )

        # 8. 提取回答
        api_reply = response.choices[0].message.content


        # 9. 【关键步骤 B】将模型的回答也加入历史记录
        # TODO: 使用 append 方法，将 assistant 角色的消息加入 messages 列表
        messages.append({"role": "assistant", "content": api_reply})

        # 10. 打印回答
        print(api_reply)


    except Exception as e:
        print(f"\n❌ 出错了: {e}")
        # 11. 【关键步骤 C】出错清理
        # 如果请求失败，刚才添加的用户消息会导致列表不一致，需要移除
        # TODO: 使用 pop() 移除列表最后一个元素
        messages.pop()

print("程序结束。")
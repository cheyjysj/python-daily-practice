import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. 初始化配置
load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")
base_url =os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

# 3. 如果 Key 不存在，抛出错误或提示
if not api_key:
    # TODO: 打印错误信息并退出程序
    pass

client = OpenAI(api_key=api_key,base_url=base_url)

try:
    # 2. 发送请求
    # 提示：为了测试截断情况，你可以尝试把 max_tokens 设得很小 (比如 20)，或者设大一点 (200)
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "你是一个专业的 Python 讲师。"},
            {"role": "user", "content": "请详细解释什么是列表推导式，并给出一个复杂例子。"}
        ],
        max_tokens=200
    )

    # --- 1. 基础内容提取 ---
    # TODO: 从 response 中层层提取出 text 内容
    content = response.choices[0].message.content

    print("🤖 模型回答:")
    print(content)
    print("\n" + "=" * 30 + "\n")

    # --- 2. 深度解析 Usage (Token 统计) ---
    # TODO: 获取 usage 对象
    usage = response.usage

    print("💰 Token 消耗统计:")
    # TODO: 打印 prompt_tokens, completion_tokens, total_tokens
    print(f"   输入 (Prompt):     {usage.prompt_tokens} tokens")
    print(f"   输出 (Completion): {usage.completion_tokens} tokens")
    print(f"   总计 (Total):      {usage.total_tokens} tokens")

    # 3. 成本估算
    # 假设价格：输入 1元/百万tokens, 输出 2元/百万tokens
    # 公式：(输入 * 0.000001) + (输出 * 0.000002)
    cost_estimate = (usage.prompt_tokens * 0.000001) + (usage.completion_tokens * 0.000002)

    print(f"   预估成本:          ¥{cost_estimate:.6f}")
    print("\n" + "=" * 30 + "\n")

    # --- 3. 检查完整性 (Finish Reason) ---
    # TODO: 获取 finish_reason
    finish_reason = response.choices[0].finish_reason

    print(f"🏁 结束原因: {finish_reason}")

    # 4. 根据原因给出提示
    if finish_reason == "length":
        print("⚠️ 警告：回答被截断！建议增大 max_tokens 参数重试。")
    elif finish_reason == "content_filter":
        print("⚠️ 警告：内容触发安全拦截。")
    else:
        print("✅ 回答生成完整。")

except Exception as e:
    print(f"❌ 请求出错: {e}")
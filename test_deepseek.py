import os
from dotenv import load_dotenv
from openai import OpenAI
import time

# 1. 加载配置
load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")
base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

if not api_key:
    raise ValueError("未找到 API Key！请检查 .env 文件。")

client = OpenAI(api_key=api_key, base_url=base_url)

user_prompt = "写一段关于出去玩的文案。"
system_prompt = "你是一个友好的助手。"
num_responses = 3  # 想要生成的数量

print(f"正在生成 {num_responses} 个不同的回答...\n")

for i in range(num_responses):
    try:
        # 每次只请求 1 个 (n=1 是默认值，可以不写)
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.8 + (i * 0.1),  # 【技巧】每次稍微提高一点温度，增加多样性
            # max_tokens=200 # 可选：限制长度
        )

        content = response.choices[0].message.content

        print(f"【回答 {i + 1}】 (Temperature={response.usage.total_tokens}):")
        print("-" * 30)
        print(content)
        print("-" * 30)
        print()  # 空行

        # 可选：稍微暂停一下，避免触发频率限制 (Rate Limit)
        if i < num_responses - 1:
            time.sleep(0.5)

    except Exception as e:
        print(f"生成第 {i + 1} 个回答时出错: {e}")

print("所有生成任务完成。")
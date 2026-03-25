import os
import time
from dotenv import load_dotenv
from openai import OpenAI

# 1. 加载环境变量
load_dotenv()

# 2. 获取 API Key 和 Base URL (记得做非空检查)
api_key = os.getenv("DEEPSEEK_API_KEY")
base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

# 3. 如果 Key 不存在，抛出错误或提示
if not api_key:
    # TODO: 打印错误信息并退出程序
    raise ValueError(" 致命错误：未找到 DEEPSEEK_API_KEY！请检查 .env 文件。")

# 4. 初始化客户端
client = OpenAI(api_key=api_key,base_url=base_url)

def test_variety():

    # 5. 定义提示词和生成数量
    system_prompt = "你是一个富有创意的文学家"
    user_prompt = "想一句出去玩的文案"
    num_responses = 3
    print(f"🎨 正在生成 {num_responses} 个不同风格的回答...\n")

    # 6. 开始循环 (范围是 0 到 num_responses-1)
    for i in range(num_responses):
        try:
            # 【核心逻辑】计算当前温度：基础值 0.7 + (循环次数 i * 0.15)
            # 第0次=0.7, 第1次=0.85, 第2次=1.0
            current_temp = 0.7 + (i * 0.15)


            # 7. 发送请求
            # 注意：temperature 参数填入上面计算的变量
            response =client.chat.completions.create(
                model = "deepseek-chat",
                messages=[
                {"role":"system","content":system_prompt},
                {"role":"user","content":user_prompt},
                ],
                temperature = current_temp,
                max_tokens=200
            )

            # 8. 提取内容
            content = response.choices[0].message.content

            # 9. 打印结果
            # 格式要求：显示【版本 X】和当前的 temperature 值 (保留2位小数)
            print(f"版本{i+1}")
            print("-" * 30)
            print(content)
            print("-" * 30)
            print()

            last_successful_response = response
            # 10. 限流保护：如果不是最后一次循环，暂停 0.5 秒
            if i < num_responses-1:
                time.sleep(0.5)

            # 11. 异常处理：打印错误，但不要让程序崩溃 (continue 会自动进入下一次循环)
        except Exception as e:
            print(f"{i+1}版本出错：{e}")

            if last_successful_response:
                print("✨ 多样性生成完成，已保留最后一次结果供分析。")
            else:
                print("⚠️ 警告：所有生成均失败，无数据可供分析。")
    return last_successful_response

    print("✨ 所有生成任务完成！")

def test_monitor(final_response):
    if not final_response:
        print("❌ 无法进行分析：没有接收到有效的响应数据（前一步可能全失败了）。")
        return
    try:

        usage = final_response.usage
        print(f"{usage.prompt_tokens}")
        print(f"{usage.completion_tokens}")
        print(f"{usage.total_tokens}")

        cost_estimate = (usage.prompt_tokens * 0.000001) + (usage.completion_tokens * 0.000002)
        print(f"   预估成本:          ¥{cost_estimate:.6f}")
        print("\n" + "=" * 30 + "\n")

        # --- 3. 检查完整性 (Finish Reason) ---
        finish_reason = final_response.choices[0].finish_reason

        if finish_reason == "content_filter":
            print("警告：内容触发安全拦截。")
        elif finish_reason == "length":
            print("警告：回答被截断！建议增大 max_tokens 参数重试")
        else:
            print("回答生成完整。")

    except Exception as e:
        print(f"{e}")

if __name__ == "__main__":
    final_response = test_variety()  # 测试 1: 多样性
    time.sleep(1)  # 稍微停顿
    test_monitor(final_response)  # 测试 2: 监控
    time.sleep(1)
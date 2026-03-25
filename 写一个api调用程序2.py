import os
from dotenv import load_dotenv
from openai import OpenAI
import time
from openai import RateLimitError, AuthenticationError, APIConnectionError, BadRequestError
# 1. 初始化配置
load_dotenv()

api_key=os.getenv("DEEPSEEK_API_KEY")
base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

if not api_key:
    raise ValueError(" 致命错误：未找到 DEEPSEEK_API_KEY！请检查 .env 文件。")

client = OpenAI(api_key=api_key,base_url=base_url)


def test_monitor(total_tokens_info, total_cost):
    if not total_tokens_info:
        print("没有产生交互。")
        return


    print(f"{total_tokens_info['prompt']}")
    print(f" {total_tokens_info['completion']}")
    print(f" {total_tokens_info['total']}")
    print(f"{total_cost}")
    print("=" * 30 + "\n")



def test_many():
    # 2. 【核心】初始化消息列表 (这就是“记忆”)
    # TODO: 创建一个列表，里面先放一个 system role 的字典
    messages = [
        {"role": "system", "content": input("🤖 助手类型 (例如：英语老师/Python专家):")}
    ]

    print("🤖 记忆型机器人已就绪 (输入 'exit' 退出)")
    print("-" * 30)

    # 【关键】初始化累加器
    total_stats = {'prompt': 0, 'completion': 0, 'total': 0}
    total_cost = 0.0
    last_response_obj = None  # 用于保存最后一次完整的 response 对象供调试

    while True:
        # 3. 获取用户输入
        # 提示：处理 KeyboardInterrupt (Ctrl+C) 会让体验更好，但基础版直接 input 也可以
        try:
            user_input = input("👤你请输入：" )
        except (KeyboardInterrupt, EOFError):
            print("\n👋 检测到中断，再见！")
            break
        # 4. 退出条件判断
        if user_input.lower() in ["exit","quit","q"]:
            break

        # 5. 跳过空输入
        if not user_input:
            continue

        # 6. 【关键步骤 A】将用户的新问题加入历史记录
        # TODO: 使用 append 方法，将 user 角色的消息加入 messages 列表
        messages.append({"role": "user", "content": user_input})

        num_responses = int(input("🎨想要几个备选回答？(建议 1): "))

        first_reply_saved = False
        # --- 重试机制配置 ---
        max_retries = 3
        attempt = 0
        success = False

        while not success and attempt < max_retries:
            # 标记本次重试是否因严重错误而彻底终止
            critical_error = False
            try:
                for i in range(num_responses):
                    try:
                        # 7. 发送包含完整历史记录的请求
                        stream= client.chat.completions.create(
                            model="deepseek-chat",
                            messages=messages,
                            temperature=0.7,
                            max_tokens=200,
                            timeout=10,
                            stream=True
                        )

                        # 6. 【关键修改】实时处理数据流
                        print("\n🤖 助手: ", end="", flush=True)  # 打印前缀，不换行

                        ai_reply = ""  # 用于累积完整的回答

                        # 8. 提取回答
                        for chunk in stream:
                            # 安全检查 choices
                            if chunk.choices and len(chunk.choices) > 0:
                                delta = chunk.choices[0].delta
                                if delta.content is not None:
                                    content = delta.content
                                    print(content, end="", flush=True)
                                    ai_reply += content

                                # 【关键】检查最后一个 chunk 是否包含 usage
                                if hasattr(chunk, 'usage') and chunk.usage is not None:
                                    final_usage = chunk.usage

                        print()  # 回答结束后换行

                        # 【关键步骤】获取本次请求的 Token 用量
                        if final_usage:
                            p_tokens = final_usage.prompt_tokens
                            c_tokens = final_usage.completion_tokens
                            t_tokens = final_usage.total_tokens
                        else:
                            # 如果流式没返回 usage (常见情况)，这里只能跳过统计或估算
                            # 注意：DeepSeek 通常在最后一个 chunk 返回 usage，如果没有，可能是网络截断
                            print("\n⚠️ 警告：未获取到 Token 用量信息，本次不计费统计。")
                            p_tokens = c_tokens = t_tokens = 0

                        # 【关键步骤】累加到总数
                        total_stats["prompt"] += p_tokens
                        total_stats["completion"] += c_tokens
                        total_stats["total"] += t_tokens

                        current_cost = (p_tokens * 0.000001) + (c_tokens * 0.000002)
                        total_cost += current_cost

                        # 9. 【关键步骤 B】将模型的回答也加入历史记录
                        # TODO: 使用 append 方法，将 assistant 角色的消息加入 messages 列表
                        if ai_reply:
                            if i==0  :
                                messages.append({"role": "assistant", "content": ai_reply})
                                success = True
                                first_reply_saved = True
                                # 因为流式对象本身不能重复使用
                                last_response_obj = type('obj', (object,), {
                                    'usage': final_usage,
                                    'choices': [type('choice', (object,), {'finish_reason': 'stop'})()]
                                })()
                                # 不需要再打印一次 ai_reply，因为上面流式已经打印过了
                            else:
                                print(f"🎨 [备选方案 {i+1}]")
                        else:
                            raise Exception("模型返回了空内容")

                    except AuthenticationError as e:
                        print(f"\n❌ 认证失败：API Key 无效或已过期。请检查 .env 文件。\n详情: {e}")
                        messages.pop()
                        break

                    except RateLimitError as e:
                        attempt += 1
                        wait_time = 2 ** attempt
                        print(
                            f"\n\n⚠️ 请求过于频繁 (Rate Limit)。等待 {wait_time} 秒后重试... (尝试 {attempt}/{max_retries})")
                        time.sleep(wait_time)

                    except APIConnectionError as e:
                        attempt += 1
                        wait_time = 2 ** attempt
                        print(f"\n\n⚠️ 网络连接问题。等待 {wait_time} 秒后重试... (尝试 {attempt}/{max_retries})")
                        time.sleep(wait_time)

                    except BadRequestError as e:
                        print(f"\n❌ 请求无效：{e}")
                        print("💡 提示：可能是内容触发了安全过滤，或者对话太长超过了限制。")
                        messages.pop()
                        break
                # 如果发生了严重错误，强制退出重试循环
                if critical_error:
                    success = True  # 设为 True 以终止 while not success
                    break

            except Exception as e:
                    print(f"第{i+1}次问答\n❌ 出错了: {e}")
                    # 11. 【关键步骤 C】出错清理
                    # 如果请求失败，刚才添加的用户消息会导致列表不一致，需要移除
                    # TODO: 使用 pop() 移除列表最后一个元素
                    if not first_reply_saved:
                        messages.pop()
                        print("⚠️ 已回滚用户消息，请重试。")
                    break  # 出错后停止生成剩余的备选方案

    if not success:
        print("💥 多次重试后仍然失败，跳过本次请求。")
        if messages and messages[-1]["role"] == "user":
            messages.pop()
    return total_stats,total_cost,last_response_obj

if __name__ == "__main__":
    # 运行对话
    stats, cost, resp_obj = test_many()

    time.sleep(1)

    # 监控总花费
    test_monitor(stats, cost)

    # 如果需要查看最后一次请求的详细 finish_reason，可以单独处理 resp_obj
    if resp_obj and hasattr(resp_obj, 'choices'):
        reason = resp_obj.choices[0].finish_reason
        print(f"最后一次请求状态：{reason}")

    time.sleep(1)
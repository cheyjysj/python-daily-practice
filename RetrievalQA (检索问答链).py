import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema.document import Document

# 1. 初始化配置
load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")
base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

if not api_key:
    raise ValueError("致命错误：未找到 DEEPSEEK_API_KEY！请检查 .env 文件。")

# ==========================================
# 0. 配置部分
# ==========================================

# A. 设置 DeepSeek LLM (通过 LangChain 接口)
# 注意：langchain_openai.ChatOpenAI 兼容所有 OpenAI 协议接口
llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=api_key,
    base_url=base_url,
    temperature=0.3,
    max_tokens=500
)

# B. 设置 BGE-M3 Embedding 模型
# 使用 langchain_community 的 HuggingFaceEmbeddings 包装器
# model_name 对应 sentence_transformers 的模型 ID
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={'device': 'cpu'},  # 如果有 GPU 可改为 'cuda'
    encode_kwargs={'normalize_embeddings': True}  # bge-m3 推荐归一化
)

# ==========================================
# 1. 准备数据集
# ==========================================
documents_data = [
    "公司每天早上 9:00 上班，下午 6:00 下班，午休时间为 12:00 到 13:00。",
    "员工每年享有 15 天的带薪年假，入职满一年后生效。",
    "公司的年终奖通常在次年 1 月 15 日发放，金额取决于年度绩效评级。",
    "报销流程需要在每月的 25 号之前提交发票，逾期将顺延至下月处理。",
    "公司提供免费午餐，菜单每周一在内部群公布。",
    "遇到技术难题时，应优先查阅内部 Wiki，若无法解决可联系技术总监老王。",
    "会议室预定需要通过 OA 系统提前至少 30 分钟申请。",
    "公司禁止在办公区域吸烟，吸烟请前往一楼大厅外的指定吸烟区。",
    "新员工入职第一周必须完成安全培训并通过考试，否则无法开通内网权限。",
    "公司的核心机密文件严禁通过微信、QQ 等即时通讯工具传输。",
    "每周五下午 4:00 是全公司的分享会时间，全员必须参加。",
    "出差补贴标准为：一线城市每天 300 元，二线城市每天 200 元。"
]

# 将纯文本转换为 LangChain 的 Document 对象
docs = [Document(page_content=text, metadata={"source": "manual"}) for text in documents_data]

# ==========================================
# 2. 初始化向量数据库 (Chroma)
# ==========================================
persist_directory = "./chroma_db_langchain"

print("🚀 正在向量化并存入数据 (使用 LangChain + BGE-M3)...")
# LangChain 会自动处理向量化过程
db = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory=persist_directory
)
print(f"✅ 成功存入 {len(docs)} 条数据！\n")

# ==========================================
# 3. 定义 Prompt 模板
# ==========================================
template = """请根据以下参考信息回答问题。如果参考信息中没有答案，请直接说“不知道”，不要编造。

参考信息：
{context}

问题：{question}
回答："""

QA_CHAIN_PROMPT = PromptTemplate.from_template(template)

# ==========================================
# 4. 构建 RetrievalQA 链 (核心步骤)
# ==========================================
# 这里完全替换了你之前的 ask_rag_bot 函数逻辑
qa_chain = RetrievalQA.from_chain_type(
    llm,
    retriever=db.as_retriever(search_kwargs={"k": 3}),  # 每次检索最相关的 3 段 (对应你之前的 n_results=3)
    chain_type_kwargs={"prompt": QA_CHAIN_PROMPT},
    return_source_documents=True  # 返回来源，方便调试
)


def run_accuracy_test():
    print("\n" + "=" * 50)
    print("🏆 开始 RetrievalQA 准确率挑战测试")
    print("=" * 50)

    # 定义测试用例
    test_cases = [
        {
            "id": 1,
            "question": "员工每年有多少天带薪年假？",
            "expected_keywords": ["15", "十五"],
            "type": "fact_retrieval"
        },
        {
            "id": 2,
            "question": "如果我想报销一顿200元的晚餐，可以吗？",
            "expected_keywords": ["不知道", "未提及", "没有提到", "无法回答", "文档中没写"],
            "type": "hallucination_check"
        },
        {
            "id": 3,
            "question": "公司的年终奖通常在几月发放？",
            "expected_keywords": ["1月", "1月15日", "次年1月"],
            "type": "fact_retrieval"
        }
    ]

    correct_count = 0

    for case in test_cases:
        print(f"\n【测试题 {case['id']}】: {case['question']}")

        # 【关键修改】使用 LangChain 的 qa_chain 进行调用
        try:
            result = qa_chain.invoke({"query": case['question']})
            answer = result["result"]
        except Exception as e:
            answer = f"❌ 调用出错：{str(e)}"

        print(f"🤖 模型回答: {answer}")

        # 评分逻辑
        is_correct = False
        lower_answer = answer.lower()

        if case['type'] == 'hallucination_check':
            if any(k in lower_answer for k in ["不知道", "未提及", "没有提到", "无法回答", "文档中没写", "没有说明"]):
                is_correct = True
            else:
                print("⚠️ 警告：文档中其实没有关于报销金额的规定，模型似乎产生了幻觉或过度推断！")
        else:
            if any(k in lower_answer for k in [k.lower() for k in case['expected_keywords']]):
                is_correct = True

        if is_correct:
            correct_count += 1
            print("✅ 结果：正确")
        else:
            print("❌ 结果：错误")

        print("-" * 30)

    accuracy = (correct_count / len(test_cases)) * 100
    print(f"\n📊 最终得分: {accuracy:.1f}% ({correct_count}/{len(test_cases)})")

    if accuracy == 100:
        print("🎉 太棒了！你的 RAG 链完美通过了测试！")
    elif accuracy >= 60:
        print("👍 不错！基础功能正常，但可能在抗幻觉或细节上还有优化空间。")
    else:
        print("🔧 需要调试：可能是检索到的内容不相关，或者 Prompt 指令不够强。")


# ==========================================
# 6. 交互循环
# ==========================================
if __name__ == "__main__":
    print("=" * 50)
    print("🎉 LangChain RAG 问答机器人已启动！")
    print("💡 提示：输入 'test' 运行自动准确率挑战，输入 'q' 退出")
    print("=" * 50)

    while True:
        user_input = input("\n请输入问题 (或 'test'): ").strip()
        if user_input.lower() in ['q', 'quit', 'exit']:
            print("👋 再见！")
            break

        if user_input.lower() == 'test':
            run_accuracy_test()
            continue

        if not user_input:
            continue

        print(f"🤖 用户提问: {user_input}")

        # 调用 Chain
        result = qa_chain.invoke({"query": user_input})
        answer = result["result"]
        sources = result["source_documents"]

        print(f"\n💡 机器人回答: {answer}")

        # 显示来源
        print("\n📚 参考来源:")
        for i, doc in enumerate(sources):
            print(f"  [{i + 1}] {doc.page_content[:50]}...")

        print("-" * 30)
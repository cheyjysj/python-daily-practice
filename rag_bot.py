import os
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from chromadb.api.types import EmbeddingFunction, Documents
from dotenv import load_dotenv
# 1. 初始化配置
load_dotenv()


api_key=os.getenv("DEEPSEEK_API_KEY")
base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

if not api_key:
    raise ValueError(" 致命错误：未找到 DEEPSEEK_API_KEY！请检查 .env 文件。")

# ==========================================
# 0. 配置部分
# ==========================================
# 设置 DeepSeek 的客户端 (它兼容 OpenAI 协议)
client_llm = OpenAI(
    api_key=api_key,
    base_url=base_url
)

# 初始化 Chroma 客户端
chroma_client = chromadb.PersistentClient(path="./chroma_db_rag")

# 初始化 Embedding 模型
class BGE_M3_EmbeddingFunction(EmbeddingFunction):
    def __init__(self, model_name="BAAI/bge-m3"):
        print(f"🔄 正在加载模型：{model_name} (首次运行需下载)...")
        # device_map="auto" 会自动使用 GPU，如果没有 GPU 则用 CPU
        self.model = SentenceTransformer(model_name, trust_remote_code=True)
        print("✅ 模型加载完成！")

    def __call__(self, input: Documents) -> list[list[float]]:
        # input 是一个字符串列表 ["文本1", "文本2", ...]
        # encode 返回的是向量列表
        #  # 这里定义如何把文本变成向量
        embeddings = self.model.encode(
            input,
            convert_to_numpy=True,
            normalize_embeddings=True,  # bge-m3 推荐归一化
            show_progress_bar=False
        )
        return embeddings.tolist()



# ==========================================
# 1. 准备数据集 (10+ 条事实)
# ==========================================
# 假设这是某家虚构公司 "未来科技" 的员工手册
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

# 对应的 ID (简单用数字字符串)
ids = [f"doc_{i}" for i in range(len(documents_data))]

# ==========================================
# 2. 初始化集合并存入数据
# ==========================================
collection_bge_name = "company_rag_collection"
try:
    chroma_client.delete_collection(collection_bge_name)
except:
    pass
# 注入自定义函数
bge_ef = BGE_M3_EmbeddingFunction(model_name="BAAI/bge-m3")
embedding_model = chroma_client.get_or_create_collection(name=collection_bge_name, embedding_function=bge_ef)


print("🚀 正在向量化并存入数据...")
# Chroma 可以自动调用嵌入函数，但我们这里手动计算一下以便展示过程，或者直接传文本让 Chroma 内部处理
# 为了简单，我们直接传文本，Chroma 会自动调用默认模型？
# 不！我们要用 BGE-M3。
# 方法：在 create_collection 时指定 embedding_function，或者手动 encode 后存向量。
# 这里演示手动 encode 后存向量，这样更灵活，也能复用我们加载好的 model

embedding_model.add(
    documents=documents_data,
    ids=ids
)
print(f"✅ 成功存入 {len(documents_data)} 条数据！\n")


# ==========================================
# 3. RAG 核心逻辑函数
# ==========================================
def ask_rag_bot(user_question):
    print(f"🤖 用户提问: {user_question}")

    # --- 步骤 A: 检索 (Retrieval) ---
    # 在 Chroma 中搜索最相关的 3 段
    results = embedding_model.query(
        query_texts=[user_question],
        n_results=3,
        include=["documents"]  # 只需要返回文本内容
    )

    retrieved_docs = results['documents'][0]  # 提取出文本列表

    print("🔍 检索到的参考信息:")
    for i, doc in enumerate(retrieved_docs):
        print(f"  [{i + 1}] {doc}")
    print("-" * 30)

    # --- 步骤 B: 构造 Prompt (Augmentation) ---
    context_text = "\n".join(retrieved_docs)

    prompt = f"""请根据以下参考信息回答问题。如果参考信息中没有答案，请直接说“不知道”，不要编造。

参考信息：
{context_text}

问题：{user_question}
回答："""

    # --- 步骤 C: 生成 (Generation) ---
    try:
        response = client_llm.chat.completions.create(
            model="deepseek-chat",  # DeepSeek 的对话模型名称
            messages=[
                {"role": "system", "content": "你是一个基于公司文档的智能助手。请严格依据参考信息回答。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,  # 降低温度，让回答更严谨，减少幻觉
            max_tokens=500
        )

        final_answer = response.choices[0].message.content
        return final_answer

    except Exception as e:
        return f"❌ 调用大模型失败: {str(e)}"


# ==========================================
# 4. 交互循环 (验收测试)
# ==========================================
if __name__ == "__main__":
    print("=" * 50)
    print("🎉 RAG 问答机器人已启动！(输入 'q' 退出)")
    print("=" * 50)

    while True:
        user_input = input("\n请输入问题: ").strip()
        if user_input.lower() in ['q', 'quit', 'exit']:
            print("👋 再见！")
            break

        if not user_input:
            continue

        answer = ask_rag_bot(user_input)
        print(f"\n💡 机器人回答: {answer}\n")
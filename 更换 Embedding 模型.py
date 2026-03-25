import chromadb
from chromadb.api.types import EmbeddingFunction, Documents
from sentence_transformers import SentenceTransformer
import os


# ==========================================
# 1. 自定义 Embedding 函数类
# ==========================================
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
# 2. 准备测试数据 (模拟一个小型知识库)
# ==========================================
# 故意构造一些语义相近但侧重点不同的句子，测试模型的分辨能力
test_docs = [
    "量子力学是研究微观粒子（如电子、光子）运动规律的物理学分支。",
    "牛顿力学主要研究宏观物体的运动，比如苹果落地和行星公转。",
    "爱因斯坦的相对论改变了我们对时间和空间的理解，适用于高速运动物体。",
    "薛定谔的猫是一个著名的思想实验，用来说明量子叠加态的诡异特性。",
    "经典力学无法解释黑体辐射和光电效应，这导致了量子力学的诞生。"
]

query = "量子力学主要研究什么？"

# ==========================================
# 3. 初始化客户端
# ==========================================
client = chromadb.PersistentClient(path="./chroma_db_advanced")

# --- 集合 A: 使用默认模型 (Default) ---
collection_default_name = "collection_default"
try:
    client.delete_collection(collection_default_name)
except:
    pass
# 不传 embedding_function 就是默认
col_default = client.get_or_create_collection(name=collection_default_name)

# --- 集合 B: 使用自定义 BGE-M3 模型 ---
collection_bge_name = "collection_bge_m3"
try:
    client.delete_collection(collection_bge_name)
except:
    pass
# 注入自定义函数
bge_ef = BGE_M3_EmbeddingFunction(model_name="BAAI/bge-m3")
col_bge = client.get_or_create_collection(name=collection_bge_name, embedding_function=bge_ef)

# ==========================================
# 4. 存入数据
# ==========================================
ids = [f"id{i}" for i in range(len(test_docs))]

print("\n🚀 正在存入数据到 [默认模型] 集合...")
col_default.add(documents=test_docs, ids=ids)

print("🚀 正在存入数据到 [BGE-M3 模型] 集合...")
col_bge.add(documents=test_docs, ids=ids)

# ==========================================
# 5. 对比查询测试
# ==========================================
print("\n" + "=" * 60)
print(f"🔍 测试问题：'{query}'")
print("=" * 60)


def run_query(col, name):
    print(f"\n【{name}】查询结果:")
    #模型.query
    results = col.query(query_texts=[query], n_results=2)

    for i, doc in enumerate(results['documents'][0]):
        dist = results['distances'][0][i]
        # 注意：不同模型的距离尺度可能不同，仅供参考相对大小
        print(f"  Rank {i + 1}: {doc}")
        print(f"         距离: {dist:.4f}")
    return results['documents'][0][0]  # 返回第一名


# 执行查询
top_default = run_query(col_default, "默认模型 (all-MiniLM)")
top_bge = run_query(col_bge, "BGE-M3 (自定义)")

# ==========================================
# 6. 结果分析
# ==========================================
print("\n" + "=" * 60)
print("📊 结果分析:")
print("=" * 60)

correct_answer = "量子力学是研究微观粒子"

is_default_correct = correct_answer in top_default
is_bge_correct = correct_answer in top_bge

print(f"默认模型是否命中正确答案？ -> {'✅ 是' if is_default_correct else '❌ 否'}")
print(f"BGE-M3 模型是否命中正确答案？ -> {'✅ 是' if is_bge_correct else '❌ 否'}")

if not is_default_correct and is_bge_correct:
    print("\n🎉 结论：自定义的中文模型效果显著优于默认模型！")
elif is_default_correct and is_bge_correct:
    print("\n🙂 结论：两个模型都找到了答案（可能问题太简单）。")
else:
    print("\n⚠️ 结论：两个模型都没找到，可能需要调整数据或问题。")
import chromadb
from sentence_transformers import SentenceTransformer

# 1. 初始化客户端 (创建持久化存储，数据会保存在 ./chroma_db 文件夹)
client = chromadb.PersistentClient(path="./chroma_db")

# 2. 获取或创建一个集合 (Collection)，类似于 SQL 中的表
# collection_name 必须是小写
collection = client.get_or_create_collection(name="my_knowledge_base")

# 3. 准备数据 (文档、元数据、唯一ID)
documents = [
    "爱因斯坦提出了相对论。",
    "牛顿发现了万有引力定律。",
    "图灵是计算机科学之父。",
    "深度学习是人工智能的一个子集。",
    "Chroma 是一个轻量级的向量数据库。"
]
metadatas = [
    {"source": "physics", "year": 1905},
    {"source": "physics", "year": 1687},
    {"source": "computer_science", "year": 1950},
    {"source": "ai", "year": 2010},
    {"source": "database", "year": 2023}
]
ids = [f"id{i}" for i in range(len(documents))]

# 4. 存入数据
# Chroma 会自动调用默认的 embedding 函数，或者你可以传入自定义的
print("正在存入数据...")
collection.add(
    documents=documents,
    metadatas=metadatas,
    ids=ids
)
print("数据存入成功！")

# 5. 查询数据 (核心步骤)
query_text = "谁发现了引力？"
print(f"\n正在查询：'{query_text}'")

results = collection.query(
    query_texts=[query_text],
    n_results=2, # 返回最相关的 2 条
    include=["documents", "metadatas", "distances"] # 包含文档、元数据和距离
)

# 6. 展示结果
print("\n--- 查询结果 ---")
for i, doc in enumerate(results['documents'][0]):
    distance = results['distances'][0][i]
    meta = results['metadatas'][0][i]
    print(f"排名 {i+1}: {doc}")
    print(f"  来源: {meta['source']}, 段落: {meta['year']}")
    print(f"  相似度距离: {distance:.4f} (越小越相似)\n")
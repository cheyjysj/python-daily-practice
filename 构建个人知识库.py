from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter as RCTS
import chromadb
from sentence_transformers import SentenceTransformer


file_path = "C:/Users/sita9/Desktop/小说.txt"
loader = TextLoader(file_path,encoding="utf-8")

docs = loader.load()
full_text = docs[0].page_content

config = {"size": 300, "overlap": 100}


splitter = RCTS(
    chunk_size=config["size"],
    chunk_overlap=config["overlap"],
    separators=["\n\n","\n","。","?","？","！","!"]
)

split_docs = splitter.split_documents(docs)
num_chunks = len(split_docs)
print(f"分成了{num_chunks}个片段")
avg_len = int(len(full_text) / num_chunks) if num_chunks > 0 else 0
print(f"每个片段有{avg_len}个字")

# 1. 初始化客户端 (创建持久化存储，数据会保存在 ./chroma_db 文件夹)
client = chromadb.PersistentClient(path="./chroma_db")

# 2. 【关键修改】如果集合存在，先删除它，确保数据纯净
# 这样可以避免旧数据（如 physics 数据）干扰当前的测试
collection_name = "my_knowledge_base"
try:
    client.delete_collection(name=collection_name)
    print(f"已清除旧的集合：{collection_name}")
except Exception:
    pass # 如果集合不存在也没关系
# 3. 创建新集合
collection = client.get_or_create_collection(name=collection_name)


# 4. 【核心步骤】构建元数据 (自动分配 section)
texts = []
metadatas = []
ids = []

for i, doc in enumerate(split_docs):
    texts.append(doc.page_content)
    ids.append(f"id{i}")

    # --- 自动打标逻辑 ---
    if i == 0:
        section_type = "引言"  # 第 1 段
    elif i == num_chunks - 1:
        section_type = "结论"  # 最后 1 段
    else:
        section_type = "正文"  # 中间所有段

    # 构建元数据字典
    meta = {
        "source": "小说",
        "chunk_id": i + 1,
        "section": section_type  # 添加 section 字段
    }
    metadatas.append(meta)

print("正在存入数据...")
collection.add(
    documents=texts,
    metadatas=metadatas,
    ids=ids
)
print("数据存入成功！")

# 5. 查询数据 (核心步骤)
query_text = "故事的最后发生了什么？"
print(f"\n正在查询：'{query_text}'")

results = collection.query(
    query_texts=[query_text],
    n_results=2, # 返回最相关的 2 条
    include=["documents", "metadatas", "distances"] ,# 包含文档、元数据和距离
    where={"section": "结论"}
)

# 6. 展示结果
print("\n--- 查询结果 ---")
for i, doc in enumerate(results['documents'][0]):
    distance = results['distances'][0][i]
    meta = results['metadatas'][0][i]
    print(f"排名 {i+1}: {doc}")
    print(f"  来源: {meta['source']}, 片段: {meta['chunk_id']}, 类型={meta['section']}")
    print(f"  相似度距离: {distance:.4f} (越小越相似)\n")
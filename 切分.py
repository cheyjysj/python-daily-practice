from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter as RCTS

# 0. 准备数据
file_path = "C:/Users/sita9/Desktop/行业大数据分析大作业.docx"
loader = Docx2txtLoader(file_path)
docs = loader.load()
full_text = docs[0].page_content
print(f"📄 原文总字数：{len(full_text)}\n")

# 定义三种不同的配置方案
configs = [
    {"name": "方案 A: 大块少重叠", "size": 1000, "overlap": 50},
    {"name": "方案 B: 中等块标准重叠 (推荐)", "size": 700, "overlap": 100},
    {"name": "方案 C: 小块大重叠", "size": 200, "overlap":50}
]

print("=" * 60)
print("🔬 开始进行文本分割对比实验...")
print("=" * 60)

for cfg in configs:
    # 初始化切分器
    splitter = RCTS(
        chunk_size=cfg["size"],
        chunk_overlap=cfg["overlap"],
        separators=["","\n\n", "\n", ".", "!", "?", " ", ""]
    )

    # 执行切分动作：
    # 调用机器人的 split_documents 方法，把原始文档 docs 扔进去。
    # 结果：返回一个新的列表 split_docs，里面装着切好的几十个小文档对象。
    split_docs = splitter.split_documents(docs)


    # 计算统计数据
    num_chunks = len(split_docs)
    # 防止除以零,平均一个段落的字数
    avg_len = int(len(full_text) / num_chunks) if num_chunks > 0 else 0

    # 检查是否有句子被切断（简单检查：看最后一块是否以标点结尾）
    last_chunk = split_docs[-1].page_content.strip()

    # 定义常见的结束标点
    end_punctuations = (".", "!", "?", "。", "！", "？", "\n")
    is_cut_off = not last_chunk.endswith(end_punctuations)

    # --- 修复部分开始：全部使用双引号包裹 f-string ---
    print(f"\n【{cfg['name']}】")
    # 注意这里：外面用双引号 "，里面就可以放心用单引号 ' 取字典值了
    print(f"   设置：Size={cfg['size']}, Overlap={cfg['overlap']}")
    print(f"   结果：切成了 {num_chunks} 个片段")
    print(f"   平均长度：约 {avg_len} 字/片")

    # 预览前 50 个字，同样用双引号包裹
    preview = split_docs[-1].page_content[:300].replace("\n", " ")  # 把换行符替换掉，方便一行显示
    print(f'   首片段预览："{preview}..."')

    if is_cut_off:
        print(f"   ⚠️ 注意：末尾片段似乎未完整结束（可能被切断）")
    else:
        print(f"   ✅ 语义完整性较好")


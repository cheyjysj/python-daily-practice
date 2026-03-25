# 1. 导入正确的类：Docx2txtLoader (注意名字变了！)
from langchain_community.document_loaders import Docx2txtLoader

# 2. 指定文件路径
file_path = "C:/Users/sita9/Desktop/行业大数据分析大作业.docx"

try:
    # 3. 初始化加载器
    # Docx2txtLoader 专门用于提取 .docx 中的纯文本
    loader = Docx2txtLoader(file_path)

    # 4. 执行加载
    print("⏳ 正在解析 Word 文档...")
    documents = loader.load()

    # 5. 查看结果
    if not documents:
        print("⚠️ 警告：文件已读取，但没有提取到任何文字内容（可能是空文档或全是图片）。")
    else:
        print(f"✅ 加载成功！共提取到 {len(documents)} 个文档片段。")

        # 获取第一个文档的内容
        doc = documents[0]
        content = doc.page_content

        print("-" * 30)
        print("【文档内容预览】（前 500 字）：")
        # 防止内容太长刷屏，只显示前 500 字
        if len(content) > 500:
            print(content[:500] + "\n......(后文省略)")
        else:
            print(content)

        print("-" * 30)
        print("【字数统计】：")
        print(f"总字符数（含标点）：{len(content)}")
        # 简单估算中文字数（去除标点和空格的大概数量）
        chinese_chars = [c for c in content if '\u4e00' <= c <= '\u9fff']
        print(f"大概中文字数：{len(chinese_chars)}")

        print("-" * 30)
        print("【元数据】：")
        print(doc.metadata)

except FileNotFoundError:
    print(f"❌ 错误：找不到文件 '{file_path}'")
    print("💡 请检查文件路径是否正确，文件是否被移动或删除。")
except Exception as e:
    print(f"❌ 发生未知错误：{type(e).__name__}")
    print(f"💡 详细信息：{e}")
    print("💡 提示：如果是权限问题，请尝试关闭 Word 文档后再运行。")
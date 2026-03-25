# 1. 导入 TextLoader 类
from langchain_community.document_loaders import TextLoader

# 2. 指定文件路径
# 注意：如果文件和代码在同一文件夹，直接写文件名即可
file_path1 = "C:/Users/sita9/Desktop/input.txt"
file_path2 = "C:/Users/sita9/Desktop/input1.txt"

files = [file_path1, file_path2]
all_texts = ''
try:
    # 3. 初始化加载器
    # 就像告诉快递员：“去取 report.txt 这个包裹”
    for file in files:
        loader = TextLoader(file,encoding="utf-8")
        document = loader.load()
        all_texts += document[0].page_content

    print(f"总内容：{all_texts}")
    print(f"总字符数：{len(all_texts)}")
    # 5. 查看结果
    print(f"成功加载了 {len(document)} 个文档片段。")





except FileNotFoundError:
    print("错误：找不到文件！请检查文件名 'report.txt' 是否正确，或者文件是否在当前文件夹下。")
except Exception as e:
    print(f"发生了一个未知错误：{e}")
import os
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from chromadb.api.types import EmbeddingFunction, Documents
from dotenv import load_dotenv
import re

# 【修正】从 langchain_classic 导入
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.messages import HumanMessage, AIMessage

# --- 【新增】导入 LangChain 的 Chroma 包装器和检索器工具 ---
from langchain_chroma import Chroma  # 这是关键：把原生 Chroma 包装成 LangChain 能懂的对象
from langchain_core.embeddings import Embeddings # 用于定义嵌入接口
from typing import List # 类型提示

# 1. 初始化配置
load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")
base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

if not api_key:
    raise ValueError("致命错误：未找到 DEEPSEEK_API_KEY！请检查 .env 文件。")

# ==========================================
# 0. 配置部分
# ==========================================
# 设置 DeepSeek 的客户端 (它兼容 OpenAI 协议)
client_llm = OpenAI(api_key=api_key,base_url=base_url)
# 初始化 Chroma 客户端
chroma_client = chromadb.PersistentClient(path="./chroma_db_rag")
# 【新增】初始化 ConversationBufferMemory
# return_messages=True 表示内部存储为消息对象列表，但在获取历史记录时我们可以格式化为字符串
memory = ConversationBufferMemory(return_messages=True)


# 初始化 Embedding 模型
# --- 【新增】适配 LangChain 的 Embedding 类 ---
class LangChainBGEEmbeddings(Embeddings):
    def __init__(self, model_name="BAAI/bge-m3"):
        print(f"🔄 [LangChain适配器] 正在加载模型：{model_name}...")
        self.model = SentenceTransformer(model_name, trust_remote_code=True)
        print("✅ [LangChain适配器] 模型加载完成！")

    # 方法 1: 处理一批文档（用于存入数据库）
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embeddings.tolist()

    # 方法 2: 处理单个问题（用于检索）
    def embed_query(self, text: str) -> List[float]:
        # 直接调用上面的方法，取第一个结果
        return self.embed_documents([text])[0]


# ==========================================
# 1. 准备数据集 (从文档中读取并切分)
# ==========================================
raw_document_content = [
    "1.项目概述\n本项目旨在构建一个完整的电商数据仓库，以支撑企业对核心业务指标的分析然后进行决策。项目模拟了从2025年11月11日至2025年11月25日共15天的电商业务数据，包括每日新增订单、用户及商品信息。整个数据仓库采用经典的分层架构（ODS、DIM、DWD、DWS、ADS），通过自动化脚本实现了从原始数据采集、清洗、整合、轻度汇总到最终指标产出的全流程。技术栈主要基于Hadoop生态，利用HDFS进行分布式存储，DataX进行数据同步，Hive进行数据建模与计算，并采用ORC列式存储与Snappy压缩以优化性能和存储成本。",
    "2. 需求分析（电商指标体系）\n2.1明确业务目标，梳理北极星指标\n1.  业务目标：构建电商数据仓库，支持电商企业在“用户、商品、交易”三大业务域的精细化运营与数据驱动决策。\n1.  北极星指标：将“用户留存度”和“商品复购率”设为北极星指标，因为这两个指标直接反映了用户粘性和产品健康度，被视为一个关键导向指标。",
    "2.2 梳理业务流程，明确过程指标\n下面 我将使用 UJM模型从用户行为路径出发，梳理 用户 的关键行为路径 ；并细化模型拆解业务流程并分析过程指标：\n用户行为路径：\n注册 → 登录 → 浏览 → 下单 → 支付 → 评价/复购\n从上图可以看出，各个业务域的过程指标分别为：\n用户侧：活跃用户数、连续下单天数、留存率、流失/回流数\n商品侧：下单次数、下单人数、复购率\n交易侧：订单数、订单金额\n地域侧：各省份订单分布",
    "2.3 指标下钻分级，构建多层级数据指标体系\n基于电商业务特性与数仓分层架构，我 将指标体系分为四级，每级对应不同的管理层级与数据支持层级：\n| 指标层级|管理层级|数据支持层级|典型指标|\n| ---|---|---|---|\n| L1战略层指标|决策层|ADS层|用户留存率、商品复购率|\n| L2业务层指标|业务部门|DWS层|流失用户数、回流用户数、连续下单用户数、品类/省份订单统计|\n| L3过程层指标|运营团队|DWD层|用户下单明细、支付明细|\n| L4原子层指标|执行层|ODS/DIM层|原始业务数据、维度信息|",
    "3. 数仓设计\n3.1 概念设计（分层架构）\n本项目严格遵循数据仓库分层设计原则，将数据处理流程划分为清晰的五层，每层职责明确：\n1.ODS原始数据层：作为数据仓库的入口，直接存放从业务数据库（MySQL）通过DataX同步过来的原始数据。区分增量表（如order_info_inc）和全量快照表（如sku_info_full），并按天分区，保持数据的原始性和可追溯性。\n2.DIM维度层：存放经过清洗、整合后的维度数据。此层将ODS层分散的维度信息（如商品、地区、用户、日期）打宽成单一、完整的维度表（如dim_sku_full, dim_province_full）。其中，用户维度表采用累积快照方式，每个分区包含截至当日的所有历史用户。\n3.DWD明细数据层：构建以业务过程为核心的事务型事实表。此层将ODS层的数据进行关联、清洗、标准化，并转换为统一的分析粒度（如SKU粒度）。例如，dwd_trade_order_detail_inc表记录了每一次下单的明细事实。\n4.DWS汇总数据层：对DWD层的明细数据进行轻度聚合，形成面向主题、通用性强的汇总宽表。此层按不同统计周期（1日、7日）和不同粒度（用户、商品、品类、省份）预计算指标，极大提升了上层应用的查询效率。\n5.ADS应用数据服务层：面向具体的业务需求和应用场景，对DWS层的数据进行进一步的聚合、加工，形成可以直接用于展示最终指标结果表。",
    "3.2 逻辑设计（事实表、维度表）\n1.维度表:\n（1）dim_province_full: 地区维度表，整合了省份与大区信息。\n（2）dim_date: 日期维度表，包含日期ID、周、月、季度、是否工作日、节假日等属性。\n（3）dim_sku_full: 商品维度表，以SKU为核心，关联了其所属的一、二、三级品类名称，形成完整的商品描述。\n（4）dim_user_info: 用户维度表，采用拉链或累积快照模式，每个分区包含截至该日的所有有效用户信息。\n2.事实表 (Facts):\n事务型事实表:\n（1）dwd_trade_order_detail_inc:  下单事务事实表，记录每个用户对每个SKU的下单行为，粒度最细。\n（2）dwd_trade_payment_inc:  支付事务事实表，记录每个SKU对应的支付金额（按比例分摊），并与下单事实对齐。\n周期快照事实表 (DWS层):\n（1）dws_trade_user_sku_order_1d/7d:  用户 - 商品粒度的订单汇总表。\n（2）dws_trade_user_order_1d/7d:  用户粒度的订单汇总表。\n（3）dws_trade_category_order_1d:  品类粒度的订单汇总表。\n（4）dws_trade_province_order_1d:  省份粒度的订单汇总表。\n（5）dws_trade_user_consecutive_order_days:  用户连续下单天数表，属于比较特殊的累积快照事实表。",
    "3.3 物理设计（存储格式、分区）\n1.存储格式：除ODS层原始数据和临时表外，所有DIM、DWD、DWS层的表均采用 ORC (Optimized Row Columnar) 列式存储格式。ORC格式能显著减少I/O操作，提高查询性能.\n2.压缩算法：所有ORC表均启用 Snappy 压缩。Snappy在压缩速度和解压速度之间取得了良好平衡，适合大数据场景下的快速读写。\n3.分区策略：\n（1）ODS层：增量表按天分区（dt），全量表也按天做快照分区以对齐事实表。\n（2）DIM层：维度表（除dim_date外）均按天分区（dt），以支持SCD（缓慢变化维度）处理和与事实表高效JOIN。\n（3）DWD/DWS层：所有事实表和汇总表均按天分区（dt），这是处理大规模时间序列数据的标准做法，能有效避免全表扫描，提升查询效率。",
    "4. 数仓实现\n4.1 数据生成说明\n随机生成15天数据：\nCALL init_data('2025-11-11',50,30,30,TRUE);   CALL init_data('2025-11-12',50,30,30,FALSE); ... (省略中间日期) ... CALL init_data('2025-11-25',50,30,30,FALSE);\n上述语句为日期 2025-11-11 到 2025-11-25 生成连续 15 天的模拟业务数据。\n每天生成50 条新订单（order_incr_num=50），30 个新用户（user_incr_num=30），SKU 库保持 30 个商品（sku_num=30），仅第一天（11-11）清空表（if_truncate=TRUE），确保干净初始状态。后续日期（11-12 ~ 11-25）追加数据（if_truncate=FALSE），形成“增量”效果。",
    "4.2 ODS层实现\n创建在hdfs的路径，分为增量表和全量表，增量表按日期进行创建，全量表则不用：\n编写脚本create_hdfs_dirs.sh来运行后在hdfs创建目标路径...\nODS层表名的命名规范为：ods_表名_单分区增量全量标识（inc/full）。\n对于增量表，每天只新增当天数据，按天分区，加载方式采用每天DataX同步+LOAD当天分区。\n对于全量表，全量数据每天快照一次，因为要与事实表（如订单、日志）的分区字段对齐，便于关联查询，所以按天分区，但是每天内容相同，只需同步一次然后复制到所有分区。",
    "4.3 DIM 层实现\n以下是维度表的创建，分为地区，时间，商品和用户四个维度。\n（1）地区维度表（dim_province_full）: 创建外部表，为了与事实表的dt分区对齐，选择按天分区，便于高效JOIN；使用ORC列式存储格式，相比TextFile更省空间、查询更快；启动Snappy压缩。\n（2）日期维度表（dim_date）: 时间维度表的数据并不是来自于业务系统，而是手动写入，并且由于时间维度表数据的可预见性，无须每日导入，一般可一次性导入一年的数据。\n（3）商品维度表（dim_sku_full）: 基于四张 ODS 层的全量原始表：sku_info、base_category1_info、base_category2_info 和 base_category3_info 关联打宽形成。\n（4）用户维度表（dim_user_info）: 用户是增量产生的，每天增加30人，用户维度表需要累积历史用户，构建一张包含截至当日所有有效用户的维度表。",
    "4.4 DWD 层实现\n4.4.1交易域下单事务事务表 (dwd_trade_order_detail_inc): 以 ods_order_detail_inc 作为主表，通过 order_id 关联 ods_order_info_inc 获取订单维度信息，按天分区。\n4.4.2交易域支付事务事务表 (dwd_trade_payment_inc): 主表是payment_info_inc表，关联表是 order_info_inc表 和 order_detail_inc 表，将订单级支付记录转换为 SKU 粒度支付事实，按支付发生日期分区。",
    "4.5 DWS层实现\nDWS层作为数据仓库的轻度汇总层，其核心设计目标是为ADS层指标计算提供预处理数据。\n设计了以下8张DWS汇总表：\n1. dws_trade_user_sku_order_1d/7d: 交易域用户商品粒度订单最近1日/7日汇总表。\n2. dws_trade_user_order_1d/7d: 交易域用户粒度订单最近1日/7日汇总表。\n3. dws_trade_category_order_1d: 交易域品类粒度订单最近1日汇总表。\n4. dws_trade_province_order_1d: 交易域省份粒度订单最近1日汇总表。\n5. dws_trade_user_consecutive_order_days: 用户连续下单天数表。",
    "4.6 ADS 层实现（6+指标）\nADS 表用于存储面向分析的汇总结果。\n1. ads_user_lost_count: 流失用户数 (7日前下单，最近7日未下单)。\n2. ads_user_back_count: 回流用户数 (历史下单，最近7天未下单，统计日当天下单)。\n3. ads_user_retention_rate: 7天内用户留存率 (留存用户数 / 新增用户数)。\n4. ads_user_consecutive_order_3d: 最近7个自然日内连续3日下单活跃用户数。\n5. ads_sku_repeat_purchase_rate: 最近15日各商品的复购率。\n6. ads_category_order_stats: 各品类商品下单统计 (1, 7, 15日)。\n7. ads_province_order_stats: 各省份订单统计 (1, 7, 15日)。",
    "5. 数据可视化展示与分析\n5.1 七天内用户留存率: 新增用户首日活跃高，整体用户长期留存表现较弱，7日留存率普遍低于20%。\n5.2 最近7个自然日内连续下单活跃用户数: 连续活跃用户整体趋势先下降、后波动回升、再明显下滑。\n5.3 25号流失和回流用户情况: 25号流失用户15个，回流用户6个。流失率88.24%，回流率28.57%。系统“留不住人”的问题远比“唤得回人”更紧迫。\n5.4 最近15日各商品的复购率: 不同商品复购表现差异显著，LQTW复购率最高44.09%，jRDt最低32.56%。\n5.5 品类下单情况: 收纳用品订单量最高，造型品类去重下单用户数最多。\n5.6 各省份订单情况: 浙江用户活跃度最高且消费能力强；上海客单价全国领先；河北订单量最多但总金额偏低。",
    "6. 总结与展望\n通过本次电商数仓项目，深入理解了数据仓库分层架构的核心思想与实践价值，掌握了从ODS到DWS各层的建模逻辑与技术实现。巩固了Hive、HDFS、DataX等大数据工具的使用。整个过程虽有挑战，但每一步的完成都带来扎实的收获。体会到数据建设必须紧贴业务需求，同时兼顾可维护性与性能。作为大数据方向的学生，希望将这次项目中学到的数仓方法论应用到更复杂的场景中，探索流程自动化和数据质量校验。"
]

ids = [f"doc_{i}" for i in range(len(raw_document_content))]

# ==========================================
# 2. 初始化集合并存入数据
# ==========================================
collection_bge_name = "homework_rag_collection"
try:
    chroma_client.delete_collection(collection_bge_name)
except:
    pass

# bge_ef = BGE_M3_EmbeddingFunction(model_name="BAAI/bge-m3")
# embedding_model = chroma_client.get_or_create_collection(name=collection_bge_name, embedding_function=bge_ef)
#
# print("🚀 正在向量化并存入数据...")
# embedding_model.add(
#     documents=raw_document_content,
#     ids=ids
# )
# print(f"✅ 成功存入 {len(raw_document_content)} 条数据！\n")

# --- 【新增/替换】初始化 LangChain 向量库 ---

# 1. 实例化刚才定义的“翻译官”
embeddings_instance = LangChainBGEEmbeddings(model_name="BAAI/bge-m3")

# 2. 创建 LangChain 版的向量库对象
# 它直接接管你的 chroma_client 和 collection_name
vectorstore = Chroma(
    client=chroma_client,
    collection_name=collection_bge_name,
    embedding_function=embeddings_instance
)

# 3. 存入数据 (如果还没存的话)
# 注意：LangChain 的 add 方法参数略有不同，texts 对应 documents
if vectorstore._collection.count() == 0:
    print("🚀 正在向量化并存入数据 (LangChain 模式)...")
    vectorstore.add_texts(
        texts=raw_document_content,
        ids=ids
    )
    print(f"✅ 成功存入 {len(raw_document_content)} 条数据！\n")
else:
    print(f"ℹ️ 检测到库中已有 {vectorstore._collection.count()} 条数据，跳过存入步骤。\n")

# 4. 【核心魔法】配置高级检索器 (Retriever)
# 这里一次性开启了 MMR 和 阈值过滤！
retriever = vectorstore.as_retriever(
    search_type="mmr",  # 🔑 关键：开启 MMR (最大边际相关性) 模式
    search_kwargs={
        "k": 3,  # 最终只返回 3 条最棒的文档
        "fetch_k": 20,  # 🧠 MMR 专用：先从库里抓 20 条候选，从中挑选最多样的 3 条
        "lambda_mult": 0.5,  # ⚖️ MMR 权重：0.5 表示“相关性”和“多样性”五五开
        # (1.0=只看相关性，0.0=只看多样性)

        # ⚠️ 注意：Chroma 原生对 score_threshold 支持有限，
        # 如果报错，可以先注释掉下面这行，或者使用 filter 逻辑。
        # 这里我们先尝试加上，如果运行报错再移除。
        # "score_threshold": 0.6
    }
)
print("🎯 高级检索器已启动：模式=MMR, 候选池=20, 多样性权重=0.5")

# ==========================================
# 3. RAG 核心逻辑函数 (支持多轮对话)
# ==========================================
def ask_rag_bot(user_question, memory_obj):
    print(f"🤖 用户提问：{user_question}")

    # --- 步骤 A: 检索 (Retrieval) ---
    # --- 【新增/替换】步骤 A: 高级检索 ---
    print(f"🔍 正在使用 MMR 策略检索...")

    # 调用 retriever 获取文档
    # 返回的是一个 Document 对象列表，不再是字典
    retrieved_docs_objects = retriever.invoke(user_question)

    # 检查是否检索到内容 (阈值过滤的效果在这里体现)
    if not retrieved_docs_objects:
        print("⚠️ 警告：未检索到满足阈值的相关文档！")
        # 可以选择直接返回，或者让 LLM 回答不知道
        final_answer = "抱歉，知识库中没有找到与您问题足够相关的信息（相似度低于阈值）。"
        memory_obj.save_context({"input": user_question}, {"output": final_answer})
        return final_answer

    # 提取纯文本内容
    retrieved_docs = [doc.page_content for doc in retrieved_docs_objects]

    print(f"✅ 成功检索到 {len(retrieved_docs)} 条高质量文档：")
    for i, doc in enumerate(retrieved_docs):
        print(f"  [{i + 1}] {doc[:80]}...")  # 打印前 80 个字预览
    print("-" * 30)

    # --- 步骤 B: 构造 Prompt (Augmentation) ---
    context_text = "\n".join(retrieved_docs)

    # 【优化版】获取并格式化历史对话
    chat_history_list = memory_obj.load_memory_variables({})["history"]

    history_section = ""

    # 1. 判断列表是否不为空
    if chat_history_list:
        formatted_lines = []
        # 2. 遍历列表，把对象变成 "角色: 内容" 的格式
        for msg in chat_history_list:
            # 判断是用户消息还是 AI 消息
            if isinstance(msg, HumanMessage):
                role = "用户"
            elif isinstance(msg, AIMessage):
                role = "助手"
            else:
                role = "系统"

            formatted_lines.append(f"{role}: {msg.content}")

        # 3. 用换行符连接所有对话，并加上标记
        history_section = "\n--- 历史对话 ---\n" + "\n".join(formatted_lines) + "\n--- 结束历史 ---\n"

    prompt = f"""请根据以下参考信息和历史对话回答问题。
如果参考信息中没有答案，请直接说“不知道”，不要编造。
如果有历史对话，请结合上下文理解用户的指代（如“它”、“那个指标”）。

{history_section}

参考信息：
{context_text}

当前问题：{user_question}
回答："""

    # --- 步骤 C: 生成 (Generation) ---
    try:
        response = client_llm.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system",
                 "content": "你是一个基于《行业大数据分析大作业》文档的智能助手。请严格依据参考信息回答，并结合历史对话上下文。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=800
        )

        final_answer = response.choices[0].message.content

        # 【新增】保存当前对话到内存
        memory_obj.save_context({"input": user_question}, {"output": final_answer})

        return final_answer

    except Exception as e:
        return f"❌ 调用大模型失败：{str(e)}"


# ==========================================
# 4. 交互循环 (验收测试)
# ==========================================
if __name__ == "__main__":
    print("=" * 50)
    print("🎉 基于行业大数据分析大作业的 RAG 问答机器人已启动！")
    print("✨ 已启用 ConversationBufferMemory，支持多轮对话")
    print("(输入 'q' 退出，输入 'clear' 清空记忆)")
    print("=" * 50)

    while True:
        user_input = input("\n请输入问题: ").strip()
        if user_input.lower() in ['q', 'quit', 'exit']:
            print("👋 再见！")
            break

        # 可选功能：清空记忆
        if user_input.lower() == 'clear':
            memory.clear()
            print("🧹 记忆已清空！")
            continue

        if not user_input:
            continue

        answer = ask_rag_bot(user_input, memory)
        print(f"\n💡 机器人回答：{answer}\n")
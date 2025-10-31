"""
数据预处理模块
负责读取mds文件夹下的markdown文件，进行文本切分和向量化，
然后批量导入Milvus数据库（父子文档架构）
"""
import os
import sys
from pathlib import Path
import hashlib

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MDS_DATA_PATH, CATEGORIES
from utils.embedding_util import get_embedding_util
from utils.milvus_client import get_milvus_client
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DataProcessor:
    """数据预处理器"""
    
    def __init__(self):
        """
        初始化数据处理器
        
        组件：
            1. Embedding工具（向量化）
            2. Milvus客户端（数据库操作）
            3. 文本切分器（LangChain）
        """
        print("🔄 初始化数据处理器...")
        
        # 初始化Embedding工具
        self.embedding_util = get_embedding_util()
        
        # 初始化Milvus客户端
        self.milvus_client = get_milvus_client()
        
        # 初始化文本切分器（LangChain）
        # chunk_size=500: 每个块最多500个字符
        # chunk_overlap=50: 相邻块之间重叠50个字符（保证上下文连贯性）
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,  # 使用字符数计算长度
            separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""]  # 优先在段落、句子边界切分
        )
        
        print("✅ 数据处理器初始化完成")
    
    def generate_doc_id(self, category: str, filename: str) -> str:
        """
        生成文档唯一ID
        
        参数：
            category: 类别名称
            filename: 文件名
            
        返回：
            文档ID字符串
        
        说明：
            使用MD5哈希生成唯一ID，格式：md5(category_filename)[:16]
        """
        # 组合category和filename
        combined = f"{category}_{filename}"
        
        # 计算MD5哈希
        hash_obj = hashlib.md5(combined.encode('utf-8'))
        doc_id = hash_obj.hexdigest()[:16]  # 取前16位
        
        return f"{category[:2]}_{doc_id}"  # 添加类别前缀便于识别
    
    def load_markdown_files(self) -> dict:
        """
        加载mds文件夹下所有markdown文件
        
        返回：
            {
                "交易活动": [("文件名1.md", "文件内容1"), ...],
                "协议专区": [...],
                ...
            }
        
        流程：
            1. 遍历MDS_DATA_PATH下的5个类别文件夹
            2. 读取每个类别文件夹下的所有.md文件
            3. 按类别组织文件内容
        """
        print("🔄 正在加载markdown文件...")
        
        # 初始化结果字典
        docs_by_category = {category: [] for category in CATEGORIES}
        
        # 遍历每个类别文件夹
        for category in CATEGORIES:
            category_path = Path(MDS_DATA_PATH) / category
            
            # 检查文件夹是否存在
            if not category_path.exists():
                print(f"⚠️  类别文件夹不存在: {category_path}")
                continue
            
            # 遍历该类别下的所有markdown文件
            md_files = list(category_path.glob("*.md"))
            
            for md_file in md_files:
                try:
                    # 读取文件内容（使用utf-8编码）
                    with open(md_file, 'r', encoding='utf-8') as f:
                        content = f.read().strip()
                    
                    # 跳过空文件
                    if not content:
                        continue
                    
                    # 添加到结果字典
                    docs_by_category[category].append((md_file.name, content))
                    
                except Exception as e:
                    print(f"❌ 读取文件失败 {md_file}: {e}")
                    continue
            
            print(f"  ✅ {category}: {len(docs_by_category[category])} 个文件")
        
        # 统计总文件数
        total_files = sum(len(docs) for docs in docs_by_category.values())
        print(f"\n✅ 共加载 {total_files} 个markdown文件")
        
        return docs_by_category
    
    def process_and_insert(self):
        """
        处理所有文档并插入Milvus
        
        完整流程：
            1. 加载所有markdown文件
            2. 对每个文件：
               a. 生成doc_id
               b. 向量化整个文档（父文档）
               c. 使用LangChain切分文本
               d. 向量化每个文本块（子文档）
            3. 批量插入父文档到parent_docs集合
            4. 批量插入子文档到child_chunks集合
        """
        print("=" * 60)
        print("开始处理数据并导入Milvus")
        print("=" * 60)
        
        # 步骤1：加载所有文档
        docs_by_category = self.load_markdown_files()
        
        # 准备批量插入的数据
        parent_docs_to_insert = []  # 父文档列表
        child_chunks_to_insert = []  # 子块列表
        
        # 步骤2：处理每个类别的文档
        for category, docs in docs_by_category.items():
            print(f"\n🔄 正在处理类别: {category}")
            
            for filename, content in docs:
                try:
                    # 步骤2a：生成文档ID
                    doc_id = self.generate_doc_id(category, filename)
                    
                    # 步骤2b：向量化整个文档（父文档向量）
                    doc_vector = self.embedding_util.embed_text(content)
                    
                    # 步骤2c：使用LangChain切分文本
                    chunks = self.text_splitter.split_text(content)
                    chunk_count = len(chunks)
                    
                    # 步骤2d：向量化每个文本块（批量处理）
                    chunk_vectors = self.embedding_util.embed_batch(chunks)
                    
                    # 构建父文档数据
                    parent_doc = {
                        "doc_id": doc_id,
                        "doc_vector": doc_vector,
                        "category": category,
                        "filename": filename,
                        "full_content": content[:65535],  # 限制最大长度
                        "chunk_count": chunk_count
                    }
                    parent_docs_to_insert.append(parent_doc)
                    
                    # 构建子文档数据
                    for idx, (chunk, chunk_vector) in enumerate(zip(chunks, chunk_vectors)):
                        child_chunk = {
                            "chunk_id": f"{doc_id}_chunk_{idx}",
                            "vector": chunk_vector,
                            "category": category,
                            "parent_doc_id": doc_id,
                            "parent_doc_name": filename,
                            "content": chunk[:8192],  # 限制最大长度
                            "chunk_index": idx
                        }
                        child_chunks_to_insert.append(child_chunk)
                    
                    print(f"  ✅ {filename}: 切分为 {chunk_count} 个块")
                    
                except Exception as e:
                    print(f"  ❌ 处理文件失败 {filename}: {e}")
                    continue
        
        # 步骤3：批量插入父文档
        print(f"\n🔄 准备插入 {len(parent_docs_to_insert)} 个父文档...")
        self.milvus_client.insert_parent_docs(parent_docs_to_insert)
        
        # 步骤4：批量插入子文档（分批插入，避免一次性插入过多）
        print(f"\n🔄 准备插入 {len(child_chunks_to_insert)} 个子文档块...")
        
        # 每次插入100个块
        batch_size = 100
        for i in range(0, len(child_chunks_to_insert), batch_size):
            batch = child_chunks_to_insert[i:i+batch_size]
            self.milvus_client.insert_child_chunks(batch)
            print(f"  进度: {min(i+batch_size, len(child_chunks_to_insert))}/{len(child_chunks_to_insert)}")
        
        print("\n" + "=" * 60)
        print("✅ 数据导入完成！")
        print("=" * 60)
        print(f"父文档总数: {len(parent_docs_to_insert)}")
        print(f"子文档块总数: {len(child_chunks_to_insert)}")
        print("=" * 60)


def main():
    """
    主函数：执行完整的数据处理流程
    
    流程：
        1. 创建Milvus集合（如果不存在）
        2. 加载并处理数据
        3. 导入Milvus数据库
    """
    print("=" * 60)
    print("外卖RAG助手 - 数据预处理")
    print("=" * 60)
    
    # 初始化数据处理器
    processor = DataProcessor()
    
    # 创建Milvus集合
    print("\n🔄 创建Milvus集合...")
    processor.milvus_client.create_parent_collection()
    processor.milvus_client.create_child_collection()
    
    # 处理并插入数据
    processor.process_and_insert()
    
    print("\n✅ 全部完成！可以开始使用RAG系统了。")


if __name__ == "__main__":
    main()


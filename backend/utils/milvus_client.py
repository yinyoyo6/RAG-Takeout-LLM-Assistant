"""
Milvus向量数据库客户端
实现父子文档检索架构
"""
from pymilvus import (
    connections, Collection, FieldSchema, CollectionSchema,
    DataType, utility
)
import os
import sys

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MILVUS_HOST, MILVUS_PORT


class MilvusParentChildClient:
    """Milvus父子文档检索客户端"""
    
    def __init__(self, host=None, port=None):
        """
        初始化Milvus客户端并连接数据库
        
        参数：
            host: Milvus服务地址（默认使用配置文件）
            port: Milvus服务端口（默认使用配置文件）
        
        说明：
            连接Milvus数据库，初始化父文档和子文档集合
        """
        # 使用配置文件中的默认值
        self.host = host or MILVUS_HOST
        self.port = port or MILVUS_PORT
        
        print(f"🔄 正在连接Milvus数据库 ({self.host}:{self.port})...")
        
        try:
            # 连接Milvus（如果已连接会自动复用）
            connections.connect(
                alias="default",
                host=self.host,
                port=self.port
            )
            print("✅ Milvus连接成功！")
            
            # 初始化集合引用（如果集合不存在会在后续create方法中创建）
            self.parent_collection = None
            self.child_collection = None
            
            # 检查集合是否存在
            if utility.has_collection("parent_docs"):
                self.parent_collection = Collection("parent_docs")
                self.parent_collection.load()  # 加载到内存
                print("✅ 父文档集合已加载")
            
            if utility.has_collection("child_chunks"):
                self.child_collection = Collection("child_chunks")
                self.child_collection.load()  # 加载到内存
                print("✅ 子文档集合已加载")
                
        except Exception as e:
            raise RuntimeError(f"❌ 连接Milvus失败: {e}")
    
    def create_parent_collection(self):
        """
        创建父文档集合
        
        Schema字段：
            - doc_id: 文档唯一ID（主键）
            - doc_vector: 整个文档的向量表示（896维）
            - category: 类别（5类之一）
            - filename: 文件名
            - full_content: 完整文档内容
            - chunk_count: 子文档数量
        
        索引配置：
            - doc_vector使用IVF_FLAT索引（向量相似度搜索）
            - category使用标量索引（加速过滤）
        """
        print("🔄 正在创建父文档集合...")
        
        # 定义字段Schema
        fields = [
            # 主键字段：文档唯一ID
            FieldSchema(name="doc_id", dtype=DataType.VARCHAR, is_primary=True, max_length=256),
            # 向量字段：整个文档的向量表示（Qwen3-Embedding实际输出1024维）
            FieldSchema(name="doc_vector", dtype=DataType.FLOAT_VECTOR, dim=1024),
            # 类别字段：5个类别之一
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=50),
            # 文件名字段
            FieldSchema(name="filename", dtype=DataType.VARCHAR, max_length=256),
            # 完整内容字段（最大64KB）
            FieldSchema(name="full_content", dtype=DataType.VARCHAR, max_length=65535),
            # 子块数量字段
            FieldSchema(name="chunk_count", dtype=DataType.INT64)
        ]
        
        # 创建集合Schema
        schema = CollectionSchema(
            fields=fields,
            description="父文档集合，存储完整文档"
        )
        
        # 如果集合已存在，先删除
        if utility.has_collection("parent_docs"):
            utility.drop_collection("parent_docs")
            print("  已删除旧的父文档集合")
        
        # 创建集合
        self.parent_collection = Collection(
            name="parent_docs",
            schema=schema
        )
        
        # 创建向量索引（IVF_FLAT：倒排文件索引，适合中等规模数据）
        index_params = {
            "metric_type": "IP",  # 内积相似度（IP: Inner Product）
            "index_type": "IVF_FLAT",  # 索引类型
            "params": {"nlist": 128}  # 聚类中心数量
        }
        self.parent_collection.create_index(
            field_name="doc_vector",
            index_params=index_params
        )
        
        print("✅ 父文档集合创建成功！")
    
    def create_child_collection(self):
        """
        创建子文档集合
        
        Schema字段：
            - id: 自增主键
            - chunk_id: 块唯一标识
            - vector: 块向量（896维）
            - category: 类别
            - parent_doc_id: 父文档ID（关联parent_docs）
            - parent_doc_name: 父文档名称
            - content: 文本内容
            - chunk_index: 在父文档中的索引位置
        
        索引配置：
            - vector使用IVF_FLAT索引
            - category和parent_doc_id使用标量索引
        """
        print("🔄 正在创建子文档集合...")
        
        # 定义字段Schema
        fields = [
            # 主键字段：自增ID
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            # 块唯一标识
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=256),
            # 向量字段：块向量（Qwen3-Embedding实际输出1024维）
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=1024),
            # 类别字段
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=50),
            # 父文档ID（关联parent_docs.doc_id）
            FieldSchema(name="parent_doc_id", dtype=DataType.VARCHAR, max_length=256),
            # 父文档名称（便于追溯）
            FieldSchema(name="parent_doc_name", dtype=DataType.VARCHAR, max_length=256),
            # 文本内容（最大8KB）
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=8192),
            # 块索引（在父文档中的位置）
            FieldSchema(name="chunk_index", dtype=DataType.INT64)
        ]
        
        # 创建集合Schema
        schema = CollectionSchema(
            fields=fields,
            description="子文档集合，存储切分后的文本块"
        )
        
        # 如果集合已存在，先删除
        if utility.has_collection("child_chunks"):
            utility.drop_collection("child_chunks")
            print("  已删除旧的子文档集合")
        
        # 创建集合
        self.child_collection = Collection(
            name="child_chunks",
            schema=schema
        )
        
        # 创建向量索引
        index_params = {
            "metric_type": "IP",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128}
        }
        self.child_collection.create_index(
            field_name="vector",
            index_params=index_params
        )
        
        print("✅ 子文档集合创建成功！")
    
    def retrieve_parent_docs(self, query_vector: list, category: str, top_k: int = 5) -> list:
        """
        在父文档集合中检索（单类别）
        
        参数：
            query_vector: 查询向量（1024维）
            category: 类别名称（用于过滤）
            top_k: 返回前k个父文档
            
        返回：
            父文档ID列表
        
        检索流程：
            1. 使用category进行过滤（只在该类别中搜索）
            2. 向量相似度搜索
            3. 返回top_k个最相关的父文档ID
        """
        # 边界检查
        if self.parent_collection is None:
            raise RuntimeError("父文档集合未初始化，请先创建或加载集合")
        
        # 构建搜索参数
        search_params = {
            "metric_type": "IP",  # 内积相似度
            "params": {"nprobe": 10}  # 搜索的聚类数量（nprobe越大越精确但越慢）
        }
        
        # 构建过滤表达式（只搜索指定类别）
        expr = f'category == "{category}"'
        
        try:
            # 执行向量搜索
            results = self.parent_collection.search(
                data=[query_vector],  # 查询向量（需要是列表格式）
                anns_field="doc_vector",  # 向量字段名
                param=search_params,  # 搜索参数
                limit=top_k,  # 返回数量
                expr=expr,  # 过滤表达式
                output_fields=["doc_id", "filename"]  # 需要返回的字段
            )
            
            # 提取父文档ID列表
            parent_ids = [hit.entity.get('doc_id') for hit in results[0]]
            
            return parent_ids
            
        except Exception as e:
            print(f"❌ 父文档检索失败: {e}")
            return []
    
    def retrieve_parent_docs_multi_category(self, query_vector: list, categories: list, top_k_per_category: int = 3) -> list:
        """
        在父文档集合中检索（多类别联合检索）
        
        参数：
            query_vector: 查询向量（1024维）
            categories: 类别名称列表（例如：["协议专区", "交易活动"]）
            top_k_per_category: 每个类别返回前k个父文档（默认3）
            
        返回：
            父文档ID列表（去重后）
        
        检索流程：
            1. 在每个类别中分别检索top_k个文档
            2. 合并所有结果并去重
            3. 返回合并后的父文档ID列表
        
        优势：
            支持Top-K分类策略，避免单一分类错误导致漏检
            例如：在概率最高的2个类别中都检索，扩大召回范围
        """
        # 边界检查
        if self.parent_collection is None:
            raise RuntimeError("父文档集合未初始化，请先创建或加载集合")
        
        if not categories:
            print("⚠️ 类别列表为空，返回空结果")
            return []
        
        # 构建搜索参数
        search_params = {
            "metric_type": "IP",
            "params": {"nprobe": 10}
        }
        
        # 用于存储所有父文档ID（去重）
        all_parent_ids = []
        seen_ids = set()
        
        # 在每个类别中分别检索
        for category in categories:
            # 构建过滤表达式
            expr = f'category == "{category}"'
            
            try:
                # 执行向量搜索
                results = self.parent_collection.search(
                    data=[query_vector],
                    anns_field="doc_vector",
                    param=search_params,
                    limit=top_k_per_category,
                    expr=expr,
                    output_fields=["doc_id", "filename", "category"]
                )
                
                # 提取父文档ID并去重
                for hit in results[0]:
                    doc_id = hit.entity.get('doc_id')
                    if doc_id not in seen_ids:
                        all_parent_ids.append(doc_id)
                        seen_ids.add(doc_id)
                
                print(f"  [多类别检索] {category}: 找到 {len(results[0])} 个父文档")
                
            except Exception as e:
                print(f"⚠️ 类别 '{category}' 检索失败: {e}")
                continue
        
        print(f"  [多类别检索] 总计: {len(all_parent_ids)} 个父文档（去重后）")
        
        return all_parent_ids
    
    def retrieve_child_chunks(self, parent_doc_ids: list, query_vector: list, top_k: int = 10) -> list:
        """
        在子文档集合中检索指定父文档的所有子块
        
        参数：
            parent_doc_ids: 父文档ID列表（来自父文档检索）
            query_vector: 查询向量
            top_k: 返回前k个子块
            
        返回：
            子块内容列表
        
        检索流程：
            1. 构建过滤表达式：parent_doc_id in [id1, id2, ...]
            2. 在这些父文档的所有子块中进行向量检索
            3. 返回top_k个最相关的子块
        """
        # 边界检查
        if self.child_collection is None:
            raise RuntimeError("子文档集合未初始化，请先创建或加载集合")
        
        if not parent_doc_ids:
            return []
        
        # 构建过滤表达式：parent_doc_id in [id1, id2, ...]
        # 注意：Milvus的IN表达式需要每个值都加引号
        ids_str = ', '.join([f'"{pid}"' for pid in parent_doc_ids])
        expr = f'parent_doc_id in [{ids_str}]'
        
        # 构建搜索参数
        search_params = {
            "metric_type": "IP",
            "params": {"nprobe": 10}
        }
        
        try:
            # 执行向量搜索
            results = self.child_collection.search(
                data=[query_vector],  # 查询向量
                anns_field="vector",  # 向量字段名
                param=search_params,  # 搜索参数
                limit=top_k,  # 返回数量
                expr=expr,  # 过滤表达式（只在指定父文档的子块中搜索）
                output_fields=["content", "parent_doc_name", "chunk_index"]  # 返回字段
            )
            
            # 提取子块内容列表（包含元信息）
            chunks = []
            for hit in results[0]:
                # Milvus的entity访问方式：使用字典访问或get方法
                try:
                    # 尝试字典访问方式
                    content = hit.entity['content'] if 'content' in hit.entity else ''
                    source = hit.entity['parent_doc_name'] if 'parent_doc_name' in hit.entity else '未知来源'
                    chunk_index = hit.entity['chunk_index'] if 'chunk_index' in hit.entity else 0
                except (KeyError, TypeError):
                    # 如果字典访问失败，尝试属性访问
                    content = getattr(hit.entity, 'content', '')
                    source = getattr(hit.entity, 'parent_doc_name', '未知来源')
                    chunk_index = getattr(hit.entity, 'chunk_index', 0)
                
                chunk_info = {
                    'content': content,
                    'source': source,
                    'chunk_index': chunk_index,
                    'score': hit.distance  # 相似度得分
                }
                chunks.append(chunk_info)
            
            return chunks
            
        except Exception as e:
            print(f"❌ 子块检索失败: {e}")
            return []
    
    def insert_parent_docs(self, parent_docs: list):
        """
        批量插入父文档
        
        参数：
            parent_docs: 父文档列表，每个元素是字典，包含所有字段
                示例：[{
                    "doc_id": "doc_001",
                    "doc_vector": [0.1, 0.2, ...],  # 896维
                    "category": "交易活动",
                    "filename": "美团外卖平台送餐服务管理规范.md",
                    "full_content": "文档全文...",
                    "chunk_count": 10
                }, ...]
        
        返回：
            插入的文档数量
        """
        if not parent_docs:
            return 0
        
        try:
            # 执行批量插入
            self.parent_collection.insert(parent_docs)
            
            # 刷新（确保数据持久化）
            self.parent_collection.flush()
            
            print(f"✅ 成功插入 {len(parent_docs)} 个父文档")
            return len(parent_docs)
            
        except Exception as e:
            print(f"❌ 插入父文档失败: {e}")
            return 0
    
    def insert_child_chunks(self, child_chunks: list):
        """
        批量插入子文档块
        
        参数：
            child_chunks: 子块列表，每个元素是字典
                示例：[{
                    "chunk_id": "doc_001_chunk_0",
                    "vector": [0.1, 0.2, ...],  # 896维
                    "category": "交易活动",
                    "parent_doc_id": "doc_001",
                    "parent_doc_name": "美团外卖平台送餐服务管理规范.md",
                    "content": "一、【目的】为了规范...",
                    "chunk_index": 0
                }, ...]
        
        返回：
            插入的块数量
        """
        if not child_chunks:
            return 0
        
        try:
            # 执行批量插入
            self.child_collection.insert(child_chunks)
            
            # 刷新
            self.child_collection.flush()
            
            print(f"✅ 成功插入 {len(child_chunks)} 个子文档块")
            return len(child_chunks)
            
        except Exception as e:
            print(f"❌ 插入子文档块失败: {e}")
            return 0


# 全局单例实例
_milvus_client_instance = None

def get_milvus_client():
    """
    获取Milvus客户端单例实例
    
    返回：
        MilvusParentChildClient实例
    """
    global _milvus_client_instance
    if _milvus_client_instance is None:
        _milvus_client_instance = MilvusParentChildClient()
    return _milvus_client_instance


# 测试代码
if __name__ == "__main__":
    print("=" * 50)
    print("测试Milvus客户端")
    print("=" * 50)
    
    # 初始化客户端
    client = get_milvus_client()
    
    # 创建集合
    print("\n创建集合...")
    client.create_parent_collection()
    client.create_child_collection()
    
    print("\n✅ Milvus客户端测试完成！")


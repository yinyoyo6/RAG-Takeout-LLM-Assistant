"""
Reranker重排序模块
使用CrossEncoder对检索结果进行重排序，提升相关性
完全参考示例代码实现
"""
from sentence_transformers import CrossEncoder
import os
import sys

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODELS_CACHE_DIR


class Reranker:
    """CrossEncoder重排序器"""
    
    def __init__(self):
        """
        初始化CrossEncoder模型
        
        流程：
        1. 设置缓存路径（使用HF Mirror加速下载）
        2. 加载cross-encoder/mmarco-mMiniLMv2-L12-H384-v1模型
        
        说明：
            mmarco-mMiniLMv2-L12-H384-v1是多语言CrossEncoder模型
            专门用于passage ranking任务，支持中文
        """
        # 确保缓存目录存在
        reranker_cache_dir = os.path.join(MODELS_CACHE_DIR, "reranker")
        os.makedirs(reranker_cache_dir, exist_ok=True)
        
        # 设置环境变量（HuggingFace镜像加速）
        os.environ['TRANSFORMERS_CACHE'] = reranker_cache_dir
        os.environ['HF_HOME'] = reranker_cache_dir
        os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
        
        print("🔄 正在加载CrossEncoder Reranker模型...")
        
        try:
            # 加载CrossEncoder模型（首次运行会自动从HF Mirror下载）
            # 模型名称：cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
            self.cross_encoder = CrossEncoder('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')
            print("✅ Reranker模型加载成功！")
            
        except Exception as e:
            raise RuntimeError(f"❌ 加载Reranker模型失败: {e}")
    
    def rerank(self, query: str, retrieved_chunks: list, top_k: int = 3) -> list:
        """
        使用CrossEncoder对检索结果重排序
        
        参数：
            query: 用户查询文本
            retrieved_chunks: 初次检索得到的文档列表
            top_k: 返回前k个最相关的文档（默认3个）
            
        返回：
            重排序后的top_k文档列表
        
        算法流程：
            1. 构造(query, chunk)对 - 每个检索结果都与query配对
            2. 使用CrossEncoder计算每对的相关性分数
            3. 按分数降序排序
            4. 返回前top_k个文档
        
        为什么需要Rerank：
            向量检索（Embedding相似度）是粗排，可能不够精确
            CrossEncoder是精排，对query和doc进行深度交互计算，更准确
        """
        # 边界检查：如果检索结果为空，直接返回空列表
        if not retrieved_chunks:
            return []
        
        # 边界检查：如果检索结果少于top_k，调整top_k
        top_k = min(top_k, len(retrieved_chunks))
        
        # 判断输入格式：字典还是字符串
        is_dict_format = isinstance(retrieved_chunks[0], dict)
        
        # 步骤1：提取文本内容用于计算相似度
        if is_dict_format:
            # 字典格式：提取content字段
            chunk_texts = [chunk['content'] for chunk in retrieved_chunks]
        else:
            # 字符串格式：直接使用
            chunk_texts = retrieved_chunks
        
        # 步骤2：构造(query, chunk_text)对
        # 每个chunk都要与query配对，用于计算相关性
        pairs = [(query, text) for text in chunk_texts]
        
        # 步骤3：使用CrossEncoder计算相关性分数
        # predict方法返回每对的得分，分数越高表示越相关
        scores = self.cross_encoder.predict(pairs)
        
        # 步骤4：按分数降序排序
        # zip将原始chunks（包含元信息）和scores打包成(chunk, score)元组
        # sorted按score降序排列（reverse=True）
        ranked = sorted(zip(retrieved_chunks, scores), key=lambda x: x[1], reverse=True)
        
        # 步骤5：返回top_k个文档（保持原格式：字典或字符串）
        # 只取chunk部分，丢弃score
        return [chunk for chunk, _ in ranked][:top_k]
    
    def rerank_with_scores(self, query: str, retrieved_chunks: list, top_k: int = 3) -> list:
        """
        重排序并返回分数（用于调试和分析）
        
        参数：
            query: 用户查询
            retrieved_chunks: 检索结果
            top_k: 返回前k个
            
        返回：
            [(chunk, score), ...] 列表，按score降序排列
        """
        if not retrieved_chunks:
            return []
        
        top_k = min(top_k, len(retrieved_chunks))
        
        # 构造配对
        pairs = [(query, chunk) for chunk in retrieved_chunks]
        
        # 计算分数
        scores = self.cross_encoder.predict(pairs)
        
        # 排序并返回(chunk, score)元组
        ranked = sorted(zip(retrieved_chunks, scores), key=lambda x: x[1], reverse=True)
        
        return ranked[:top_k]


# 全局单例实例
_reranker_instance = None

def get_reranker():
    """
    获取Reranker单例实例
    
    返回：
        Reranker实例
    
    说明：
        使用单例模式，避免重复加载模型
    """
    global _reranker_instance
    if _reranker_instance is None:
        _reranker_instance = Reranker()
    return _reranker_instance


def rerank(query: str, retrieved_chunks: list, top_k: int = 3) -> list:
    """
    便捷函数：重排序检索结果
    
    参数：
        query: 用户查询
        retrieved_chunks: 初次检索结果
        top_k: 返回前k个
        
    返回：
        重排序后的文档列表
    """
    reranker = get_reranker()
    return reranker.rerank(query, retrieved_chunks, top_k)


# 测试代码
if __name__ == "__main__":
    print("=" * 50)
    print("测试Reranker模块")
    print("=" * 50)
    
    # 初始化Reranker
    reranker = get_reranker()
    
    # 模拟检索结果（这些是示例文档）
    query = "外卖优惠券怎么使用？"
    retrieved_docs = [
        "美团外卖红包是平台发行和认可的购物券，可由其合法持有者在有效期间内按照相关规则和条件使用。",
        "配送费根据订单金额和配送距离计算。订单满50元免配送费。",
        "优惠券需在订单总价满一定金额后方可使用，且不可叠加使用。部分优惠券仅限特定餐厅或时间段使用。",
        "如果外卖配送异常（如迟到、错误菜品），可联系外卖平台客服或通过APP反馈问题。",
        "红包有品类、金额及有效期限制，需要在对应品类/品牌/门店/商品下且满足限制金额后才可使用。"
    ]
    
    print(f"\n查询: {query}")
    print(f"初次检索结果数: {len(retrieved_docs)}")
    print("\n" + "=" * 50)
    
    # 重排序并显示分数
    ranked_results = reranker.rerank_with_scores(query, retrieved_docs, top_k=3)
    
    print("\nRerank后的Top3结果：")
    for i, (doc, score) in enumerate(ranked_results, 1):
        print(f"\n【第{i}名】 (得分: {score:.4f})")
        print(f"内容: {doc}")
    
    # 测试便捷函数
    print("\n" + "=" * 50)
    print("使用便捷函数rerank():")
    top3_docs = rerank(query, retrieved_docs, top_k=3)
    for i, doc in enumerate(top3_docs, 1):
        print(f"{i}. {doc}")


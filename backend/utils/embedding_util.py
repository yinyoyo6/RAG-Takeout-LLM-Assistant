"""
向量化工具模块
使用Qwen3-Embedding-0.6B模型将文本转换为1024维向量
采用Qwen官方推荐的ModelScope + Transformers方式
"""
from transformers import AutoModel, AutoTokenizer
from modelscope.hub.snapshot_download import snapshot_download
import torch
import os
import sys

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODELS_CACHE_DIR, QWEN_EMBEDDING_PATH

class EmbeddingUtil:
    """文本向量化工具类 - 使用Qwen官方transformers方式"""
    
    def __init__(self):
        """
        初始化Embedding模型
        
        流程：
        1. 检查本地是否已有模型
        2. 如果没有，从ModelScope下载
        3. 使用AutoModel和AutoTokenizer加载（Qwen官方推荐方式）
        """
        # 确保模型缓存目录存在
        os.makedirs(MODELS_CACHE_DIR, exist_ok=True)
        
        # 设置环境变量（HuggingFace镜像加速）
        os.environ['TRANSFORMERS_CACHE'] = MODELS_CACHE_DIR
        os.environ['HF_HOME'] = MODELS_CACHE_DIR
        os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
        
        print("🔄 正在加载Qwen3-Embedding模型...")
        
        try:
            # 尝试直接加载本地模型路径
            if os.path.exists(QWEN_EMBEDDING_PATH):
                print(f"✅ 使用本地模型: {QWEN_EMBEDDING_PATH}")
                model_path = QWEN_EMBEDDING_PATH
            else:
                # 如果本地没有，从ModelScope下载
                print("📥 从ModelScope下载Qwen3-Embedding-0.6B...")
                model_path = snapshot_download(
                    'qwen/Qwen3-Embedding-0.6B',
                    revision='master',
                    cache_dir=MODELS_CACHE_DIR
                )
                print(f"✅ 模型下载完成: {model_path}")
            
            # 使用Qwen官方推荐的transformers方式加载
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True
            )
            self.model = AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True
            )
            
            # 设置为评估模式（不训练）
            self.model.eval()
            
            # 如果有GPU则使用GPU
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model.to(self.device)
            
            print(f"✅ Embedding模型加载成功！设备: {self.device}")
                
        except Exception as e:
            raise RuntimeError(f"❌ 加载Embedding模型失败: {e}")
    
    def embed_text(self, text: str) -> list:
        """
        将文本转换为向量（使用transformers方式）
        
        参数：
            text: 输入文本字符串
            
        返回：
            1024维的向量列表（Python list格式，便于存入Milvus）
        
        说明：
            - Qwen3-Embedding-0.6B模型输出维度为1024
            - 使用mean pooling策略提取句子向量
        """
        with torch.no_grad():  # 不计算梯度，节省内存
            # 使用tokenizer编码文本
            inputs = self.tokenizer(
                text,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)
            
            # 获取模型输出
            outputs = self.model(**inputs)
            
            # 使用mean pooling：对所有token的embedding取平均
            # last_hidden_state形状: (batch_size, seq_len, hidden_size)
            embeddings = outputs.last_hidden_state.mean(dim=1)
            
            # 转换为CPU并转为Python列表
            vector = embeddings.cpu().numpy()[0].tolist()
            
        return vector
    
    def embed_batch(self, texts: list, batch_size: int = 32) -> list:
        """
        批量向量化文本（提升效率）
        
        参数：
            texts: 文本列表
            batch_size: 批次大小，可根据内存调整
            
        返回：
            向量列表，每个元素是一个1024维向量
        
        说明：
            批量处理比逐个处理更快，适合数据预处理阶段
        """
        all_vectors = []
        
        # 分批处理
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            with torch.no_grad():
                # 批量编码
                inputs = self.tokenizer(
                    batch_texts,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=512
                ).to(self.device)
                
                # 获取模型输出
                outputs = self.model(**inputs)
                
                # Mean pooling
                embeddings = outputs.last_hidden_state.mean(dim=1)
                
                # 转换为列表
                batch_vectors = embeddings.cpu().numpy().tolist()
                all_vectors.extend(batch_vectors)
            
            # 显示进度
            print(f"📊 已处理: {min(i + batch_size, len(texts))}/{len(texts)}")
        
        return all_vectors


# 全局单例实例（避免重复加载模型）
_embedding_util_instance = None

def get_embedding_util():
    """
    获取EmbeddingUtil单例实例
    
    返回：
        EmbeddingUtil实例
    
    说明：
        使用单例模式，确保整个应用只加载一次模型，节省内存
    """
    global _embedding_util_instance
    if _embedding_util_instance is None:
        _embedding_util_instance = EmbeddingUtil()
    return _embedding_util_instance


def embed_text(text: str) -> list:
    """
    便捷函数：将文本转换为向量
    
    参数：
        text: 输入文本
        
    返回：
        1024维向量列表
    """
    util = get_embedding_util()
    return util.embed_text(text)


# 测试代码
if __name__ == "__main__":
    # 测试向量化功能
    print("=" * 50)
    print("测试Embedding工具")
    print("=" * 50)
    
    # 初始化
    util = get_embedding_util()
    
    # 单条文本测试
    test_text = "外卖优惠券的使用规则是什么？"
    vector = util.embed_text(test_text)
    print(f"\n文本: {test_text}")
    print(f"向量维度: {len(vector)}")
    print(f"向量前5个值: {vector[:5]}")
    
    # 批量测试
    test_texts = [
        "如何取消订单？",
        "配送时间多久？",
        "红包怎么使用？"
    ]
    vectors = util.embed_batch(test_texts)
    print(f"\n批量向量化测试:")
    print(f"输入文本数: {len(test_texts)}")
    print(f"输出向量数: {len(vectors)}")
    print(f"每个向量维度: {len(vectors[0])}")


"""
项目配置文件
包含所有环境变量和路径配置
"""
import os

# Milvus配置（Docker容器间通信）
# 容器访问另一个容器的Milvus，通过宿主机端口映射
MILVUS_HOST = os.getenv("MILVUS_HOST", "host.docker.internal")  # 通过宿主机访问
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")

# Ollama配置（Docker容器访问宿主机）
# host.docker.internal 在Docker中指向宿主机
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434/v1")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "my-qwen3-4b:latest")

# vLLM配置（宿主机直接访问本地服务）
# 在宿主机上使用localhost，在Docker中使用host.docker.internal
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8001/v1")
VLLM_MODEL = os.getenv("VLLM_MODEL", "Qwen3-0.6B")

# 模型缓存路径
MODELS_CACHE_DIR = "/root/workdir/project/backend/models"
BERT_MODEL_PATH = "/root/workdir/models--bert-base-chinese"
QWEN_EMBEDDING_PATH = "/root/workdir/models/models/qwen/Qwen3-Embedding-0___6B"

# HuggingFace镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['TRANSFORMERS_CACHE'] = MODELS_CACHE_DIR
os.environ['SENTENCE_TRANSFORMERS_HOME'] = MODELS_CACHE_DIR
os.environ['HF_HOME'] = MODELS_CACHE_DIR

# 数据路径
MDS_DATA_PATH = "/root/workdir/mds"

# 硅基流动API（预留）
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY", "your_api_key_here")
SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1/chat/completions"

# 五个知识库类别
CATEGORIES = ["交易活动", "协议专区", "市场管理", "招商入住", "营销活动"]


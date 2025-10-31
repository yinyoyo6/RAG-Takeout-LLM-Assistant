#!/bin/bash

# vLLM启动脚本
# 提供OpenAI兼容的API服务，用于RAG系统

# 激活conda环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate AI_env

# 检查CUDA是否可用
echo "🔍 检查GPU可用性..."
GPU_AVAILABLE=$(python -c "import torch; print('1' if torch.cuda.is_available() else '0')" 2>/dev/null || echo "0")

if [ "$GPU_AVAILABLE" = "0" ]; then
    echo "⚠️  警告: GPU不可用，vLLM无法启动"
    echo "   容器需要 --gpus all 参数才能访问GPU"
    echo "   建议: 使用Ollama引擎（已配置）"
    echo ""
    echo "❌ 跳过vLLM启动"
    exit 1
fi

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0  # 使用第一张GPU

# 模型路径
MODEL_PATH="/root/workdir/models/models/qwen/Qwen3-0___6B"

# 启动vLLM服务
echo "正在启动vLLM服务（GPU模式）..."
echo "模型: $MODEL_PATH"
echo "端口: 8001"
echo "API端点: http://0.0.0.0:8001/v1"

python -m vllm.entrypoints.openai.api_server \
    --host 0.0.0.0 \
    --port 8001 \
    --model "$MODEL_PATH" \
    --served-model-name "Qwen3-0.6B" \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.80 \
    --dtype auto \
    --trust-remote-code


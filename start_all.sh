#!/bin/bash

##############################################
# RAG系统一键启动脚本
# 功能：启动Django后端、vLLM引擎、前端服务
##############################################

set -e  # 遇到错误立即退出

echo "========================================="
echo "🚀 RAG系统启动中..."
echo "========================================="
echo ""

# 颜色定义
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# 项目路径
PROJECT_ROOT="/root/workdir/project"
BACKEND_DIR="$PROJECT_ROOT/backend"
FRONTEND_DIR="$PROJECT_ROOT/frontend"

# 日志目录
LOG_DIR="/tmp/rag_logs"
mkdir -p "$LOG_DIR"

# Conda环境
CONDA_ENV="AI_env"

echo "【1/5】检查Conda环境..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate $CONDA_ENV
echo -e "${GREEN}✅ Conda环境已激活: $CONDA_ENV${NC}"
echo ""

echo "【2/5】启动Django后端（端口8888）..."
cd "$BACKEND_DIR"
nohup python manage.py runserver 0.0.0.0:8888 > "$LOG_DIR/django.log" 2>&1 &
DJANGO_PID=$!
echo -e "${GREEN}✅ Django已启动 (PID: $DJANGO_PID)${NC}"
echo "   日志: $LOG_DIR/django.log"
echo ""

echo "【3/5】启动vLLM服务（端口8001）..."
cd "$BACKEND_DIR"
if bash start_vllm.sh > "$LOG_DIR/vllm.log" 2>&1 & then
    VLLM_PID=$!
    echo -e "${GREEN}✅ vLLM已启动 (PID: $VLLM_PID)${NC}"
    echo "   日志: $LOG_DIR/vllm.log"
else
    echo -e "${YELLOW}⚠️  vLLM启动失败（将使用Ollama引擎）${NC}"
    echo "   日志: $LOG_DIR/vllm.log"
fi
echo ""

echo "【4/5】启动前端Vite（端口5173）..."
cd "$FRONTEND_DIR"
nohup npm run dev > "$LOG_DIR/vite.log" 2>&1 &
VITE_PID=$!
echo -e "${GREEN}✅ 前端已启动 (PID: $VITE_PID)${NC}"
echo "   日志: $LOG_DIR/vite.log"
echo ""

echo "【5/5】等待服务就绪..."
sleep 8

echo ""
echo "========================================="
echo "📊 服务状态检查"
echo "========================================="
echo ""

# 检查Django
if curl -s http://localhost:8888/api/health > /dev/null 2>&1; then
    echo -e "${GREEN}✅ Django后端: 正常${NC} (http://localhost:8888)"
else
    echo -e "${RED}❌ Django后端: 启动中或异常${NC}"
    echo "   查看日志: tail -f $LOG_DIR/django.log"
fi

# 检查vLLM
if ps aux | grep "vllm.entrypoints" | grep -v grep > /dev/null 2>&1; then
    echo -e "${GREEN}✅ vLLM引擎: 正常${NC} (端口8001)"
else
    echo -e "${YELLOW}⚠️  vLLM引擎: 启动中（需要1-2分钟加载模型）${NC}"
    echo "   查看日志: tail -f $LOG_DIR/vllm.log"
fi

# 检查前端
if curl -s http://localhost:5173 > /dev/null 2>&1; then
    echo -e "${GREEN}✅ 前端服务: 正常${NC} (http://localhost:5173)"
else
    echo -e "${YELLOW}⚠️  前端服务: 启动中${NC}"
    echo "   查看日志: tail -f $LOG_DIR/vite.log"
fi

echo ""
echo "========================================="
echo "🎯 访问地址"
echo "========================================="
echo ""
echo "  【Windows浏览器】"
echo "    前端界面: http://localhost:10001"
echo "    后端API:  http://localhost:8888/api/health"
echo ""
echo "  【容器内部】"
echo "    前端界面: http://localhost:5173"
echo "    后端API:  http://localhost:8888"
echo ""
echo "========================================="
echo "📝 常用命令"
echo "========================================="
echo ""
echo "  查看所有日志:"
echo "    tail -f $LOG_DIR/*.log"
echo ""
echo "  停止所有服务:"
echo "    bash $PROJECT_ROOT/stop_all.sh"
echo ""
echo "  重启服务:"
echo "    bash $PROJECT_ROOT/stop_all.sh && bash $PROJECT_ROOT/start_all.sh"
echo ""
echo "========================================="
echo "✅ 启动完成！"
echo "========================================="
echo ""
echo -e "${YELLOW}提示: vLLM需要1-2分钟加载模型，请耐心等待${NC}"
echo ""


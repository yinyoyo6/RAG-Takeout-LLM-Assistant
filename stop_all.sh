#!/bin/bash

##############################################
# RAG系统一键停止脚本
# 功能：停止Django后端、vLLM引擎、前端服务
##############################################

echo "========================================="
echo "🛑 停止RAG系统所有服务..."
echo "========================================="
echo ""

# 颜色定义
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# 停止Django
echo "【1/3】停止Django后端..."
DJANGO_PIDS=$(ps aux | grep "manage.py runserver" | grep -v grep | awk '{print $2}')
if [ -n "$DJANGO_PIDS" ]; then
    echo "$DJANGO_PIDS" | xargs kill -9 2>/dev/null
    echo -e "${GREEN}✅ Django已停止${NC}"
else
    echo "   Django未运行"
fi
echo ""

# 停止vLLM
echo "【2/3】停止vLLM引擎..."
VLLM_PIDS=$(ps aux | grep "vllm.entrypoints\|start_vllm.sh" | grep -v grep | awk '{print $2}')
if [ -n "$VLLM_PIDS" ]; then
    echo "$VLLM_PIDS" | xargs kill -9 2>/dev/null
    echo -e "${GREEN}✅ vLLM已停止${NC}"
else
    echo "   vLLM未运行"
fi
echo ""

# 停止前端Vite
echo "【3/3】停止前端Vite..."
VITE_PIDS=$(ps aux | grep "vite\|node.*5173" | grep -v grep | awk '{print $2}')
if [ -n "$VITE_PIDS" ]; then
    echo "$VITE_PIDS" | xargs kill -9 2>/dev/null
    echo -e "${GREEN}✅ 前端已停止${NC}"
else
    echo "   前端未运行"
fi
echo ""

echo "========================================="
echo "📊 检查残留进程..."
echo "========================================="
echo ""

# 检查是否还有残留
REMAINING=$(ps aux | grep -E "manage.py|vllm|vite" | grep -v grep | wc -l)
if [ "$REMAINING" -eq 0 ]; then
    echo -e "${GREEN}✅ 所有服务已完全停止${NC}"
else
    echo -e "${RED}⚠️  发现残留进程:${NC}"
    ps aux | grep -E "manage.py|vllm|vite" | grep -v grep
    echo ""
    echo "如需强制清理，请手动执行:"
    echo "  pkill -9 -f 'manage.py|vllm|vite'"
fi

echo ""
echo "========================================="
echo "✅ 停止完成！"
echo "========================================="
echo ""


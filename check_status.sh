#!/bin/bash

##############################################
# RAG系统状态检查脚本
##############################################

# 颜色定义
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo "========================================="
echo "📊 RAG系统状态检查"
echo "========================================="
echo ""

# 检查Django进程
echo -e "${BLUE}【Django后端】${NC}"
DJANGO_PIDS=$(ps aux | grep "manage.py runserver" | grep -v grep)
if [ -n "$DJANGO_PIDS" ]; then
    echo -e "${GREEN}✅ 运行中${NC}"
    echo "$DJANGO_PIDS" | head -2
    # 测试API
    if curl -s http://localhost:8888/api/health > /dev/null 2>&1; then
        echo -e "${GREEN}   API响应: 正常${NC}"
    else
        echo -e "${RED}   API响应: 异常${NC}"
    fi
else
    echo -e "${RED}❌ 未运行${NC}"
fi
echo ""

# 检查vLLM进程
echo -e "${BLUE}【vLLM引擎】${NC}"
VLLM_PIDS=$(ps aux | grep "vllm.entrypoints" | grep -v grep)
if [ -n "$VLLM_PIDS" ]; then
    echo -e "${GREEN}✅ 运行中${NC}"
    echo "$VLLM_PIDS" | head -1
else
    echo -e "${RED}❌ 未运行${NC}"
fi
echo ""

# 检查前端Vite进程
echo -e "${BLUE}【前端Vite】${NC}"
VITE_PIDS=$(ps aux | grep "vite" | grep -v grep | head -1)
if [ -n "$VITE_PIDS" ]; then
    echo -e "${GREEN}✅ 运行中${NC}"
    echo "$VITE_PIDS"
    # 测试前端
    if curl -s http://localhost:5173 > /dev/null 2>&1; then
        echo -e "${GREEN}   前端响应: 正常${NC}"
    else
        echo -e "${RED}   前端响应: 异常${NC}"
    fi
else
    echo -e "${RED}❌ 未运行${NC}"
fi
echo ""

# 检查Milvus连接
echo -e "${BLUE}【Milvus数据库】${NC}"
MILVUS_STATUS=$(curl -s http://localhost:8888/api/health 2>/dev/null | grep -o '"milvus":"[^"]*"' | cut -d'"' -f4)
if [ "$MILVUS_STATUS" = "connected" ]; then
    echo -e "${GREEN}✅ 已连接${NC}"
else
    echo -e "${RED}❌ 未连接${NC}"
fi
echo ""

# 端口监听状态
echo -e "${BLUE}【端口监听】${NC}"
echo "Django (8888):  $(lsof -i :8888 2>/dev/null | grep LISTEN | wc -l) 个监听"
echo "vLLM   (8001):  $(lsof -i :8001 2>/dev/null | grep LISTEN | wc -l) 个监听"
echo "前端   (5173):  $(lsof -i :5173 2>/dev/null | grep LISTEN | wc -l) 个监听"
echo ""

# 日志文件
echo -e "${BLUE}【日志文件】${NC}"
LOG_DIR="/tmp/rag_logs"
if [ -d "$LOG_DIR" ]; then
    echo "Django: $LOG_DIR/django.log ($(wc -l < $LOG_DIR/django.log 2>/dev/null || echo 0) 行)"
    echo "vLLM:   $LOG_DIR/vllm.log ($(wc -l < $LOG_DIR/vllm.log 2>/dev/null || echo 0) 行)"
    echo "前端:   $LOG_DIR/vite.log ($(wc -l < $LOG_DIR/vite.log 2>/dev/null || echo 0) 行)"
else
    echo "日志目录不存在"
fi
echo ""

echo "========================================="
echo "🎯 访问地址"
echo "========================================="
echo ""
echo "Windows浏览器: http://localhost:10001"
echo "后端API测试:   http://localhost:8888/api/health"
echo ""
echo "========================================="
echo "💡 常用命令"
echo "========================================="
echo ""
echo "启动服务: bash /root/workdir/project/start_all.sh"
echo "停止服务: bash /root/workdir/project/stop_all.sh"
echo "重启服务: bash /root/workdir/project/restart_all.sh"
echo "查看日志: tail -f /tmp/rag_logs/*.log"
echo ""


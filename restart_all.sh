#!/bin/bash

##############################################
# RAG系统一键重启脚本
##############################################

echo "========================================="
echo "🔄 重启RAG系统..."
echo "========================================="
echo ""

PROJECT_ROOT="/root/workdir/project"

# 停止所有服务
bash "$PROJECT_ROOT/stop_all.sh"

echo ""
echo "等待3秒后启动..."
sleep 3
echo ""

# 启动所有服务
bash "$PROJECT_ROOT/start_all.sh"


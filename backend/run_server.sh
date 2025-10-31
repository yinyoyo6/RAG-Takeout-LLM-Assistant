#!/bin/bash
# 启动Django后端服务

echo "=========================================="
echo "外卖RAG助手 - 后端服务"
echo "=========================================="

# 切换到backend目录
cd "$(dirname "$0")"

echo ""
echo "正在启动Django服务器..."
echo "访问地址: http://localhost:8000"
echo "API文档: http://localhost:8000/api/"
echo ""
echo "按Ctrl+C停止服务"
echo ""

# 启动Django服务器
python manage.py runserver 0.0.0.0:8000


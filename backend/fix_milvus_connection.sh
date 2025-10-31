#!/bin/bash
# Milvus连接修复脚本

echo "=========================================="
echo "🔧 Milvus连接诊断与修复"
echo "=========================================="

# 尝试的主机名列表
HOSTS=("localhost" "127.0.0.1" "host.docker.internal" "standalone")
PORT="19530"

echo ""
echo "🔍 测试Milvus连接..."
echo ""

FOUND=0
WORKING_HOST=""

for HOST in "${HOSTS[@]}"; do
    echo "测试: $HOST:$PORT"
    
    # 使用Python测试连接
    if timeout 5 python3 -c "
from pymilvus import connections
try:
    connections.connect(host='$HOST', port='$PORT', timeout=3)
    connections.disconnect('default')
    print('✅ 连接成功')
    exit(0)
except Exception as e:
    print('❌ 连接失败')
    exit(1)
" 2>/dev/null; then
        WORKING_HOST=$HOST
        FOUND=1
        echo "   👍 找到可用主机: $WORKING_HOST"
        break
    fi
    echo ""
done

echo ""
echo "=========================================="

if [ $FOUND -eq 1 ]; then
    echo "✅ Milvus连接正常"
    echo ""
    echo "可用地址: $WORKING_HOST:$PORT"
    echo ""
    
    # 更新配置
    if [ "$WORKING_HOST" != "localhost" ]; then
        echo "💡 建议设置环境变量:"
        echo "   export MILVUS_HOST=$WORKING_HOST"
        echo ""
        echo "或者修改 config.py:"
        echo "   MILVUS_HOST = \"$WORKING_HOST\""
    fi
    
    exit 0
else
    echo "❌ 所有连接都失败了"
    echo ""
    echo "可能的原因:"
    echo "1. Milvus服务没有启动"
    echo "2. 端口映射配置不正确"
    echo "3. 容器网络配置问题"
    echo ""
    echo "解决方案:"
    echo "1. 在宿主机上检查Milvus容器:"
    echo "   docker ps | grep milvus"
    echo ""
    echo "2. 启动Milvus (在宿主机):"
    echo "   docker-compose -f /path/to/milvus/docker-compose.yml up -d"
    echo ""
    echo "3. 确保端口映射 19530:19530"
    echo ""
    exit 1
fi


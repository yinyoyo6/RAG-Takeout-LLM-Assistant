#!/usr/bin/env python
"""
测试Milvus连接的脚本
用于诊断网络连接问题
"""
import socket
import sys

def test_connection(host, port):
    """测试TCP连接"""
    print(f"🔍 测试连接到 {host}:{port}...")
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(3)
        result = sock.connect_ex((host, int(port)))
        sock.close()
        
        if result == 0:
            print(f"✅ TCP连接成功！端口 {port} 可达")
            return True
        else:
            print(f"❌ TCP连接失败：端口 {port} 不可达 (错误码: {result})")
            return False
    except socket.gaierror as e:
        print(f"❌ DNS解析失败: {e}")
        print(f"   提示: 主机名 '{host}' 无法解析")
        return False
    except Exception as e:
        print(f"❌ 连接测试失败: {e}")
        return False

def test_milvus_client(host, port):
    """测试Milvus客户端连接"""
    print(f"\n🔍 测试Milvus客户端连接到 {host}:{port}...")
    try:
        from pymilvus import connections
        connections.connect(
            alias='test_connection',
            host=host,
            port=port,
            timeout=5
        )
        print("✅ Milvus客户端连接成功！")
        connections.disconnect('test_connection')
        return True
    except Exception as e:
        print(f"❌ Milvus客户端连接失败: {e}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("Milvus 连接诊断工具")
    print("=" * 60)
    
    # 读取配置
    from config import MILVUS_HOST, MILVUS_PORT
    print(f"\n📋 当前配置:")
    print(f"   MILVUS_HOST: {MILVUS_HOST}")
    print(f"   MILVUS_PORT: {MILVUS_PORT}")
    
    # 测试1: TCP端口连接
    print(f"\n{'='*60}")
    print("测试1: TCP端口连接")
    print('='*60)
    tcp_ok = test_connection(MILVUS_HOST, MILVUS_PORT)
    
    # 测试2: Milvus客户端连接
    if tcp_ok:
        print(f"\n{'='*60}")
        print("测试2: Milvus客户端连接")
        print('='*60)
        milvus_ok = test_milvus_client(MILVUS_HOST, MILVUS_PORT)
    else:
        milvus_ok = False
        print("\n⚠️  跳过Milvus客户端测试（TCP连接失败）")
    
    # 总结
    print(f"\n{'='*60}")
    print("诊断结果总结")
    print('='*60)
    
    if tcp_ok and milvus_ok:
        print("✅ 所有测试通过！Milvus连接正常")
        sys.exit(0)
    else:
        print("❌ 连接测试失败")
        print("\n💡 可能的解决方案:")
        print("   1. 确保应用容器在milvus网络中:")
        print("      docker network connect milvus <容器名>")
        print("   2. 或者使用宿主机端口映射:")
        print("      export MILVUS_HOST=host.docker.internal")
        print("   3. 或者使用IP地址（临时方案）:")
        print(f"      export MILVUS_HOST=172.18.0.4")
        print("\n   4. 检查Milvus容器是否运行:")
        print("      docker ps | grep milvus")
        sys.exit(1)


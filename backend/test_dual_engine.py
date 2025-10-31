#!/usr/bin/env python3
"""
测试双引擎RAG系统
验证Ollama和vLLM两种引擎是否正常工作
"""
import requests
import sys
import time

# 配置
BACKEND_URL = "http://localhost:8888/api/chat"
TEST_QUERY = "外卖红包怎么获得？"

def test_engine(engine_name):
    """
    测试指定引擎
    
    参数：
        engine_name: 引擎名称 ("ollama" 或 "vllm")
    """
    print(f"\n{'='*60}")
    print(f"测试引擎: {engine_name.upper()}")
    print(f"{'='*60}")
    
    # 准备请求数据
    data = {
        "message": TEST_QUERY,
        "engine": engine_name
    }
    
    print(f"问题: {TEST_QUERY}")
    print(f"引擎: {engine_name}")
    print("-" * 60)
    print("AI回复: ", end="", flush=True)
    
    start_time = time.time()
    first_token_time = None
    token_count = 0
    
    try:
        # 发送POST请求（流式）
        response = requests.post(
            BACKEND_URL,
            json=data,
            stream=True,
            timeout=60
        )
        
        # 检查响应状态
        if response.status_code != 200:
            print(f"\n❌ 错误: HTTP {response.status_code}")
            print(f"响应: {response.text}")
            return False
        
        # 流式接收回复
        for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
            if chunk:
                # 记录第一个token的时间
                if first_token_time is None:
                    first_token_time = time.time()
                
                print(chunk, end="", flush=True)
                token_count += len(chunk)
        
        end_time = time.time()
        
        # 输出统计信息
        print(f"\n{'-'*60}")
        print(f"✅ {engine_name.upper()} 引擎测试成功！")
        print(f"总时间: {end_time - start_time:.2f}秒")
        if first_token_time:
            print(f"首Token延迟: {first_token_time - start_time:.2f}秒")
        print(f"字符数: {token_count}")
        if first_token_time and token_count > 0:
            speed = token_count / (end_time - first_token_time)
            print(f"生成速度: ~{speed:.1f} 字符/秒")
        
        return True
        
    except requests.exceptions.ConnectionError:
        print(f"\n❌ 连接失败: 无法连接到后端服务 {BACKEND_URL}")
        return False
    except requests.exceptions.Timeout:
        print(f"\n❌ 超时: 请求超过60秒")
        return False
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主测试流程"""
    print("="*60)
    print("双引擎RAG系统测试")
    print("="*60)
    
    # 测试结果
    results = {}
    
    # 1. 测试vLLM引擎
    print("\n📝 测试1: vLLM引擎")
    results['vllm'] = test_engine('vllm')
    time.sleep(2)  # 等待2秒
    
    # 2. 测试Ollama引擎（如果可用）
    print("\n📝 测试2: Ollama引擎")
    results['ollama'] = test_engine('ollama')
    
    # 汇总测试结果
    print(f"\n{'='*60}")
    print("测试结果汇总")
    print(f"{'='*60}")
    
    for engine, success in results.items():
        status = "✅ 通过" if success else "❌ 失败"
        print(f"{engine.upper():10s}: {status}")
    
    # 返回码
    if all(results.values()):
        print(f"\n🎉 所有引擎测试通过！")
        return 0
    else:
        print(f"\n⚠️  部分引擎测试失败")
        return 1


if __name__ == "__main__":
    sys.exit(main())


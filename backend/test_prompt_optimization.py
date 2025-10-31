#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试优化后的Prompt模板
验证AI是否能按照专业格式引用规则条款
"""

import sys
import os

# 添加backend目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.langchain_rag import get_rag_chatbot

def test_prompt_optimization():
    """
    测试优化后的prompt格式
    """
    print("=" * 80)
    print("🔬 测试优化后的Prompt模板")
    print("=" * 80)
    
    # 初始化RAG系统
    print("\n⚙️  初始化RAG系统...")
    chatbot = get_rag_chatbot()
    print("✅ RAG系统初始化完成\n")
    
    # 测试问题列表
    test_queries = [
        "美团外卖红包如何获得？",
        "商家入驻需要什么资质？",
        "如何取消订单？"
    ]
    
    for query in test_queries:
        print("\n" + "=" * 80)
        print(f"📝 测试问题: {query}")
        print("=" * 80)
        
        # 流式输出AI回答
        print("\n🤖 AI回答:")
        print("-" * 80)
        
        response = ""
        for chunk in chatbot.chat_stream(query):
            print(chunk, end="", flush=True)
            response += chunk
        
        print("\n" + "-" * 80)
        
        # 分析回答格式
        print("\n📊 格式分析:")
        if "根据《" in response and "》" in response:
            print("  ✅ 包含规则来源引用")
        else:
            print("  ⚠️  缺少规则来源引用")
        
        if "第" in response and "条" in response:
            print("  ✅ 包含条款号引用")
        else:
            print("  ⚠️  缺少条款号引用")
        
        if "关于" in response and "问题" in response:
            print("  ✅ 包含问题重述")
        else:
            print("  ⚠️  缺少问题重述")
        
        print("\n" + "=" * 80)
        
        # 暂停一下，避免请求过快
        import time
        time.sleep(2)
    
    print("\n✅ 测试完成！")

def main():
    try:
        test_prompt_optimization()
    except Exception as e:
        print(f"\n❌ 测试过程中出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()



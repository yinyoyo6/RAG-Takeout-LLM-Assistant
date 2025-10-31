#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
简单测试优化后的Prompt
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.langchain_rag import get_rag_chatbot

def main():
    print("初始化RAG系统...")
    chatbot = get_rag_chatbot()
    
    query = "美团外卖红包如何获得？"
    print(f"\n问题: {query}")
    print("=" * 80)
    print("\nAI回答:")
    
    response = ""
    try:
        for chunk in chatbot.chat_stream(query):
            print(chunk, end="", flush=True)
            response += chunk
    except Exception as e:
        print(f"\n\n错误: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    
    # 分析回答
    if "根据《" in response:
        print("\n✅ 包含规则引用")
    else:
        print("\n⚠️  缺少规则引用")

if __name__ == "__main__":
    main()



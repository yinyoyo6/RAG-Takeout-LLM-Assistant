#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RAG系统检索流程详细测试
目的：展示BERT分类、父文档检索、子文档检索、Rerank的完整流程
"""

import sys
import os

# 添加backend目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.langchain_rag import RAGChatbot

def test_retrieval_detail(query: str):
    """
    详细测试检索流程
    """
    print("=" * 80)
    print("🔬 RAG系统检索流程详细测试")
    print("=" * 80)
    print(f"\n📝 测试问题: {query}")
    print("\n" + "=" * 80)
    
    # 初始化RAG系统
    print("\n⚙️  初始化RAG系统...")
    chatbot = RAGChatbot()
    print("✅ RAG系统初始化完成\n")
    
    # ============================================================
    # 步骤1: 规则关键词匹配
    # ============================================================
    print("=" * 80)
    print("📊 步骤1: 规则关键词匹配（针对小样本类别）")
    print("=" * 80)
    
    rule_matched = chatbot._rule_based_category_matching(query)
    if rule_matched:
        print(f"\n🎯 规则匹配结果: {rule_matched}")
    else:
        print(f"\n💡 未匹配到规则关键词")
    
    # ============================================================
    # 步骤2: BERT Top-2分类
    # ============================================================
    print("\n" + "=" * 80)
    print("📊 步骤2: BERT Top-2分类")
    print("=" * 80)
    
    bert_top_2 = chatbot.classifier.classify_top_k(query, top_k=2)
    print(f"\n🤖 BERT分类结果:")
    for i, (category, prob) in enumerate(bert_top_2, 1):
        print(f"  {i}. {category}: {prob*100:.2f}%")
    
    # ============================================================
    # 步骤3: 混合策略合并
    # ============================================================
    print("\n" + "=" * 80)
    print("📊 步骤3: 混合策略合并（规则优先）")
    print("=" * 80)
    
    # 模拟合并逻辑
    final_categories = []
    seen = set()
    for cat in rule_matched:
        if cat not in seen:
            final_categories.append((cat, 1.0))
            seen.add(cat)
    for cat, prob in bert_top_2:
        if cat not in seen and len(final_categories) < 2:
            final_categories.append((cat, prob))
            seen.add(cat)
    
    category_names = [cat for cat, prob in final_categories]
    print(f"\n✅ 最终类别列表:")
    for i, (cat, prob) in enumerate(final_categories, 1):
        source = "🎯规则" if cat in rule_matched else "🤖BERT"
        print(f"  {i}. {cat}: {prob*100:.2f}% ({source})")
    print(f"\n📋 将要检索的类别: {category_names}")
    
    # ============================================================
    # 步骤4: 向量化查询
    # ============================================================
    print("\n" + "=" * 80)
    print("📊 步骤4: 向量化查询")
    print("=" * 80)
    
    query_vector = chatbot.embedder.embed_text(query)
    print(f"\n✅ 查询向量维度: {len(query_vector)}")
    print(f"   向量前5维: {query_vector[:5]}")
    
    # ============================================================
    # 步骤5: 父文档检索（多类别）
    # ============================================================
    print("\n" + "=" * 80)
    print("📊 步骤5: 父文档检索（多类别联合检索）")
    print("=" * 80)
    
    parent_ids = chatbot.milvus_client.retrieve_parent_docs_multi_category(
        query_vector=query_vector,
        categories=category_names,
        top_k_per_category=3
    )
    
    print(f"\n✅ 检索到的父文档ID列表（去重后）:")
    for i, parent_id in enumerate(parent_ids, 1):
        print(f"  {i}. {parent_id}")
    print(f"\n📊 父文档总数: {len(parent_ids)}")
    
    # ============================================================
    # 步骤6: 子文档块检索
    # ============================================================
    print("\n" + "=" * 80)
    print("📊 步骤6: 子文档块检索")
    print("=" * 80)
    
    if not parent_ids:
        print("\n⚠️  未找到父文档，无法继续检索子文档")
        return
    
    child_chunks = chatbot.milvus_client.retrieve_child_chunks(
        parent_doc_ids=parent_ids,
        query_vector=query_vector,
        top_k=15
    )
    
    print(f"\n✅ 检索到的子文档块数量: {len(child_chunks)}")
    print(f"\n📄 子文档块详情:")
    print("-" * 80)
    
    for i, chunk_text in enumerate(child_chunks, 1):
        print(f"\n[子文档块 #{i}]")
        print(f"  📝 内容预览: {chunk_text[:100]}...")
        print(f"  💾 完整内容长度: {len(chunk_text)} 字符")
    
    # ============================================================
    # 步骤7: Rerank重排序
    # ============================================================
    print("\n" + "=" * 80)
    print("📊 步骤7: CrossEncoder Rerank重排序")
    print("=" * 80)
    
    # child_chunks 已经是字符串列表了，直接使用
    reranked_chunks = chatbot.reranker.rerank(query, child_chunks, top_k=3)
    
    print(f"\n✅ Rerank后保留的文档块数量: {len(reranked_chunks)}")
    print(f"\n📄 Rerank后的文档块详情（按相关性排序）:")
    print("-" * 80)
    
    for i, chunk_text in enumerate(reranked_chunks, 1):
        print(f"\n[最终文档块 #{i}]")
        print(f"  📝 内容预览: {chunk_text[:150]}...")
        print(f"  💾 完整内容:")
        print("  " + "-" * 76)
        # 将文档内容按段落打印，更易读
        for line in chunk_text.split('\n'):
            if line.strip():
                print(f"  {line}")
        print("  " + "-" * 76)
    
    # ============================================================
    # 总结
    # ============================================================
    print("\n" + "=" * 80)
    print("📊 检索流程总结")
    print("=" * 80)
    
    print(f"""
✅ 检索流程已完成！

📈 各阶段统计:
  1️⃣  规则匹配: {'匹配到 ' + str(rule_matched) if rule_matched else '未匹配'}
  
  2️⃣  BERT分类: Top-2类别
     • {bert_top_2[0][0]}: {bert_top_2[0][1]*100:.2f}%
     • {bert_top_2[1][0]}: {bert_top_2[1][1]*100:.2f}%
  
  3️⃣  混合策略: 最终类别
     • {final_categories[0][0]}: {final_categories[0][1]*100:.2f}% ({('🎯规则' if final_categories[0][0] in rule_matched else '🤖BERT')})
     • {final_categories[1][0]}: {final_categories[1][1]*100:.2f}% ({('🎯规则' if final_categories[1][0] in rule_matched else '🤖BERT')}) (如果有第二个类别)
  
  4️⃣  父文档检索: {len(parent_ids)} 个父文档（从{len(category_names)}个类别）
  
  5️⃣  子文档检索: {len(child_chunks)} 个子文档块
  
  6️⃣  Rerank重排: {len(reranked_chunks)} 个最终文档块

🎯 这些文档块将被送入LLM生成最终答案
""")
    
    print("=" * 80)

def main():
    # 测试问题
    test_query = "美团外卖红包如何获得？"
    
    try:
        test_retrieval_detail(test_query)
    except Exception as e:
        print(f"\n❌ 测试过程中出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()


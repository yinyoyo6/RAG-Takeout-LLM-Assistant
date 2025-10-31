"""
系统测试脚本
测试各个模块的功能是否正常
"""
import sys
import os

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_config():
    """测试配置文件"""
    print("=" * 60)
    print("测试1: 配置文件")
    print("=" * 60)
    
    try:
        from config import (
            MILVUS_HOST, MILVUS_PORT,
            OLLAMA_BASE_URL, OLLAMA_MODEL,
            CATEGORIES, MDS_DATA_PATH
        )
        
        print(f"✅ Milvus配置: {MILVUS_HOST}:{MILVUS_PORT}")
        print(f"✅ Ollama配置: {OLLAMA_BASE_URL}")
        print(f"✅ Ollama模型: {OLLAMA_MODEL}")
        print(f"✅ 数据路径: {MDS_DATA_PATH}")
        print(f"✅ 类别数量: {len(CATEGORIES)}")
        print(f"   类别: {', '.join(CATEGORIES)}")
        return True
        
    except Exception as e:
        print(f"❌ 配置文件测试失败: {e}")
        return False


def test_embedding():
    """测试Embedding工具"""
    print("\n" + "=" * 60)
    print("测试2: Embedding工具")
    print("=" * 60)
    
    try:
        from utils.embedding_util import get_embedding_util
        
        util = get_embedding_util()
        
        # 测试单条文本
        test_text = "外卖优惠券怎么使用？"
        vector = util.embed_text(test_text)
        
        print(f"✅ 文本: {test_text}")
        print(f"✅ 向量维度: {len(vector)}")
        print(f"✅ 向量前3个值: {vector[:3]}")
        
        # 检查维度是否正确
        if len(vector) == 896:
            print("✅ 向量维度正确（896维）")
            return True
        else:
            print(f"❌ 向量维度错误：期望896，实际{len(vector)}")
            return False
            
    except Exception as e:
        print(f"❌ Embedding工具测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_classifier():
    """测试BERT分类器"""
    print("\n" + "=" * 60)
    print("测试3: BERT分类器")
    print("=" * 60)
    
    try:
        from utils.bert_classifier import get_classifier
        
        classifier = get_classifier()
        
        # 测试用例
        test_cases = [
            ("外卖优惠券怎么使用？", "营销活动"),
            ("配送时间一般多久？", "交易活动"),
            ("商家入驻需要什么资质？", "招商入住"),
            ("用户隐私政策", "协议专区"),
            ("卖家违规处罚", "市场管理")
        ]
        
        success_count = 0
        for text, expected_category in test_cases:
            category, confidence = classifier.classify_with_confidence(text)
            
            is_correct = "✅" if category == expected_category else "⚠️"
            print(f"{is_correct} 文本: {text}")
            print(f"   预期: {expected_category} | 实际: {category} | 置信度: {confidence:.2%}")
            
            if category == expected_category:
                success_count += 1
        
        accuracy = success_count / len(test_cases)
        print(f"\n准确率: {accuracy:.1%} ({success_count}/{len(test_cases)})")
        
        return accuracy >= 0.6  # 60%以上通过
        
    except Exception as e:
        print(f"❌ 分类器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_milvus():
    """测试Milvus连接"""
    print("\n" + "=" * 60)
    print("测试4: Milvus连接")
    print("=" * 60)
    
    try:
        from utils.milvus_client import get_milvus_client
        from pymilvus import utility
        
        client = get_milvus_client()
        
        # 列出所有集合
        collections = utility.list_collections()
        print(f"✅ 找到 {len(collections)} 个集合")
        
        for col_name in collections:
            print(f"   - {col_name}")
        
        # 检查是否存在必要的集合
        has_parent = "parent_docs" in collections
        has_child = "child_chunks" in collections
        
        if has_parent and has_child:
            print("✅ 父子文档集合都存在")
            
            # 获取集合信息
            parent_col = client.parent_collection
            child_col = client.child_collection
            
            if parent_col and child_col:
                print(f"✅ 父文档集合已加载")
                print(f"✅ 子文档集合已加载")
                return True
            else:
                print("⚠️  集合未加载，请先运行数据导入")
                return False
        else:
            print("⚠️  集合不存在，请先运行数据导入")
            print(f"   父文档集合: {'存在' if has_parent else '不存在'}")
            print(f"   子文档集合: {'存在' if has_child else '不存在'}")
            return False
            
    except Exception as e:
        print(f"❌ Milvus连接测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_reranker():
    """测试Reranker"""
    print("\n" + "=" * 60)
    print("测试5: Reranker模块")
    print("=" * 60)
    
    try:
        from utils.reranker import get_reranker
        
        print("正在加载Reranker模型（首次可能需要下载）...")
        reranker = get_reranker()
        
        # 测试数据
        query = "外卖优惠券怎么使用？"
        docs = [
            "美团外卖红包是平台发行和认可的购物券，可由其合法持有者使用。",
            "配送费根据订单金额和配送距离计算。",
            "优惠券需在订单总价满一定金额后方可使用，且不可叠加使用。",
            "如果外卖配送异常，可联系客服。"
        ]
        
        ranked_docs = reranker.rerank(query, docs, top_k=2)
        
        print(f"✅ 查询: {query}")
        print(f"✅ 输入文档数: {len(docs)}")
        print(f"✅ 输出文档数: {len(ranked_docs)}")
        print(f"\nTop 2结果:")
        for i, doc in enumerate(ranked_docs, 1):
            print(f"  {i}. {doc[:50]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Reranker测试失败: {e}")
        print("提示: 如果是首次运行，Reranker模型可能正在下载")
        import traceback
        traceback.print_exc()
        return False


def test_ollama():
    """测试Ollama连接"""
    print("\n" + "=" * 60)
    print("测试6: Ollama连接")
    print("=" * 60)
    
    try:
        from langchain_openai import ChatOpenAI
        from config import OLLAMA_BASE_URL, OLLAMA_MODEL
        
        llm = ChatOpenAI(
            base_url=OLLAMA_BASE_URL,
            api_key="EMPTY",
            model=OLLAMA_MODEL,
            temperature=0.7
        )
        
        # 简单测试
        response = llm.invoke("你好，请简短回复")
        
        print(f"✅ Ollama地址: {OLLAMA_BASE_URL}")
        print(f"✅ 模型: {OLLAMA_MODEL}")
        print(f"✅ 测试响应: {response.content[:50]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Ollama连接测试失败: {e}")
        print("请确认Ollama服务正在运行，并已加载模型")
        return False


def main():
    """运行所有测试"""
    print("\n")
    print("=" * 60)
    print("外卖RAG助手 - 系统测试")
    print("=" * 60)
    print("\n")
    
    results = {}
    
    # 运行所有测试
    results["配置文件"] = test_config()
    results["Embedding"] = test_embedding()
    results["分类器"] = test_classifier()
    results["Milvus"] = test_milvus()
    results["Reranker"] = test_reranker()
    results["Ollama"] = test_ollama()
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("测试汇总")
    print("=" * 60)
    
    for test_name, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"{test_name:15} {status}")
    
    # 计算通过率
    passed_count = sum(1 for p in results.values() if p)
    total_count = len(results)
    pass_rate = passed_count / total_count
    
    print("\n" + "=" * 60)
    print(f"通过率: {pass_rate:.1%} ({passed_count}/{total_count})")
    print("=" * 60)
    
    if pass_rate == 1.0:
        print("\n🎉 所有测试通过！系统运行正常。")
    elif pass_rate >= 0.7:
        print("\n⚠️  部分测试失败，但主要功能正常。")
    else:
        print("\n❌ 多项测试失败，请检查配置和服务。")
    
    print("\n提示：")
    print("- 如果Milvus测试失败，请先运行数据导入: python -m data.data_processor")
    print("- 如果Ollama测试失败，请确认Ollama服务正在运行")
    print("- 如果Reranker测试失败，首次运行需要下载模型，请耐心等待")
    print("")


if __name__ == "__main__":
    main()


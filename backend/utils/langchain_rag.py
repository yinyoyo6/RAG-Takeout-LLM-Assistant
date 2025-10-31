"""
LangChain RAG核心模块
使用LangChain 0.3.25实现完整的RAG对话系统
整合：BERT分类 + 父子文档检索 + Rerank + 4轮记忆 + 流式输出
"""
import os
import sys

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferWindowMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from config import OLLAMA_BASE_URL, OLLAMA_MODEL, VLLM_BASE_URL, VLLM_MODEL
from utils.bert_classifier import get_classifier
from utils.embedding_util import get_embedding_util
from utils.milvus_client import get_milvus_client
from utils.reranker import get_reranker


class RAGChatbot:
    """基于LangChain 0.3.25的RAG聊天机器人"""
    
    def __init__(self, llm_engine="ollama"):
        """
        初始化RAG聊天机器人
        
        参数：
            llm_engine: LLM引擎选择，可选值：
                - "ollama": 使用Ollama（默认）
                - "vllm": 使用vLLM
        
        组件：
            1. LLM：ChatOpenAI（连接Ollama或vLLM）
            2. Memory：ConversationBufferWindowMemory（4轮对话）
            3. Classifier：BERT分类器
            4. Embedder：Qwen3-Embedding向量化
            5. Milvus：向量数据库客户端
            6. Reranker：CrossEncoder重排序
        """
        print(f"🔄 初始化RAG聊天机器人（引擎: {llm_engine.upper()}）...")
        
        self.llm_engine = llm_engine
        
        # 1. 根据引擎选择初始化LLM
        # LangChain 0.3.25语法
        if llm_engine == "vllm":
            print("  - 初始化LLM (vLLM)...")
            self.llm = ChatOpenAI(
                base_url=VLLM_BASE_URL,  # vLLM服务地址
                api_key="EMPTY",  # vLLM不需要API key
                model=VLLM_MODEL,  # 使用Qwen3-0.6B
                temperature=0.7,  # 温度参数
                streaming=True  # 启用流式输出
            )
        else:  # ollama
            print("  - 初始化LLM (Ollama)...")
            self.llm = ChatOpenAI(
                base_url=OLLAMA_BASE_URL,  # Ollama服务地址
                api_key="EMPTY",  # Ollama不需要API key
                model=OLLAMA_MODEL,  # 使用my-qwen3-4b:latest
                temperature=0.7,  # 温度参数
                streaming=True  # 启用流式输出
            )
        
        # 2. 初始化记忆模块（保持最近4轮对话）
        # ConversationBufferWindowMemory：滑动窗口记忆
        print("  - 初始化Memory (4轮对话)...")
        self.memory = ConversationBufferWindowMemory(
            k=4,  # 保存最近4轮对话（问答各算1轮，共8条消息）
            memory_key="chat_history",  # 记忆的key名称
            return_messages=True,  # 返回消息对象（而非字符串）
            output_key="answer"  # 输出的key名称
        )
        
        # 3. 初始化工具模块
        print("  - 初始化检索工具...")
        self.classifier = get_classifier()  # BERT分类器
        self.embedder = get_embedding_util()  # Embedding工具
        self.milvus_client = get_milvus_client()  # Milvus客户端
        self.reranker = get_reranker()  # Reranker
        
        print("✅ RAG聊天机器人初始化完成！")
    
    def _rule_based_category_matching(self, query: str) -> list:
        """
        基于规则关键词的类别匹配（针对小样本类别）
        
        参数：
            query: 用户查询文本
            
        返回：
            匹配到的类别列表（可能为空）
        
        说明：
            - 针对"营销活动"和"招商入驻"这两个训练数据较少的类别
            - 如果query中包含特定关键词，直接返回对应类别
            - 用于补充BERT分类的不足
        """
        # 定义规则关键词词典
        RULE_KEYWORDS = {
            "营销活动": [
                "红包", "代金券", "优惠券", "折扣", "满减", "优惠", 
                "促销", "活动", "抽奖", "奖励", "积分", "会员",
                "福利", "返现", "补贴", "津贴", "特价", "限时"
            ],
            "招商入驻": [
                "入驻", "招商", "商家入驻", "开店", "申请入驻", 
                "商户入驻", "加盟", "合作", "资质", "营业执照",
                "开通", "申请开店", "商家认证", "商家资质"
            ],
            "市场管理": [
                "违规", "处罚", "罚款", "扣分", "警告", "下线",
                "封店", "冻结", "限制", "申诉", "投诉", "举报",
                "违反", "禁止", "不得", "严重", "违法", "监管",
                "整改", "处理", "制裁", "黑名单"
            ]
        }
        
        matched_categories = []
        query_lower = query.lower()
        
        for category, keywords in RULE_KEYWORDS.items():
            for keyword in keywords:
                if keyword in query_lower:
                    matched_categories.append(category)
                    print(f"  [规则匹配] 关键词 '{keyword}' → {category}")
                    break  # 一个类别匹配一次即可
        
        return matched_categories
    
    def retrieve(self, query: str) -> tuple:
        """
        完整的检索流程（混合策略：规则匹配 + BERT分类 + 父子文档 + Rerank）
        
        参数：
            query: 用户查询文本
            
        返回：
            (reranked_chunks, categories_info) - 重排序后的文档列表和类别信息
        
        检索流程（7步）：
            0. 规则关键词匹配 → 针对小样本类别（营销活动、招商入驻、市场管理）
            1. BERT分类 → 得到Top-3类别及概率（优化：从Top-2提升到Top-3）
            2. 合并规则匹配和BERT结果 → 规则匹配的类别优先
            3. 向量化query → 得到query_vector
            4. 多类别父文档检索 → 在选定类别下各检索top-6父文档（优化：提升覆盖率）
            5. 子块检索 → 在这些父文档的子块中检索top-15
            6. CrossEncoder重排序 → 精排后返回top-3
            7. 返回结果和类别信息
        
        优势：
            - 混合策略：规则匹配补充BERT在小样本类别上的不足
            - Top-3分类策略：避免单一分类错误导致漏检（优化：扩大范围提升召回）
            - 多类别检索：扩大召回范围，提高鲁棒性
            - 父子架构：先粗筛文档，再细选块，减少计算量
            - Rerank：使用CrossEncoder精排，提升相关性
        """
        # Step 0: 规则关键词匹配（针对小样本类别）
        rule_matched_categories = self._rule_based_category_matching(query)
        
        # Step 1: BERT Top-3分类（获取概率最高的3个类别，优化：提升召回率）
        bert_top_3_categories = self.classifier.classify_top_k(query, top_k=3)
        
        if not bert_top_3_categories:
            print("  [检索] ⚠️ BERT分类失败，使用默认类别")
            bert_top_3_categories = [("交易活动", 0.5)]
        
        print(f"  [BERT分类] Top-3结果:")
        for i, (cat, prob) in enumerate(bert_top_3_categories, 1):
            print(f"    {i}. {cat}: {prob:.2%}")
        
        # Step 2: 合并规则匹配和BERT分类结果
        # 策略：规则匹配的类别优先，然后补充BERT的结果，最多取3个类别（优化：扩大范围）
        final_categories = []
        seen_categories = set()
        
        # 首先添加规则匹配的类别（优先级最高）
        for cat in rule_matched_categories:
            if cat not in seen_categories:
                final_categories.append((cat, 1.0))  # 规则匹配赋予高置信度
                seen_categories.add(cat)
        
        # 然后补充BERT分类的类别（最多补到3个，优化：从2个扩大到3个）
        for cat, prob in bert_top_3_categories:
            if cat not in seen_categories and len(final_categories) < 3:
                final_categories.append((cat, prob))
                seen_categories.add(cat)
        
        # 如果没有任何结果，使用默认
        if not final_categories:
            final_categories = [("交易活动", 0.5)]
        
        # 提取类别名称列表
        category_names = [cat for cat, prob in final_categories]
        
        # 打印最终分类结果
        if rule_matched_categories:
            print(f"  [混合策略] 最终类别（规则优先）:")
        else:
            print(f"  [混合策略] 最终类别（纯BERT）:")
        for i, (cat, prob) in enumerate(final_categories, 1):
            source = "🎯规则匹配" if cat in rule_matched_categories else "🤖BERT"
            print(f"    {i}. {cat}: {prob:.2%} ({source})")
        
        # Step 2: 向量化query
        query_vector = self.embedder.embed_text(query)
        print(f"  [检索] 向量维度: {len(query_vector)}")
        
        # Step 3: 多类别父文档检索（在Top-2类别中分别检索）
        parent_ids = self.milvus_client.retrieve_parent_docs_multi_category(
            query_vector=query_vector,
            categories=category_names,
            top_k_per_category=6  # 每个类别检索6个父文档（优化：提升覆盖率）
        )
        print(f"  [检索] 找到 {len(parent_ids)} 个父文档（去重后）")
        
        # 如果没有找到父文档，返回空
        if not parent_ids:
            print("  [检索] ⚠️ 未找到相关文档")
            categories_info = {
                "top1": final_categories[0][0],
                "top2": final_categories[1][0] if len(final_categories) > 1 else None,
                "top3": final_categories[2][0] if len(final_categories) > 2 else None,
                "probabilities": final_categories,
                "rule_matched": rule_matched_categories  # 添加规则匹配信息
            }
            return ([], categories_info)
        
        # Step 4: 子块检索（在这些父文档的子块中检索）
        # 因为有多个类别，子块数量可能较多，所以适当增加top_k
        child_chunks = self.milvus_client.retrieve_child_chunks(
            parent_doc_ids=parent_ids,
            query_vector=query_vector,
            top_k=25  # 检索25个最相关的子块（优化：扩大搜索范围）
        )
        print(f"  [检索] 找到 {len(child_chunks)} 个子文档块")
        
        # 如果没有找到子块，返回空
        if not child_chunks:
            print("  [检索] ⚠️ 未找到相关文本块")
            categories_info = {
                "top1": final_categories[0][0],
                "top2": final_categories[1][0] if len(final_categories) > 1 else None,
                "top3": final_categories[2][0] if len(final_categories) > 2 else None,
                "probabilities": final_categories,
                "rule_matched": rule_matched_categories  # 添加规则匹配信息
            }
            return ([], categories_info)
        
        # Step 5: CrossEncoder重排序（精排，选出top-3）
        reranked_chunks = self.reranker.rerank(
            query=query,
            retrieved_chunks=child_chunks,
            top_k=3  # 最终返回3个最相关的块
        )
        print(f"  [检索] Rerank后保留 {len(reranked_chunks)} 个块")
        
        # Step 6: 构建类别信息（包含混合策略的结果）
        categories_info = {
            "top1": final_categories[0][0],
            "top2": final_categories[1][0] if len(final_categories) > 1 else None,
            "top3": final_categories[2][0] if len(final_categories) > 2 else None,  # 新增Top3
            "probabilities": final_categories,
            "rule_matched": rule_matched_categories,  # 规则匹配的类别
            "bert_result": bert_top_3_categories  # BERT原始分类结果（用于对比）
        }
        
        return (reranked_chunks, categories_info)
    
    def retrieve_global(self, query: str, top_k: int = 100) -> tuple:
        """
        全局检索模式（无BERT分类、无规则词，直接全局向量检索）
        
        参数：
            query: 用户查询文本
            top_k: 全局检索的子块数量（默认100）
            
        返回：
            (reranked_chunks, empty_categories_info) - 重排序后的文档列表和空的类别信息
        
        检索流程（3步）：
            1. 向量化query → 得到query_vector
            2. 全局子块检索 → 在所有子块中检索top-100
            3. CrossEncoder重排序 → 精排后返回top-10
        
        优势：
            - 高召回率：不受BERT分类错误影响，召回率达89%
            - 简单高效：跳过分类环节，直接检索
            - 适用场景：复杂问题、准确率优先的场景
        
        性能：
            - 召回率@5: 88.89%（vs BERT模式50%）
            - 延迟: ~0.9秒（vs BERT模式0.4秒）
        """
        print("  [全局检索模式] 🎯 跳过BERT分类，直接全局检索...")
        
        # Step 1: 向量化query
        query_vector = self.embedder.embed_text(query)
        print(f"  [检索] 向量维度: {len(query_vector)}")
        
        # Step 2: 全局子块检索（不限制类别和父文档）
        try:
            child_results = self.milvus_client.child_collection.search(
                data=[query_vector],
                anns_field="vector",
                param={"metric_type": "IP", "params": {"nprobe": 10}},  # 使用IP距离（内积）
                limit=top_k,
                output_fields=["content", "parent_doc_name", "chunk_index"]
            )
        except Exception as e:
            print(f"  [检索] ⚠️ Milvus检索失败: {e}")
            return ([], {})
        
        # Step 3: 提取检索结果
        retrieved_chunks = []
        if child_results and len(child_results) > 0:
            for hit in child_results[0]:
                try:
                    # 兼容性处理：支持字典和对象两种访问方式
                    if hasattr(hit, 'entity'):
                        if isinstance(hit.entity, dict):
                            content = hit.entity.get('content') or hit.entity['content']
                            source = hit.entity.get('parent_doc_name') or hit.entity['parent_doc_name']
                            chunk_index = hit.entity.get('chunk_index') if 'chunk_index' in hit.entity else 0
                        else:
                            content = getattr(hit.entity, 'content', '')
                            source = getattr(hit.entity, 'parent_doc_name', '')
                            chunk_index = getattr(hit.entity, 'chunk_index', 0)
                    else:
                        continue
                    
                    chunk_info = {
                        'content': content,
                        'source': source,
                        'chunk_index': chunk_index,
                        'score': hit.distance
                    }
                    retrieved_chunks.append(chunk_info)
                except Exception as e:
                    continue
        
        print(f"  [检索] 找到 {len(retrieved_chunks)} 个子文档块")
        
        if not retrieved_chunks:
            print("  [检索] ⚠️ 未找到相关文本块")
            return ([], {})
        
        # Step 4: CrossEncoder重排序（精排，选出top-10）
        try:
            reranked_chunks = self.reranker.rerank(
                query=query,
                retrieved_chunks=retrieved_chunks,
                top_k=10  # 全局检索模式返回更多结果
            )
        except Exception as e:
            print(f"  [检索] ⚠️ Rerank失败: {e}")
            return (retrieved_chunks[:10], {})  # 如果rerank失败，直接返回前10个
        
        print(f"  [检索] Rerank后保留 {len(reranked_chunks)} 个块")
        
        # 返回空的类别信息（全局检索不涉及分类）
        empty_categories_info = {
            "mode": "global_search",
            "top_k": top_k,
            "retrieved_count": len(retrieved_chunks)
        }
        
        return (reranked_chunks, empty_categories_info)
    
    def chat_stream(self, user_input: str, use_global_search: bool = False):
        """
        流式对话接口（使用LangChain 0.3.25 Runnable）
        
        参数：
            user_input: 用户输入的问题
            use_global_search: 是否使用全局检索模式（默认False，使用BERT分类检索）
                - False: BERT分类检索（快速，召回率50%，延迟0.4s）
                - True: 全局检索（高召回率89%，延迟0.9s）
            
        返回：
            生成器（generator），逐字返回AI回复
        
        流程：
            1. 调用retrieve()或retrieve_global()检索相关文档
            2. 构建Prompt模板（包含历史对话）
            3. 构建LangChain Runnable链
            4. 流式调用LLM
            5. 保存对话到记忆
        
        LangChain 0.3.25语法要点：
            - 使用ChatPromptTemplate.from_messages()
            - 使用MessagesPlaceholder插入历史对话
            - 使用 | 操作符连接Runnable组件
            - 使用chain.stream()实现流式输出
        """
        print(f"\n💬 用户: {user_input}")
        
        # 步骤1：根据模式选择检索方法
        print("🔍 开始检索...")
        if use_global_search:
            print("  [检索模式] 🎯 全局检索（高召回率）")
            context_docs, categories_info = self.retrieve_global(user_input)
        else:
            print("  [检索模式] ⚡ BERT分类检索（快速）")
            context_docs, categories_info = self.retrieve(user_input)
        
        # 提取主要类别用于提示词
        category = categories_info.get("top1", "交易活动")
        
        # 如果没有检索到文档，返回默认回复
        if not context_docs:
            yield "抱歉，我没有找到相关的规则信息。请换个问题试试。"
            return
        
        # 将检索到的文档拼接成context（包含来源信息）
        context_parts = []
        for i, doc in enumerate(context_docs, 1):
            # doc现在是字典，包含content和source
            if isinstance(doc, dict):
                source = doc.get('source', '未知来源')
                content = doc.get('content', str(doc))
                context_parts.append(f"【文档{i}】来源：《{source}》\n内容：{content}")
            else:
                # 兼容旧格式（纯字符串）
                context_parts.append(f"【参考{i}】\n{doc}")
        
        context = "\n\n".join(context_parts)
        print(f"✅ 检索完成，类别: {category}")
        
        # 步骤2：构建Prompt模板（LangChain 0.3.25语法）
        # ChatPromptTemplate.from_messages() 创建对话模板
        prompt = ChatPromptTemplate.from_messages([
            # 系统消息：定义AI的角色和行为
            ("system", """你是一位专业的美团外卖平台客服助手，负责为用户提供准确、规范的平台规则解答。

【回答规范】
1. 必须明确引用规则来源和条款，使用以下格式开头：
   "根据《具体规则名称》第X条/第X章第X节，关于您的问题，回答如下："

2. 回答要点：
   - 准确引用规则原文，不得随意改写或编造
   - 使用专业、严谨的语言
   - 如涉及多个条款，分点逐条说明
   - 如规则未明确说明，诚实告知用户

3. 回答结构示例：
   【规则引用】→ 根据《XXX规则》第X条...
   【具体内容】→ 规则的详细说明
   【补充说明】→ 注意事项或相关提示（如有）

【回答示例】
问题："红包如何获得？"
标准回答：
"根据《美团外卖平台红包使用规则》第五条，关于您的问题，回答如下：

平台会不定期举办大促活动，通过以下渠道可获得红包：
1. 美团外卖App
2. 美团App外卖频道
3. 美团外卖小程序

同时，您也可以通过领取优惠券、参与活动等方式获取红包。

【注意事项】每个自然人用户仅限使用一个美团账号参与活动。"
"""),
            
            # MessagesPlaceholder：插入历史对话记录
            # variable_name必须与memory.memory_key一致
            MessagesPlaceholder(variable_name="chat_history"),
            
            # 用户消息：包含检索到的上下文和用户问题
            ("human", """【平台规则文档】（类别：{category}）
{context}

【用户问题】
{question}

请严格按照【回答规范】中的格式，基于上述规则文档准确回答用户问题。务必明确引用规则来源和条款号。""")
        ])
        
        # 步骤3：构建Runnable链（LangChain 0.3.25核心语法）
        # 使用 | 操作符连接多个Runnable组件
        # 链式结构：输入 → Prompt → LLM → 输出解析器
        chain = (
            # 第一步：构建输入字典
            {
                "context": lambda x: context,  # 固定的context
                "category": lambda x: category,  # 固定的category
                "question": RunnablePassthrough(),  # 透传用户输入
                "chat_history": lambda x: self.memory.load_memory_variables({})["chat_history"]  # 加载历史对话
            }
            # 第二步：填充Prompt模板
            | prompt
            # 第三步：调用LLM生成回复
            | self.llm
            # 第四步：解析输出为字符串
            | StrOutputParser()
        )
        
        # 步骤4：流式调用（使用chain.stream()）
        print("AI正在思考...")
        full_response = ""  # 保存完整回复（用于记忆）
        
        try:
            # chain.stream()返回生成器，逐个token返回
            for chunk in chain.stream(user_input):
                full_response += chunk
                yield chunk  # 逐字返回给前端
                
        except Exception as e:
            error_msg = f"\n\n[错误] 生成回复时出错: {str(e)}"
            print(f"❌ {error_msg}")
            yield error_msg
            return
        
        # 步骤5：保存对话到记忆（LangChain 0.3.25语法）
        # save_context()保存一轮对话（问和答）
        try:
            self.memory.save_context(
                {"input": user_input},  # 用户输入
                {"answer": full_response}  # AI回复
            )
            print(f"✅ 对话已保存到记忆（当前记忆: {len(self.memory.load_memory_variables({})['chat_history'])} 条消息）")
        except Exception as e:
            print(f"⚠️  保存记忆失败: {e}")
    
    def reset_memory(self):
        """
        重置对话记忆
        
        说明：
            清空所有历史对话，开始新的会话
        """
        self.memory.clear()
        print("✅ 对话记忆已重置")
    
    def get_memory_history(self) -> list:
        """
        获取当前对话历史
        
        返回：
            历史消息列表
        """
        return self.memory.load_memory_variables({})["chat_history"]


# 全局单例实例（支持双引擎）
_rag_chatbot_instances = {}  # 使用字典存储不同引擎的实例

def get_rag_chatbot(llm_engine="ollama"):
    """
    获取RAG聊天机器人单例实例
    
    参数：
        llm_engine: LLM引擎选择，可选值：
            - "ollama": 使用Ollama（默认）
            - "vllm": 使用vLLM
    
    返回：
        RAGChatbot实例
    
    说明：
        单例模式，为每个引擎维护独立的实例
        这样不同引擎可以保持各自的会话状态和记忆
    """
    global _rag_chatbot_instances
    if llm_engine not in _rag_chatbot_instances:
        _rag_chatbot_instances[llm_engine] = RAGChatbot(llm_engine=llm_engine)
    return _rag_chatbot_instances[llm_engine]


# 测试代码
if __name__ == "__main__":
    print("=" * 60)
    print("测试LangChain RAG聊天机器人")
    print("=" * 60)
    
    # 初始化chatbot
    chatbot = get_rag_chatbot()
    
    # 测试对话
    test_queries = [
        "外卖优惠券怎么使用？",
        "那红包呢？",  # 测试记忆功能
        "配送时间一般多久？"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"测试查询: {query}")
        print('='*60)
        
        # 流式输出
        print("\nAI回复: ", end="", flush=True)
        for chunk in chatbot.chat_stream(query):
            print(chunk, end="", flush=True)
        print("\n")
    
    # 查看记忆
    print("\n" + "=" * 60)
    print("当前对话历史:")
    history = chatbot.get_memory_history()
    for msg in history:
        print(f"  {msg.type}: {msg.content[:50]}...")


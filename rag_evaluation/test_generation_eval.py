#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
生成阶段评估 - 完整评估脚本
直接使用vLLM的OpenAI兼容API + RAG知识检索生成答案
评估指标：BLEU-1/2/3/4, ROUGE-1/2/L
结果保存在 results/ 目录
"""

import os
import sys
import json
import time
import re
from pathlib import Path
from typing import Dict, List, Tuple
from openai import OpenAI

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

# 导入RAG检索组件
from utils.bert_classifier import get_classifier
from utils.embedding_util import get_embedding_util
from utils.milvus_client import get_milvus_client
from utils.reranker import get_reranker

# 导入评估指标
try:
    from rouge_score import rouge_scorer
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    import nltk
    # 确保NLTK数据存在
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        import ssl
        try:
            _create_unverified_https_context = ssl._create_unverified_context
        except AttributeError:
            pass
        else:
            ssl._create_default_https_context = _create_unverified_https_context
        nltk.download('punkt', quiet=True)
except ImportError as e:
    print(f"❌ 缺少必要的库: {e}")
    print("请安装: pip install rouge-score nltk openai")
    sys.exit(1)


class RAGEvaluator:
    """直接使用vLLM API的RAG评估器"""
    
    def __init__(self, vllm_base_url: str = "http://localhost:8001/v1", 
                 vllm_model: str = "Qwen3-0.6B"):
        """初始化评估器"""
        self.vllm_base_url = vllm_base_url
        self.vllm_model = vllm_model
        
        # 初始化OpenAI客户端（连接vLLM）
        print(f"🔗 连接vLLM服务: {vllm_base_url}")
        self.client = OpenAI(
            base_url=vllm_base_url,
            api_key="EMPTY"  # vLLM不需要API key
        )
        
        # 初始化RAG组件
        print("📚 初始化RAG检索组件...")
        self.classifier = get_classifier()
        self.embedder = get_embedding_util()
        self.milvus_client = get_milvus_client()
        self.reranker = get_reranker()
        
        # 初始化评估指标
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=False
        )
        self.smooth_fn = SmoothingFunction().method1
        
        print("✅ 初始化完成")
    
    def _retrieve_context(self, query: str) -> str:
        """RAG检索上下文（父子文档两阶段检索）"""
        # 1. BERT分类
        predicted_category, confidence = self.classifier.classify_with_confidence(query)
        
        # 2. 向量化查询
        query_embedding = self.embedder.embed_text(query)
        
        # 3. 第一阶段：检索父文档
        parent_doc_ids = self.milvus_client.retrieve_parent_docs(
            query_vector=query_embedding,
            category=predicted_category,
            top_k=3  # 检索Top 3相关父文档
        )
        
        if not parent_doc_ids:
            return ""
        
        # 4. 第二阶段：检索子块
        child_chunks = self.milvus_client.retrieve_child_chunks(
            parent_doc_ids=parent_doc_ids,
            query_vector=query_embedding,
            top_k=15  # 从这些父文档中检索Top 15子块
        )
        
        if not child_chunks:
            return ""
        
        # 5. 提取文档内容
        doc_texts = [chunk['content'] for chunk in child_chunks if chunk.get('content')]
        
        # 6. Rerank（返回重排序后的文档列表）
        if doc_texts:
            reranked_docs = self.reranker.rerank(query, doc_texts, top_k=3)
            context = "\n\n".join(reranked_docs)
        else:
            context = ""
        
        return context
    
    def _generate_answer(self, question: str, context: str) -> Tuple[str, float]:
        """使用vLLM生成答案"""
        start_time = time.time()
        
        # 构建prompt
        prompt = f"""你是美团外卖平台的智能客服助手。请根据以下知识库内容回答用户问题。

【知识库内容】
{context}

【用户问题】
{question}

【回答要求】
1. 仅根据知识库内容回答
2. 引用具体条款和文档
3. 回答简洁准确
4. 如果知识库中没有相关信息，请说明

请回答："""
        
        try:
            # 调用vLLM API
            response = self.client.chat.completions.create(
                model=self.vllm_model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=512
            )
            
            answer = response.choices[0].message.content.strip()
            latency = time.time() - start_time
            
            return answer, latency
            
        except Exception as e:
            print(f"  ❌ vLLM调用失败: {e}")
            return "", 0.0
    
    def _remove_think_tags(self, text: str) -> str:
        """
        移除<think></think>标签及其内容
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本（不包含think标签和内容）
        """
        # 使用正则表达式移除<think>...</think>标签及其内容
        # re.DOTALL 使 . 匹配包括换行符在内的所有字符
        cleaned_text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        
        # 移除多余的空白字符
        cleaned_text = cleaned_text.strip()
        
        return cleaned_text
    
    def _tokenize_chinese(self, text: str) -> List[str]:
        """中文分词（字符级）"""
        text = re.sub(r'\s+', '', text)
        return list(text)
    
    def _calculate_bleu(self, reference: str, hypothesis: str) -> Dict[str, float]:
        """计算BLEU分数"""
        ref_tokens = self._tokenize_chinese(reference)
        hyp_tokens = self._tokenize_chinese(hypothesis)
        
        return {
            'bleu-1': sentence_bleu([ref_tokens], hyp_tokens, weights=(1, 0, 0, 0), 
                                   smoothing_function=self.smooth_fn),
            'bleu-2': sentence_bleu([ref_tokens], hyp_tokens, weights=(0.5, 0.5, 0, 0), 
                                   smoothing_function=self.smooth_fn),
            'bleu-3': sentence_bleu([ref_tokens], hyp_tokens, weights=(0.33, 0.33, 0.34, 0), 
                                   smoothing_function=self.smooth_fn),
            'bleu-4': sentence_bleu([ref_tokens], hyp_tokens, weights=(0.25, 0.25, 0.25, 0.25), 
                                   smoothing_function=self.smooth_fn),
        }
    
    def _calculate_rouge(self, reference: str, hypothesis: str) -> Dict[str, float]:
        """计算ROUGE分数"""
        ref_text = ' '.join(self._tokenize_chinese(reference))
        hyp_text = ' '.join(self._tokenize_chinese(hypothesis))
        
        scores = self.rouge_scorer.score(ref_text, hyp_text)
        
        return {
            'rouge-1': scores['rouge1'].fmeasure,
            'rouge-2': scores['rouge2'].fmeasure,
            'rouge-L': scores['rougeL'].fmeasure
        }
    
    def evaluate_question(self, qa_item: Dict) -> Dict:
        """评估单个问题"""
        question = qa_item['question']
        reference_answer = qa_item['answer']
        qa_id = qa_item['id']
        
        print(f"\n📝 [{qa_id}] {question[:60]}...")
        
        # 1. RAG检索上下文
        context = self._retrieve_context(question)
        print(f"  📚 检索上下文长度: {len(context)} 字符")
        
        # 2. 生成答案
        generated_answer_raw, latency = self._generate_answer(question, context)
        
        if not generated_answer_raw:
            print(f"  ⚠️  生成答案为空")
            return None
        
        # 3. 清理生成答案（移除<think>标签内容）
        generated_answer_clean = self._remove_think_tags(generated_answer_raw)
        
        print(f"  ⏱️  生成耗时: {latency:.2f}s")
        print(f"  📊 原始答案长度: {len(generated_answer_raw)} 字符")
        print(f"  📊 清理后答案长度: {len(generated_answer_clean)} 字符")
        
        # 4. 计算评估指标（使用清理后的答案）
        bleu_scores = self._calculate_bleu(reference_answer, generated_answer_clean)
        rouge_scores = self._calculate_rouge(reference_answer, generated_answer_clean)
        
        print(f"  📈 BLEU-1: {bleu_scores['bleu-1']:.4f}, BLEU-4: {bleu_scores['bleu-4']:.4f}")
        print(f"  📈 ROUGE-1: {rouge_scores['rouge-1']:.4f}, ROUGE-L: {rouge_scores['rouge-L']:.4f}")
        
        return {
            'id': qa_id,
            'question': question,
            'reference_answer': reference_answer,
            'generated_answer_raw': generated_answer_raw,  # 保存原始答案（含think标签）
            'generated_answer': generated_answer_clean,    # 保存清理后的答案（用于评估）
            'context': context,
            'difficulty': qa_item.get('difficulty', '未知'),
            'category': qa_item.get('category', '未知'),
            'latency': latency,
            'bleu': bleu_scores,
            'rouge': rouge_scores
        }


def main():
    """完整评估"""
    print("="*80)
    print("🎯 RAG生成阶段评估 - 直接使用vLLM API")
    print("="*80)
    print("评估所有问题，使用BLEU和ROUGE-N指标")
    print("="*80)
    
    # 配置
    vllm_base_url = "http://localhost:8001/v1"
    vllm_model = "Qwen3-0.6B"
    
    # 路径
    project_root = Path(__file__).resolve().parents[1]
    qa_dataset_path = project_root / "rag_evaluation" / "data" / "qa_dataset.json"
    results_dir = project_root / "rag_evaluation" / "results"
    
    # 加载数据集
    print(f"\n📂 加载数据集: {qa_dataset_path}")
    with open(qa_dataset_path, 'r', encoding='utf-8') as f:
        qa_dataset = json.load(f)
    
    # 评估所有问题
    test_dataset = qa_dataset
    print(f"📊 评估问题数: {len(test_dataset)}")
    
    # 创建评估器
    print(f"\n🚀 初始化RAG评估器...")
    evaluator = RAGEvaluator(
        vllm_base_url=vllm_base_url,
        vllm_model=vllm_model
    )
    
    # 开始评估
    print("\n" + "="*80)
    print("开始评估所有问题...")
    print("="*80)
    
    start_time = time.time()
    results = []
    
    for i, qa_item in enumerate(test_dataset, 1):
        print(f"\n{'='*80}")
        print(f"进度: {i}/{len(test_dataset)}")
        
        try:
            result = evaluator.evaluate_question(qa_item)
            if result:
                results.append(result)
        except Exception as e:
            print(f"  ❌ 评估失败: {e}")
            continue
    
    total_time = time.time() - start_time
    
    # 显示总结
    print("\n" + "="*80)
    print("📊 评估结果总结")
    print("="*80)
    
    if results:
        avg_bleu1 = sum(r['bleu']['bleu-1'] for r in results) / len(results)
        avg_bleu2 = sum(r['bleu']['bleu-2'] for r in results) / len(results)
        avg_bleu3 = sum(r['bleu']['bleu-3'] for r in results) / len(results)
        avg_bleu4 = sum(r['bleu']['bleu-4'] for r in results) / len(results)
        avg_rouge1 = sum(r['rouge']['rouge-1'] for r in results) / len(results)
        avg_rouge2 = sum(r['rouge']['rouge-2'] for r in results) / len(results)
        avg_rougeL = sum(r['rouge']['rouge-L'] for r in results) / len(results)
        avg_latency = sum(r['latency'] for r in results) / len(results)
        
        # 计算整体BLEU和ROUGE分数
        overall_bleu = (avg_bleu1 + avg_bleu2 + avg_bleu3 + avg_bleu4) / 4
        overall_rouge = (avg_rouge1 + avg_rouge2 + avg_rougeL) / 3
        
        print(f"成功评估: {len(results)}/{len(test_dataset)}")
        print(f"总耗时: {total_time/60:.2f} 分钟")
        print(f"平均延迟: {avg_latency:.2f}s")
        print()
        print(f"╔════════════════════════════════════════╗")
        print(f"║          🎯 整体评估分数              ║")
        print(f"╠════════════════════════════════════════╣")
        print(f"║  整体BLEU:    {overall_bleu:.4f}                ║")
        print(f"║  整体ROUGE:   {overall_rouge:.4f}                ║")
        print(f"╚════════════════════════════════════════╝")
        print()
        print(f"【详细BLEU分数】")
        print(f"  BLEU-1: {avg_bleu1:.4f}")
        print(f"  BLEU-2: {avg_bleu2:.4f}")
        print(f"  BLEU-3: {avg_bleu3:.4f}")
        print(f"  BLEU-4: {avg_bleu4:.4f}")
        print()
        print(f"【详细ROUGE分数】")
        print(f"  ROUGE-1: {avg_rouge1:.4f}")
        print(f"  ROUGE-2: {avg_rouge2:.4f}")
        print(f"  ROUGE-L: {avg_rougeL:.4f}")
        
        # 保存结果到文件
        print("\n" + "="*80)
        print("💾 保存评估结果...")
        print("="*80)
        
        # 创建results目录
        os.makedirs(results_dir, exist_ok=True)
        
        # 保存详细结果
        results_file = results_dir / "generation_vllm_direct_results.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"✅ 详细结果已保存: {results_file}")
        
        # 准备统计数据
        stats = {
            'engine': 'vllm',
            'api_mode': 'direct',  # 直接调用vLLM API
            'vllm_base_url': vllm_base_url,
            'vllm_model': vllm_model,
            'total_questions': len(results),
            'total_time_minutes': total_time / 60,
            'avg_latency': avg_latency,
            # 整体分数
            'overall_bleu': overall_bleu,
            'overall_rouge': overall_rouge,
            # 详细BLEU分数
            'avg_bleu-1': avg_bleu1,
            'avg_bleu-2': avg_bleu2,
            'avg_bleu-3': avg_bleu3,
            'avg_bleu-4': avg_bleu4,
            # 详细ROUGE分数
            'avg_rouge-1': avg_rouge1,
            'avg_rouge-2': avg_rouge2,
            'avg_rouge-L': avg_rougeL,
        }
        
        # 按难度统计
        by_difficulty = {}
        for r in results:
            difficulty = r['difficulty']
            if difficulty not in by_difficulty:
                by_difficulty[difficulty] = {
                    'count': 0, 'bleu-1': 0, 'bleu-4': 0, 'rouge-1': 0, 'rouge-L': 0
                }
            by_difficulty[difficulty]['count'] += 1
            by_difficulty[difficulty]['bleu-1'] += r['bleu']['bleu-1']
            by_difficulty[difficulty]['bleu-4'] += r['bleu']['bleu-4']
            by_difficulty[difficulty]['rouge-1'] += r['rouge']['rouge-1']
            by_difficulty[difficulty]['rouge-L'] += r['rouge']['rouge-L']
        
        # 计算平均值
        for difficulty in by_difficulty:
            count = by_difficulty[difficulty]['count']
            by_difficulty[difficulty]['avg_bleu-1'] = by_difficulty[difficulty]['bleu-1'] / count
            by_difficulty[difficulty]['avg_bleu-4'] = by_difficulty[difficulty]['bleu-4'] / count
            by_difficulty[difficulty]['avg_rouge-1'] = by_difficulty[difficulty]['rouge-1'] / count
            by_difficulty[difficulty]['avg_rouge-L'] = by_difficulty[difficulty]['rouge-L'] / count
        
        stats['by_difficulty'] = by_difficulty
        
        # 按类别统计
        by_category = {}
        for r in results:
            category = r['category']
            if category not in by_category:
                by_category[category] = {
                    'count': 0, 'bleu-1': 0, 'bleu-4': 0, 'rouge-1': 0, 'rouge-L': 0
                }
            by_category[category]['count'] += 1
            by_category[category]['bleu-1'] += r['bleu']['bleu-1']
            by_category[category]['bleu-4'] += r['bleu']['bleu-4']
            by_category[category]['rouge-1'] += r['rouge']['rouge-1']
            by_category[category]['rouge-L'] += r['rouge']['rouge-L']
        
        # 计算平均值
        for category in by_category:
            count = by_category[category]['count']
            by_category[category]['avg_bleu-1'] = by_category[category]['bleu-1'] / count
            by_category[category]['avg_bleu-4'] = by_category[category]['bleu-4'] / count
            by_category[category]['avg_rouge-1'] = by_category[category]['rouge-1'] / count
            by_category[category]['avg_rouge-L'] = by_category[category]['rouge-L'] / count
        
        stats['by_category'] = by_category
        
        # 保存统计数据
        stats_file = results_dir / "generation_vllm_direct_stats.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"✅ 统计数据已保存: {stats_file}")
        
        print("\n" + "="*80)
        print("✅ 评估完成！")
        print("="*80)
        print(f"\n📁 结果文件:")
        print(f"  详细结果: {results_file}")
        print(f"  统计数据: {stats_file}")
        
    else:
        print("❌ 评估失败！未能成功评估任何问题")
        print("请检查:")
        print("  1. vLLM服务是否运行（端口8001）")
        print("  2. Milvus数据库是否连接正常")
        print("  3. RAG组件（BERT分类器、Embedder、Reranker）是否初始化成功")
    
    print("="*80)


if __name__ == "__main__":
    main()


"""
RAG系统评估器 v2.0 - 基于标准IR评估指标

实现以下指标（参考图片1.1和1.2）：
1. Precision@K 和 Recall@K (精确率和召回率)
2. MRR (Mean Reciprocal Rank) 
3. MAP (Mean Average Precision)
4. NDCG@K (Normalized Discounted Cumulative Gain)
"""

import json
import time
import sys
import os
import numpy as np
from pathlib import Path
from tqdm import tqdm

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.utils.langchain_rag import get_rag_chatbot

# 配置
DATA_FILE = Path(__file__).parent.parent / 'data' / 'qa_dataset.json'
RESULTS_DIR = Path(__file__).parent.parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


class StandardIREvaluator:
    """
    标准信息检索评估器
    
    基于ground truth文档进行相关性判断，计算标准IR指标
    """
    
    def __init__(self, dataset, llm_engine='vllm'):
        """
        初始化评估器
        
        Args:
            dataset: QA数据集，每条数据包含source_doc作为ground truth
            llm_engine: 'vllm' 或 'ollama'
        """
        self.dataset = dataset
        self.llm_engine = llm_engine
        
        print(f"🔄 初始化 {llm_engine.upper()} 引擎...")
        self.rag_bot = get_rag_chatbot(llm_engine=llm_engine)
        print(f"✅ {llm_engine.upper()} 引擎初始化完成\n")
    
    def _is_relevant(self, retrieved_doc_name, ground_truth_doc):
        """
        判断检索到的文档是否相关
        
        Args:
            retrieved_doc_name: 检索到的文档名（如 "美团外卖平台红包使用规则20251004.md"）
            ground_truth_doc: ground truth文档名
            
        Returns:
            bool: 是否相关
        """
        # 精确匹配
        if retrieved_doc_name == ground_truth_doc:
            return True
        
        # 模糊匹配（去除日期后缀）
        # 例如："美团外卖平台红包使用规则20251004.md" -> "美团外卖平台红包使用规则"
        retrieved_base = retrieved_doc_name.rsplit('.', 1)[0]  # 去.md
        retrieved_base = ''.join([c for c in retrieved_base if not c.isdigit()])  # 去数字
        
        ground_truth_base = ground_truth_doc.rsplit('.', 1)[0]
        ground_truth_base = ''.join([c for c in ground_truth_base if not c.isdigit()])
        
        if retrieved_base == ground_truth_base:
            return True
        
        # 核心关键词匹配（容错）
        # 提取5个字以上的连续中文作为核心短语
        import re
        retrieved_keywords = set(re.findall(r'[\u4e00-\u9fa5]{5,}', retrieved_doc_name))
        ground_truth_keywords = set(re.findall(r'[\u4e00-\u9fa5]{5,}', ground_truth_doc))
        
        # 如果有共同的长关键词，认为相关
        if retrieved_keywords & ground_truth_keywords:
            return True
        
        return False
    
    def _calculate_precision_recall_at_k(self, retrieved_docs, ground_truth_doc, k):
        """
        计算Precision@K和Recall@K
        
        图片1.1.1 精确匹配指标：
        Precision = |{相关文档} ∩ {检索文档}| / |{检索文档}|
        Recall = |{相关文档} ∩ {检索文档}| / |{相关文档}|
        
        Args:
            retrieved_docs: 检索到的文档列表（按相关性排序）
            ground_truth_doc: ground truth文档（单个）
            k: 截断位置
            
        Returns:
            precision, recall
        """
        # 取前K个检索结果
        top_k_docs = retrieved_docs[:k]
        
        # 计算相关文档数
        relevant_count = sum(1 for doc in top_k_docs 
                           if self._is_relevant(doc, ground_truth_doc))
        
        # Precision@K = 相关文档数 / K
        precision = relevant_count / k if k > 0 else 0
        
        # Recall@K = 相关文档数 / 总相关文档数（这里只有1个ground truth）
        recall = relevant_count / 1.0  # 二值：找到了就是1，没找到就是0
        
        return precision, recall
    
    def _calculate_mrr(self, retrieved_docs, ground_truth_doc):
        """
        计算MRR (Mean Reciprocal Rank)
        
        图片1.1.2 排序质量指标：
        MRR = 1 / rank (第一个相关文档的排名倒数)
        
        Args:
            retrieved_docs: 检索到的文档列表
            ground_truth_doc: ground truth文档
            
        Returns:
            float: RR值（0-1之间）
        """
        for rank, doc in enumerate(retrieved_docs, start=1):
            if self._is_relevant(doc, ground_truth_doc):
                return 1.0 / rank
        return 0.0
    
    def _calculate_average_precision(self, retrieved_docs, ground_truth_doc):
        """
        计算AP (Average Precision)
        
        图片1.1.3 平均精度：
        AP = (Σ P(k) × rel(k)) / |相关文档数|
        
        Args:
            retrieved_docs: 检索到的文档列表
            ground_truth_doc: ground truth文档
            
        Returns:
            float: AP值
        """
        relevant_count = 0
        precision_sum = 0.0
        
        for rank, doc in enumerate(retrieved_docs, start=1):
            if self._is_relevant(doc, ground_truth_doc):
                relevant_count += 1
                precision_at_k = relevant_count / rank
                precision_sum += precision_at_k
        
        # AP = 精度之和 / 相关文档总数
        if relevant_count > 0:
            return precision_sum / 1.0  # 只有1个ground truth
        return 0.0
    
    def _calculate_ndcg_at_k(self, retrieved_docs, ground_truth_doc, k):
        """
        计算NDCG@K (Normalized Discounted Cumulative Gain)
        
        DCG@K = Σ (rel_i / log2(i+1))
        NDCG@K = DCG@K / IDCG@K
        
        Args:
            retrieved_docs: 检索到的文档列表
            ground_truth_doc: ground truth文档
            k: 截断位置
            
        Returns:
            float: NDCG值
        """
        # 计算DCG@K
        dcg = 0.0
        for i, doc in enumerate(retrieved_docs[:k], start=1):
            relevance = 1.0 if self._is_relevant(doc, ground_truth_doc) else 0.0
            dcg += relevance / np.log2(i + 1)
        
        # 计算IDCG@K (理想情况：相关文档排第一)
        idcg = 1.0 / np.log2(2)  # 只有1个相关文档，排在第1位
        
        # NDCG = DCG / IDCG
        if idcg > 0:
            return dcg / idcg
        return 0.0
    
    def evaluate(self):
        """
        执行完整评估
        
        Returns:
            dict: 评估结果
        """
        results = {
            'engine': self.llm_engine,
            'total_questions': len(self.dataset),
            
            # 分类准确率
            'category_accuracy_top1': 0,
            'category_accuracy_top2': 0,
            
            # Precision@K 和 Recall@K
            'precision': {k: [] for k in [1, 3, 5, 10]},
            'recall': {k: [] for k in [1, 3, 5, 10]},
            
            # MRR和MAP
            'mrr_scores': [],
            'ap_scores': [],
            
            # NDCG@K
            'ndcg': {k: [] for k in [3, 5, 10]},
            
            # 延迟统计
            'latencies': [],
            
            # 失败案例（检索不到任何结果）
            'failures': []
        }
        
        print(f"\n{'='*60}")
        print(f"开始评估 {self.llm_engine.upper()} 引擎")
        print(f"{'='*60}\n")
        
        for qa in tqdm(self.dataset, desc=f"评估{self.llm_engine.upper()}"):
            try:
                start_time = time.time()
                
                # 执行检索
                retrieved_chunks, predicted_categories = self.rag_bot.retrieve(qa['question'])
                
                latency = time.time() - start_time
                results['latencies'].append(latency)
                
                # 1. 评估分类准确率
                if predicted_categories:
                    top1_category = predicted_categories.get('top1', '')
                    top2_category = predicted_categories.get('top2', '')
                    
                    if qa['category'] == top1_category:
                        results['category_accuracy_top1'] += 1
                    
                    if qa['category'] in [top1_category, top2_category]:
                        results['category_accuracy_top2'] += 1
                
                # 2. 提取检索到的文档名列表
                retrieved_doc_names = []
                for chunk in retrieved_chunks:
                    if isinstance(chunk, dict):
                        doc_name = chunk.get('source', '')
                        if doc_name and doc_name not in retrieved_doc_names:
                            retrieved_doc_names.append(doc_name)
                
                if not retrieved_doc_names:
                    # 没有检索到任何文档
                    results['failures'].append({
                        'question': qa['question'],
                        'category': qa['category'],
                        'ground_truth': qa['source_doc'],
                        'error': '未检索到任何文档'
                    })
                    
                    # 所有指标记0
                    results['mrr_scores'].append(0.0)
                    results['ap_scores'].append(0.0)
                    for k in [1, 3, 5, 10]:
                        results['precision'][k].append(0.0)
                        results['recall'][k].append(0.0)
                    for k in [3, 5, 10]:
                        results['ndcg'][k].append(0.0)
                    continue
                
                # 3. 计算各项指标
                ground_truth = qa['source_doc']
                
                # Precision@K 和 Recall@K
                for k in [1, 3, 5, 10]:
                    p, r = self._calculate_precision_recall_at_k(
                        retrieved_doc_names, ground_truth, k
                    )
                    results['precision'][k].append(p)
                    results['recall'][k].append(r)
                
                # MRR
                mrr = self._calculate_mrr(retrieved_doc_names, ground_truth)
                results['mrr_scores'].append(mrr)
                
                # AP
                ap = self._calculate_average_precision(retrieved_doc_names, ground_truth)
                results['ap_scores'].append(ap)
                
                # NDCG@K
                for k in [3, 5, 10]:
                    ndcg = self._calculate_ndcg_at_k(retrieved_doc_names, ground_truth, k)
                    results['ndcg'][k].append(ndcg)
                
                # 如果MRR=0，说明没找到相关文档，记录为失败案例
                if mrr == 0.0:
                    results['failures'].append({
                        'question': qa['question'],
                        'category': qa['category'],
                        'ground_truth': ground_truth,
                        'retrieved': retrieved_doc_names[:5]
                    })
                    
            except Exception as e:
                print(f"\n❌ 评估失败: {qa['question'][:50]}...")
                print(f"   错误: {e}")
                results['latencies'].append(0)
                results['mrr_scores'].append(0.0)
                results['ap_scores'].append(0.0)
                for k in [1, 3, 5, 10]:
                    results['precision'][k].append(0.0)
                    results['recall'][k].append(0.0)
                for k in [3, 5, 10]:
                    results['ndcg'][k].append(0.0)
                results['failures'].append({
                    'question': qa['question'],
                    'error': str(e)
                })
        
        # 4. 计算平均值
        n = len(self.dataset)
        results['category_accuracy_top1'] /= n
        results['category_accuracy_top2'] /= n
        
        # 平均Precision@K和Recall@K
        for k in [1, 3, 5, 10]:
            results[f'precision@{k}'] = np.mean(results['precision'][k])
            results[f'recall@{k}'] = np.mean(results['recall'][k])
        
        # 删除原始列表（太大）
        del results['precision']
        del results['recall']
        
        # MRR和MAP
        results['MRR'] = np.mean(results['mrr_scores'])
        results['MAP'] = np.mean(results['ap_scores'])
        
        # 平均NDCG@K
        for k in [3, 5, 10]:
            results[f'NDCG@{k}'] = np.mean(results['ndcg'][k])
        del results['ndcg']
        
        # 延迟统计
        results['avg_latency'] = np.mean(results['latencies'])
        results['median_latency'] = np.median(results['latencies'])
        
        # 输出结果摘要
        print(f"\n{'='*60}")
        print(f"{self.llm_engine.upper()} 引擎评估完成")
        print(f"{'='*60}")
        print(f"分类准确率 (Top-1): {results['category_accuracy_top1']:.2%}")
        print(f"分类准确率 (Top-2): {results['category_accuracy_top2']:.2%}")
        print(f"Recall@5: {results['recall@5']:.2%}")
        print(f"MRR: {results['MRR']:.3f}")
        print(f"MAP: {results['MAP']:.3f}")
        print(f"NDCG@5: {results['NDCG@5']:.3f}")
        print(f"平均延迟: {results['avg_latency']:.2f}秒")
        print(f"失败案例: {len(results['failures'])} 个")
        print(f"{'='*60}\n")
        
        return results


def main():
    """主函数：串行评估两个引擎"""
    
    print("="*60)
    print("RAG系统标准IR评估")
    print("="*60)
    
    # 加载数据集
    print("\n📂 加载评估数据集...")
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    print(f"✅ 已加载 {len(dataset)} 个问答对\n")
    
    # 评估vLLM引擎
    print("\n" + "="*60)
    print("评估 vLLM 引擎")
    print("="*60)
    vllm_evaluator = StandardIREvaluator(dataset, llm_engine='vllm')
    vllm_results = vllm_evaluator.evaluate()
    
    # 保存结果
    vllm_file = RESULTS_DIR / 'vllm_results_v2.json'
    with open(vllm_file, 'w', encoding='utf-8') as f:
        json.dump(vllm_results, f, ensure_ascii=False, indent=2)
    print(f"✅ vLLM结果已保存: {vllm_file}\n")
    
    # 评估Ollama引擎
    print("\n" + "="*60)
    print("评估 Ollama 引擎")
    print("="*60)
    ollama_evaluator = StandardIREvaluator(dataset, llm_engine='ollama')
    ollama_results = ollama_evaluator.evaluate()
    
    # 保存结果
    ollama_file = RESULTS_DIR / 'ollama_results_v2.json'
    with open(ollama_file, 'w', encoding='utf-8') as f:
        json.dump(ollama_results, f, ensure_ascii=False, indent=2)
    print(f"✅ Ollama结果已保存: {ollama_file}\n")
    
    # 快速对比
    print("\n" + "="*60)
    print("评估完成 - 快速对比")
    print("="*60)
    print(f"\n{'指标':<30} {'vLLM':<15} {'Ollama':<15} {'差异':<10}")
    print("-"*70)
    print(f"{'分类准确率(Top-2)':<30} {vllm_results['category_accuracy_top2']:<14.1%} {ollama_results['category_accuracy_top2']:<14.1%} {(vllm_results['category_accuracy_top2']-ollama_results['category_accuracy_top2'])*100:+.1f}%")
    print(f"{'Recall@5':<30} {vllm_results['recall@5']:<14.1%} {ollama_results['recall@5']:<14.1%} {(vllm_results['recall@5']-ollama_results['recall@5'])*100:+.1f}%")
    print(f"{'MRR':<30} {vllm_results['MRR']:<14.3f} {ollama_results['MRR']:<14.3f} {(vllm_results['MRR']-ollama_results['MRR']):+.3f}")
    print(f"{'MAP':<30} {vllm_results['MAP']:<14.3f} {ollama_results['MAP']:<14.3f} {(vllm_results['MAP']-ollama_results['MAP']):+.3f}")
    print(f"{'NDCG@5':<30} {vllm_results['NDCG@5']:<14.3f} {ollama_results['NDCG@5']:<14.3f} {(vllm_results['NDCG@5']-ollama_results['NDCG@5']):+.3f}")
    print(f"{'平均延迟(秒)':<30} {vllm_results['avg_latency']:<14.1f} {ollama_results['avg_latency']:<14.1f} {(vllm_results['avg_latency']-ollama_results['avg_latency']):+.1f}")
    print("="*70)
    print(f"\n下一步: 运行 report_generator_v2.py 生成详细报告")
    print("="*60)


if __name__ == '__main__':
    main()


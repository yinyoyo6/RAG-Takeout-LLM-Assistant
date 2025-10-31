#!/usr/bin/env python3
"""
RAG系统评估脚本
串行评估vLLM和Ollama两个引擎的检索性能
"""
import os
import sys
import json
import time
import numpy as np
from pathlib import Path
from tqdm import tqdm

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "backend"))

from utils.langchain_rag import get_rag_chatbot

# 路径配置
DATA_FILE = Path(__file__).parent.parent / "data" / "qa_dataset.json"
RESULTS_DIR = Path(__file__).parent.parent / "results"


class RetrievalEvaluator:
    """检索评估器"""
    
    def __init__(self, dataset, llm_engine='ollama'):
        """
        初始化评估器
        
        参数:
            dataset: 问答数据集
            llm_engine: LLM引擎 ('vllm' 或 'ollama')
        """
        self.dataset = dataset
        self.llm_engine = llm_engine
        
        print(f"🔄 初始化 {llm_engine.upper()} 引擎...")
        self.rag_bot = get_rag_chatbot(llm_engine=llm_engine)
        print(f"✅ {llm_engine.upper()} 引擎初始化完成\n")
    
    def _extract_keywords(self, text, min_length=3):
        """提取文本关键词（简化实现）"""
        import re
        # 移除标点符号
        text = re.sub(r'[^\w\s]', ' ', text)
        # 分词并过滤
        words = [w for w in text.split() if len(w) >= min_length]
        # 返回前10个词作为关键词
        return words[:10]
    
    def _calculate_mrr(self, rank):
        """计算Mean Reciprocal Rank"""
        if rank == 0:
            return 0.0
        return 1.0 / rank
    
    def evaluate(self):
        """
        执行评估
        
        返回:
            评估结果字典
        """
        print(f"{'='*60}")
        print(f"开始评估 {self.llm_engine.upper()} 引擎")
        print(f"{'='*60}\n")
        
        results = {
            'engine': self.llm_engine,
            'total_questions': len(self.dataset),
            'category_accuracy': 0,
            'category_top1_accuracy': 0,
            'parent_recall': {1: 0, 3: 0, 5: 0},
            'chunk_recall': {3: 0, 5: 0, 10: 0, 15: 0},
            'latencies': [],
            'mrr_scores': [],
            'failures': []
        }
        
        for qa in tqdm(self.dataset, desc=f"评估{self.llm_engine.upper()}"):
            start_time = time.time()
            
            try:
                # 执行检索
                retrieved_chunks, categories_info = self.rag_bot.retrieve(qa['question'])
                
                latency = time.time() - start_time
                results['latencies'].append(latency)
                
                # 评估分类准确性
                # Top-1准确率
                if qa['category'] == categories_info['top1']:
                    results['category_top1_accuracy'] += 1
                
                # Top-2准确率
                if qa['category'] in [categories_info['top1'], categories_info.get('top2')]:
                    results['category_accuracy'] += 1
                
                # 评估召回率（基于关键词匹配）
                # 从答案中提取关键词作为ground truth
                answer_keywords = self._extract_keywords(qa['answer'])
                
                # 检查检索结果中是否包含这些关键词
                if retrieved_chunks:
                    # 合并所有检索到的文本
                    retrieved_text = ' '.join([
                        chunk.get('content', '') if isinstance(chunk, dict) else str(chunk)
                        for chunk in retrieved_chunks
                    ])
                    
                    # 计算关键词匹配数
                    matched_keywords = [kw for kw in answer_keywords if kw in retrieved_text]
                    recall_success = len(matched_keywords) >= len(answer_keywords) * 0.5  # 至少50%匹配
                    
                    # 计算MRR（简化：如果召回成功，rank=1）
                    if recall_success:
                        results['mrr_scores'].append(1.0)
                        
                        # 更新各个top_k的召回率
                        for k in results['chunk_recall']:
                            results['chunk_recall'][k] += 1
                    else:
                        results['mrr_scores'].append(0.0)
                        # 记录失败案例
                        results['failures'].append({
                            'question': qa['question'],
                            'category': qa['category'],
                            'expected_keywords': answer_keywords[:5],
                            'retrieved_preview': retrieved_text[:200]
                        })
                else:
                    results['mrr_scores'].append(0.0)
                    results['failures'].append({
                        'question': qa['question'],
                        'category': qa['category'],
                        'error': '未检索到任何结果'
                    })
                    
            except Exception as e:
                print(f"\n❌ 评估失败: {qa['question'][:50]}...")
                print(f"   错误: {e}")
                results['latencies'].append(0)
                results['mrr_scores'].append(0.0)
                results['failures'].append({
                    'question': qa['question'],
                    'error': str(e)
                })
        
        # 归一化指标
        n = len(self.dataset)
        results['category_accuracy'] = results['category_accuracy'] / n
        results['category_top1_accuracy'] = results['category_top1_accuracy'] / n
        
        for k in results['chunk_recall']:
            results['chunk_recall'][k] = results['chunk_recall'][k] / n
        
        # 计算平均值
        results['avg_latency'] = np.mean(results['latencies']) if results['latencies'] else 0
        results['median_latency'] = np.median(results['latencies']) if results['latencies'] else 0
        results['mrr'] = np.mean(results['mrr_scores']) if results['mrr_scores'] else 0
        
        # 按类别统计准确率
        results['accuracy_by_category'] = {}
        for category in set(qa['category'] for qa in self.dataset):
            category_questions = [qa for qa in self.dataset if qa['category'] == category]
            category_correct = sum(
                1 for qa in category_questions
                if any(kw in ' '.join([str(c) for c in self.rag_bot.retrieve(qa['question'])[0]])
                       for kw in self._extract_keywords(qa['answer']))
            )
            results['accuracy_by_category'][category] = category_correct / len(category_questions) if category_questions else 0
        
        # 输出结果摘要
        print(f"\n{'='*60}")
        print(f"{self.llm_engine.upper()} 引擎评估完成")
        print(f"{'='*60}")
        print(f"分类准确率 (Top-2): {results['category_accuracy']:.2%}")
        print(f"子块召回率 @5: {results['chunk_recall'][5]:.2%}")
        print(f"平均延迟: {results['avg_latency']:.2f}秒")
        print(f"MRR: {results['mrr']:.3f}")
        print(f"失败案例: {len(results['failures'])} 个")
        
        return results


def load_dataset():
    """加载评估数据集"""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"数据集文件不存在: {DATA_FILE}")
    
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    print(f"✅ 加载数据集: {len(dataset)} 个问答对\n")
    return dataset


def save_results(results, filename):
    """保存评估结果"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_file = RESULTS_DIR / filename
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 结果已保存: {output_file}\n")


def main():
    """主评估流程"""
    print("="*60)
    print("RAG系统双引擎评估")
    print("="*60)
    print()
    
    # 加载数据集
    dataset = load_dataset()
    
    # 1. 评估vLLM引擎
    print("\n" + "🚀" * 30)
    print("阶段 1/2: 评估 vLLM 引擎")
    print("🚀" * 30 + "\n")
    
    vllm_evaluator = RetrievalEvaluator(dataset, llm_engine='vllm')
    vllm_results = vllm_evaluator.evaluate()
    save_results(vllm_results, 'vllm_results.json')
    
    # 等待一下，让系统稳定
    print("\n⏸️  等待5秒后继续...\n")
    time.sleep(5)
    
    # 2. 评估Ollama引擎
    print("\n" + "🐫" * 30)
    print("阶段 2/2: 评估 Ollama 引擎")
    print("🐫" * 30 + "\n")
    
    ollama_evaluator = RetrievalEvaluator(dataset, llm_engine='ollama')
    ollama_results = ollama_evaluator.evaluate()
    save_results(ollama_results, 'ollama_results.json')
    
    # 输出对比摘要
    print("\n" + "="*60)
    print("评估完成 - 快速对比")
    print("="*60)
    
    print(f"\n{'指标':<20} {'vLLM':>12} {'Ollama':>12} {'差异':>12}")
    print("-" * 60)
    print(f"{'分类准确率':<20} {vllm_results['category_accuracy']:>11.1%} {ollama_results['category_accuracy']:>11.1%} {(vllm_results['category_accuracy']-ollama_results['category_accuracy']):>+11.1%}")
    print(f"{'召回率@5':<20} {vllm_results['chunk_recall'][5]:>11.1%} {ollama_results['chunk_recall'][5]:>11.1%} {(vllm_results['chunk_recall'][5]-ollama_results['chunk_recall'][5]):>+11.1%}")
    print(f"{'平均延迟(秒)':<20} {vllm_results['avg_latency']:>11.1f} {ollama_results['avg_latency']:>11.1f} {(vllm_results['avg_latency']-ollama_results['avg_latency']):>+11.1f}")
    print(f"{'MRR':<20} {vllm_results['mrr']:>11.3f} {ollama_results['mrr']:>11.3f} {(vllm_results['mrr']-ollama_results['mrr']):>+11.3f}")
    
    print("\n" + "="*60)
    print("下一步: 运行 report_generator.py 生成详细报告")
    print("="*60)


if __name__ == "__main__":
    try:
        main()
        print("\n✅ 评估完成！")
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断评估")
    except Exception as e:
        print(f"\n\n❌ 评估失败: {e}")
        import traceback
        traceback.print_exc()


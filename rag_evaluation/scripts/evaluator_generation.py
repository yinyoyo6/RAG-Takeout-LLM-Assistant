#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RAG生成阶段评估脚本

评估指标：
- BLEU (Bilingual Evaluation Understudy)
- ROUGE (Recall-Oriented Understudy for Gisting Evaluation)
  - ROUGE-1: 单字匹配
  - ROUGE-2: 双字匹配
  - ROUGE-L: 最长公共子序列

只评估 vLLM + Qwen3-0.6B 模型
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple
import re

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

# 导入RAG系统
from utils.langchain_rag import get_rag_chatbot

# 导入评估指标
try:
    from rouge_score import rouge_scorer
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    import nltk
    # 下载必要的NLTK数据
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("下载NLTK punkt分词器...")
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
    print("请安装: pip install rouge-score nltk")
    sys.exit(1)


class GenerationEvaluator:
    """生成阶段评估器"""
    
    def __init__(self, llm_engine: str = "vllm", use_global_search: bool = False):
        """
        初始化评估器
        
        Args:
            llm_engine: LLM引擎 ('ollama' 或 'vllm')
            use_global_search: 是否使用全局检索模式
        """
        self.llm_engine = llm_engine
        self.use_global_search = use_global_search
        
        print(f"🚀 初始化RAG系统 (引擎: {llm_engine}, 检索模式: {'全局' if use_global_search else 'BERT分类'})")
        self.rag_bot = get_rag_chatbot(llm_engine=llm_engine)
        
        # 初始化ROUGE评分器
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=False  # 中文不需要词干提取
        )
        
        # BLEU平滑函数
        self.smooth_fn = SmoothingFunction().method1
        
        # 结果统计
        self.results = []
        
    def _tokenize_chinese(self, text: str) -> List[str]:
        """
        中文分词（简单的字符级分词）
        
        对于更精确的评估，可以使用jieba分词
        """
        # 移除空白字符
        text = re.sub(r'\s+', '', text)
        # 字符级分词
        return list(text)
    
    def _calculate_bleu(self, reference: str, hypothesis: str) -> Dict[str, float]:
        """
        计算BLEU分数
        
        Args:
            reference: 参考答案
            hypothesis: 生成的答案
            
        Returns:
            BLEU-1, BLEU-2, BLEU-3, BLEU-4分数
        """
        # 分词
        ref_tokens = self._tokenize_chinese(reference)
        hyp_tokens = self._tokenize_chinese(hypothesis)
        
        # 计算不同n-gram的BLEU
        bleu_scores = {}
        
        # BLEU-1
        bleu_scores['bleu-1'] = sentence_bleu(
            [ref_tokens], hyp_tokens,
            weights=(1, 0, 0, 0),
            smoothing_function=self.smooth_fn
        )
        
        # BLEU-2
        bleu_scores['bleu-2'] = sentence_bleu(
            [ref_tokens], hyp_tokens,
            weights=(0.5, 0.5, 0, 0),
            smoothing_function=self.smooth_fn
        )
        
        # BLEU-3
        bleu_scores['bleu-3'] = sentence_bleu(
            [ref_tokens], hyp_tokens,
            weights=(0.33, 0.33, 0.34, 0),
            smoothing_function=self.smooth_fn
        )
        
        # BLEU-4
        bleu_scores['bleu-4'] = sentence_bleu(
            [ref_tokens], hyp_tokens,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=self.smooth_fn
        )
        
        return bleu_scores
    
    def _calculate_rouge(self, reference: str, hypothesis: str) -> Dict[str, float]:
        """
        计算ROUGE分数
        
        Args:
            reference: 参考答案
            hypothesis: 生成的答案
            
        Returns:
            ROUGE-1, ROUGE-2, ROUGE-L的F1分数
        """
        # 对于中文，先进行简单分词（字符级）
        ref_text = ' '.join(self._tokenize_chinese(reference))
        hyp_text = ' '.join(self._tokenize_chinese(hypothesis))
        
        scores = self.rouge_scorer.score(ref_text, hyp_text)
        
        return {
            'rouge-1': scores['rouge1'].fmeasure,
            'rouge-2': scores['rouge2'].fmeasure,
            'rouge-L': scores['rougeL'].fmeasure
        }
    
    def _generate_answer(self, question: str) -> Tuple[str, float]:
        """
        使用RAG系统生成答案
        
        Args:
            question: 用户问题
            
        Returns:
            (生成的答案, 生成耗时)
        """
        start_time = time.time()
        
        # 收集流式输出
        full_response = ""
        try:
            for chunk in self.rag_bot.chat_stream(question, use_global_search=self.use_global_search):
                if chunk.startswith("data: "):
                    chunk_data = chunk[6:].strip()
                    if chunk_data and chunk_data != "[DONE]":
                        try:
                            data = json.loads(chunk_data)
                            if 'text' in data:
                                full_response += data['text']
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            print(f"  ❌ 生成失败: {e}")
            return "", 0.0
        
        latency = time.time() - start_time
        return full_response.strip(), latency
    
    def evaluate_question(self, qa_item: Dict) -> Dict:
        """
        评估单个问题
        
        Args:
            qa_item: 问题-答案对
            
        Returns:
            评估结果
        """
        question = qa_item['question']
        reference_answer = qa_item['answer']
        qa_id = qa_item['id']
        
        print(f"\n📝 [{qa_id}] {question}")
        
        # 生成答案
        generated_answer, latency = self._generate_answer(question)
        
        if not generated_answer:
            print(f"  ⚠️  生成答案为空")
            return None
        
        print(f"  ⏱️  生成耗时: {latency:.2f}s")
        print(f"  📊 参考答案长度: {len(reference_answer)} 字符")
        print(f"  📊 生成答案长度: {len(generated_answer)} 字符")
        
        # 计算BLEU分数
        bleu_scores = self._calculate_bleu(reference_answer, generated_answer)
        print(f"  📈 BLEU-1: {bleu_scores['bleu-1']:.4f}")
        print(f"  📈 BLEU-2: {bleu_scores['bleu-2']:.4f}")
        print(f"  📈 BLEU-4: {bleu_scores['bleu-4']:.4f}")
        
        # 计算ROUGE分数
        rouge_scores = self._calculate_rouge(reference_answer, generated_answer)
        print(f"  📈 ROUGE-1: {rouge_scores['rouge-1']:.4f}")
        print(f"  📈 ROUGE-2: {rouge_scores['rouge-2']:.4f}")
        print(f"  📈 ROUGE-L: {rouge_scores['rouge-L']:.4f}")
        
        # 返回结果
        result = {
            'id': qa_id,
            'question': question,
            'reference_answer': reference_answer,
            'generated_answer': generated_answer,
            'difficulty': qa_item.get('difficulty', '未知'),
            'category': qa_item.get('category', '未知'),
            'latency': latency,
            'bleu': bleu_scores,
            'rouge': rouge_scores
        }
        
        return result
    
    def evaluate_all(self, qa_dataset_path: str) -> Dict:
        """
        评估所有问题
        
        Args:
            qa_dataset_path: QA数据集路径
            
        Returns:
            评估统计结果
        """
        # 加载数据集
        print(f"📂 加载数据集: {qa_dataset_path}")
        with open(qa_dataset_path, 'r', encoding='utf-8') as f:
            qa_dataset = json.load(f)
        
        total_questions = len(qa_dataset)
        print(f"📊 总问题数: {total_questions}")
        
        # 逐个评估
        self.results = []
        for i, qa_item in enumerate(qa_dataset, 1):
            print(f"\n{'='*80}")
            print(f"进度: {i}/{total_questions}")
            
            result = self.evaluate_question(qa_item)
            if result:
                self.results.append(result)
        
        # 计算统计数据
        stats = self._calculate_statistics()
        
        return stats
    
    def _calculate_statistics(self) -> Dict:
        """计算评估统计数据"""
        if not self.results:
            return {}
        
        # 初始化累计分数
        total_bleu1 = 0
        total_bleu2 = 0
        total_bleu3 = 0
        total_bleu4 = 0
        total_rouge1 = 0
        total_rouge2 = 0
        total_rougeL = 0
        total_latency = 0
        
        # 按难度分组统计
        by_difficulty = {}
        
        # 按类别分组统计
        by_category = {}
        
        for result in self.results:
            # 累计总分
            total_bleu1 += result['bleu']['bleu-1']
            total_bleu2 += result['bleu']['bleu-2']
            total_bleu3 += result['bleu']['bleu-3']
            total_bleu4 += result['bleu']['bleu-4']
            total_rouge1 += result['rouge']['rouge-1']
            total_rouge2 += result['rouge']['rouge-2']
            total_rougeL += result['rouge']['rouge-L']
            total_latency += result['latency']
            
            # 按难度统计
            difficulty = result['difficulty']
            if difficulty not in by_difficulty:
                by_difficulty[difficulty] = {
                    'count': 0,
                    'bleu-1': 0,
                    'bleu-4': 0,
                    'rouge-1': 0,
                    'rouge-L': 0
                }
            by_difficulty[difficulty]['count'] += 1
            by_difficulty[difficulty]['bleu-1'] += result['bleu']['bleu-1']
            by_difficulty[difficulty]['bleu-4'] += result['bleu']['bleu-4']
            by_difficulty[difficulty]['rouge-1'] += result['rouge']['rouge-1']
            by_difficulty[difficulty]['rouge-L'] += result['rouge']['rouge-L']
            
            # 按类别统计
            category = result['category']
            if category not in by_category:
                by_category[category] = {
                    'count': 0,
                    'bleu-1': 0,
                    'bleu-4': 0,
                    'rouge-1': 0,
                    'rouge-L': 0
                }
            by_category[category]['count'] += 1
            by_category[category]['bleu-1'] += result['bleu']['bleu-1']
            by_category[category]['bleu-4'] += result['bleu']['bleu-4']
            by_category[category]['rouge-1'] += result['rouge']['rouge-1']
            by_category[category]['rouge-L'] += result['rouge']['rouge-L']
        
        n = len(self.results)
        
        # 计算平均值
        for difficulty in by_difficulty:
            count = by_difficulty[difficulty]['count']
            by_difficulty[difficulty]['avg_bleu-1'] = by_difficulty[difficulty]['bleu-1'] / count
            by_difficulty[difficulty]['avg_bleu-4'] = by_difficulty[difficulty]['bleu-4'] / count
            by_difficulty[difficulty]['avg_rouge-1'] = by_difficulty[difficulty]['rouge-1'] / count
            by_difficulty[difficulty]['avg_rouge-L'] = by_difficulty[difficulty]['rouge-L'] / count
        
        for category in by_category:
            count = by_category[category]['count']
            by_category[category]['avg_bleu-1'] = by_category[category]['bleu-1'] / count
            by_category[category]['avg_bleu-4'] = by_category[category]['bleu-4'] / count
            by_category[category]['avg_rouge-1'] = by_category[category]['rouge-1'] / count
            by_category[category]['avg_rouge-L'] = by_category[category]['rouge-L'] / count
        
        stats = {
            'total_questions': n,
            'avg_bleu-1': total_bleu1 / n,
            'avg_bleu-2': total_bleu2 / n,
            'avg_bleu-3': total_bleu3 / n,
            'avg_bleu-4': total_bleu4 / n,
            'avg_rouge-1': total_rouge1 / n,
            'avg_rouge-2': total_rouge2 / n,
            'avg_rouge-L': total_rougeL / n,
            'avg_latency': total_latency / n,
            'by_difficulty': by_difficulty,
            'by_category': by_category
        }
        
        return stats
    
    def save_results(self, output_dir: str):
        """保存评估结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存详细结果
        results_file = os.path.join(
            output_dir, 
            f"generation_{self.llm_engine}_{'global' if self.use_global_search else 'bert'}_results.json"
        )
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
        
        print(f"\n✅ 详细结果已保存: {results_file}")
        
        # 保存统计数据
        stats = self._calculate_statistics()
        stats_file = os.path.join(
            output_dir,
            f"generation_{self.llm_engine}_{'global' if self.use_global_search else 'bert'}_stats.json"
        )
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        
        print(f"✅ 统计数据已保存: {stats_file}")


def main():
    """主函数"""
    # 配置
    llm_engine = "vllm"  # 只评估vLLM
    use_global_search = False  # 默认使用BERT检索（更快）
    
    # 路径
    project_root = Path(__file__).resolve().parents[2]
    qa_dataset_path = project_root / "rag_evaluation" / "data" / "qa_dataset.json"
    output_dir = project_root / "rag_evaluation" / "results"
    
    print("="*80)
    print("🎯 RAG生成阶段评估")
    print("="*80)
    print(f"引擎: {llm_engine}")
    print(f"检索模式: {'全局检索' if use_global_search else 'BERT分类检索'}")
    print(f"数据集: {qa_dataset_path}")
    print("="*80)
    
    # 创建评估器
    evaluator = GenerationEvaluator(
        llm_engine=llm_engine,
        use_global_search=use_global_search
    )
    
    # 执行评估
    start_time = time.time()
    stats = evaluator.evaluate_all(str(qa_dataset_path))
    total_time = time.time() - start_time
    
    # 打印统计结果
    print("\n" + "="*80)
    print("📊 评估结果统计")
    print("="*80)
    print(f"总问题数: {stats['total_questions']}")
    print(f"总耗时: {total_time/60:.2f} 分钟")
    print(f"平均延迟: {stats['avg_latency']:.2f}s")
    print()
    print(f"【BLEU分数】")
    print(f"  BLEU-1: {stats['avg_bleu-1']:.4f}")
    print(f"  BLEU-2: {stats['avg_bleu-2']:.4f}")
    print(f"  BLEU-3: {stats['avg_bleu-3']:.4f}")
    print(f"  BLEU-4: {stats['avg_bleu-4']:.4f}")
    print()
    print(f"【ROUGE分数】")
    print(f"  ROUGE-1: {stats['avg_rouge-1']:.4f}")
    print(f"  ROUGE-2: {stats['avg_rouge-2']:.4f}")
    print(f"  ROUGE-L: {stats['avg_rouge-L']:.4f}")
    print("="*80)
    
    # 保存结果
    evaluator.save_results(str(output_dir))
    
    print("\n✅ 评估完成！")


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RAG生成阶段评估脚本（API版本）

通过调用Django API进行评估，避免直接加载模型导致内存不足
"""

import os
import sys
import json
import time
import requests
from pathlib import Path
from typing import Dict, List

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
    print("请安装: pip install rouge-score nltk")
    sys.exit(1)


# API配置
API_BASE_URL = "http://localhost:8888/api"


class GenerationEvaluatorAPI:
    """生成阶段评估器（API版本）"""
    
    def __init__(self, llm_engine: str = "vllm", use_global_search: bool = False):
        self.llm_engine = llm_engine
        self.use_global_search = use_global_search
        
        # 初始化ROUGE评分器
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=False
        )
        
        # BLEU平滑函数
        self.smooth_fn = SmoothingFunction().method1
        
        # 结果统计
        self.results = []
        
        # 检查API连接
        self._check_api()
    
    def _check_api(self):
        """检查API是否可用"""
        try:
            response = requests.get(f"{API_BASE_URL}/health", timeout=5)
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Django API连接正常")
                print(f"   引擎状态: {data.get('engines', {})}")
            else:
                print(f"❌ API响应异常: {response.status_code}")
                sys.exit(1)
        except Exception as e:
            print(f"❌ 无法连接到Django API: {e}")
            print(f"请确保Django后端运行在 {API_BASE_URL}")
            sys.exit(1)
    
    def _tokenize_chinese(self, text: str) -> List[str]:
        """中文分词（字符级）"""
        import re
        text = re.sub(r'\s+', '', text)
        return list(text)
    
    def _calculate_bleu(self, reference: str, hypothesis: str) -> Dict[str, float]:
        """计算BLEU分数"""
        ref_tokens = self._tokenize_chinese(reference)
        hyp_tokens = self._tokenize_chinese(hypothesis)
        
        return {
            'bleu-1': sentence_bleu([ref_tokens], hyp_tokens, weights=(1, 0, 0, 0), smoothing_function=self.smooth_fn),
            'bleu-2': sentence_bleu([ref_tokens], hyp_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=self.smooth_fn),
            'bleu-3': sentence_bleu([ref_tokens], hyp_tokens, weights=(0.33, 0.33, 0.34, 0), smoothing_function=self.smooth_fn),
            'bleu-4': sentence_bleu([ref_tokens], hyp_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=self.smooth_fn),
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
    
    def _generate_answer_api(self, question: str) -> tuple:
        """通过API生成答案"""
        start_time = time.time()
        
        try:
            response = requests.post(
                f"{API_BASE_URL}/chat",
                json={
                    "message": question,
                    "engine": self.llm_engine,
                    "use_global_search": self.use_global_search
                },
                stream=True,
                timeout=60
            )
            
            if response.status_code != 200:
                print(f"  ❌ API请求失败: {response.status_code}")
                return "", 0.0
            
            # 解析流式响应
            full_response = ""
            for line in response.iter_lines():
                if line:
                    line_str = line.decode('utf-8')
                    if line_str.startswith("data: "):
                        chunk_data = line_str[6:].strip()
                        if chunk_data and chunk_data != "[DONE]":
                            try:
                                data = json.loads(chunk_data)
                                if 'text' in data:
                                    full_response += data['text']
                            except json.JSONDecodeError:
                                continue
            
            latency = time.time() - start_time
            return full_response.strip(), latency
            
        except Exception as e:
            print(f"  ❌ API调用异常: {e}")
            return "", 0.0
    
    def evaluate_question(self, qa_item: Dict) -> Dict:
        """评估单个问题"""
        question = qa_item['question']
        reference_answer = qa_item['answer']
        qa_id = qa_item['id']
        
        print(f"\n📝 [{qa_id}] {question[:50]}...")
        
        # 生成答案
        generated_answer, latency = self._generate_answer_api(question)
        
        if not generated_answer:
            print(f"  ⚠️  生成答案为空")
            return None
        
        print(f"  ⏱️  生成耗时: {latency:.2f}s")
        
        # 计算BLEU分数
        bleu_scores = self._calculate_bleu(reference_answer, generated_answer)
        print(f"  📈 BLEU-1: {bleu_scores['bleu-1']:.4f}, BLEU-4: {bleu_scores['bleu-4']:.4f}")
        
        # 计算ROUGE分数
        rouge_scores = self._calculate_rouge(reference_answer, generated_answer)
        print(f"  📈 ROUGE-1: {rouge_scores['rouge-1']:.4f}, ROUGE-L: {rouge_scores['rouge-L']:.4f}")
        
        return {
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
    
    def evaluate_all(self, qa_dataset_path: str) -> Dict:
        """评估所有问题"""
        print(f"📂 加载数据集: {qa_dataset_path}")
        with open(qa_dataset_path, 'r', encoding='utf-8') as f:
            qa_dataset = json.load(f)
        
        total_questions = len(qa_dataset)
        print(f"📊 总问题数: {total_questions}")
        
        self.results = []
        for i, qa_item in enumerate(qa_dataset, 1):
            print(f"\n{'='*80}")
            print(f"进度: {i}/{total_questions}")
            
            result = self.evaluate_question(qa_item)
            if result:
                self.results.append(result)
        
        stats = self._calculate_statistics()
        return stats
    
    def _calculate_statistics(self) -> Dict:
        """计算统计数据"""
        if not self.results:
            return {}
        
        # 初始化累计分数
        total_bleu1 = sum(r['bleu']['bleu-1'] for r in self.results)
        total_bleu2 = sum(r['bleu']['bleu-2'] for r in self.results)
        total_bleu3 = sum(r['bleu']['bleu-3'] for r in self.results)
        total_bleu4 = sum(r['bleu']['bleu-4'] for r in self.results)
        total_rouge1 = sum(r['rouge']['rouge-1'] for r in self.results)
        total_rouge2 = sum(r['rouge']['rouge-2'] for r in self.results)
        total_rougeL = sum(r['rouge']['rouge-L'] for r in self.results)
        total_latency = sum(r['latency'] for r in self.results)
        
        # 按难度分组
        by_difficulty = {}
        for result in self.results:
            difficulty = result['difficulty']
            if difficulty not in by_difficulty:
                by_difficulty[difficulty] = {
                    'count': 0, 'bleu-1': 0, 'bleu-4': 0, 'rouge-1': 0, 'rouge-L': 0
                }
            by_difficulty[difficulty]['count'] += 1
            by_difficulty[difficulty]['bleu-1'] += result['bleu']['bleu-1']
            by_difficulty[difficulty]['bleu-4'] += result['bleu']['bleu-4']
            by_difficulty[difficulty]['rouge-1'] += result['rouge']['rouge-1']
            by_difficulty[difficulty]['rouge-L'] += result['rouge']['rouge-L']
        
        # 按类别分组
        by_category = {}
        for result in self.results:
            category = result['category']
            if category not in by_category:
                by_category[category] = {
                    'count': 0, 'bleu-1': 0, 'bleu-4': 0, 'rouge-1': 0, 'rouge-L': 0
                }
            by_category[category]['count'] += 1
            by_category[category]['bleu-1'] += result['bleu']['bleu-1']
            by_category[category]['bleu-4'] += result['bleu']['bleu-4']
            by_category[category]['rouge-1'] += result['rouge']['rouge-1']
            by_category[category]['rouge-L'] += result['rouge']['rouge-L']
        
        # 计算平均值
        for difficulty in by_difficulty:
            count = by_difficulty[difficulty]['count']
            for metric in ['bleu-1', 'bleu-4', 'rouge-1', 'rouge-L']:
                by_difficulty[difficulty][f'avg_{metric}'] = by_difficulty[difficulty][metric] / count
        
        for category in by_category:
            count = by_category[category]['count']
            for metric in ['bleu-1', 'bleu-4', 'rouge-1', 'rouge-L']:
                by_category[category][f'avg_{metric}'] = by_category[category][metric] / count
        
        n = len(self.results)
        return {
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
    llm_engine = "vllm"
    use_global_search = False
    
    project_root = Path(__file__).resolve().parents[2]
    qa_dataset_path = project_root / "rag_evaluation" / "data" / "qa_dataset.json"
    output_dir = project_root / "rag_evaluation" / "results"
    
    print("="*80)
    print("🎯 RAG生成阶段评估（API模式）")
    print("="*80)
    print(f"引擎: {llm_engine}")
    print(f"检索模式: {'全局检索' if use_global_search else 'BERT分类检索'}")
    print("="*80)
    
    evaluator = GenerationEvaluatorAPI(
        llm_engine=llm_engine,
        use_global_search=use_global_search
    )
    
    start_time = time.time()
    stats = evaluator.evaluate_all(str(qa_dataset_path))
    total_time = time.time() - start_time
    
    print("\n" + "="*80)
    print("📊 评估结果统计")
    print("="*80)
    print(f"总问题数: {stats['total_questions']}")
    print(f"总耗时: {total_time/60:.2f} 分钟")
    print(f"平均延迟: {stats['avg_latency']:.2f}s")
    print(f"\n【BLEU】 BLEU-1: {stats['avg_bleu-1']:.4f}, BLEU-4: {stats['avg_bleu-4']:.4f}")
    print(f"【ROUGE】ROUGE-1: {stats['avg_rouge-1']:.4f}, ROUGE-L: {stats['avg_rouge-L']:.4f}")
    print("="*80)
    
    evaluator.save_results(str(output_dir))
    print("\n✅ 评估完成！")


if __name__ == "__main__":
    main()



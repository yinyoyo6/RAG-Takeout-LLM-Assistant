"""
全局检索评估器 (无BERT分类、无规则词)
直接在所有文档中进行向量检索，测试纯检索能力
"""
import sys
import os
import json
import time
from tqdm import tqdm

# 添加项目路径
sys.path.append('/root/workdir/project/backend')

from utils.embedding_util import get_embedding_util
from utils.milvus_client import get_milvus_client
from utils.reranker import get_reranker


class GlobalSearchEvaluator:
    """全局检索评估器（跳过分类环节）"""
    
    def __init__(self, llm_engine='vllm'):
        print(f"🔄 初始化全局检索评估器（引擎: {llm_engine.upper()}）...")
        
        self.llm_engine = llm_engine
        
        # 初始化向量化工具
        self.embedder = get_embedding_util()
        
        # 初始化Milvus客户端
        self.milvus_client = get_milvus_client()
        
        # 初始化Reranker
        self.reranker = get_reranker()
        
        print("✅ 初始化完成！")
    
    def retrieve_global(self, query: str, top_k=50):
        """
        全局检索（无分类）- 直接在子文档集合中检索
        
        参数:
            query: 用户问题
            top_k: 检索多少个子块
        
        返回:
            检索到的文档块列表
        """
        # Step 1: 向量化query
        query_vector = self.embedder.embed_text(query)
        
        # Step 2: 全局子块检索（不限制类别和父文档）
        # 直接在子文档集合中搜索全部数据
        try:
            child_results = self.milvus_client.child_collection.search(
                data=[query_vector],
                anns_field="vector",
                param={"metric_type": "IP", "params": {"nprobe": 10}},  # 使用IP距离（内积）
                limit=top_k,
                output_fields=["content", "parent_doc_name", "chunk_index"]
            )
        except Exception as e:
            print(f"  ⚠️  Milvus检索失败: {e}")
            return []
        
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
        
        if not retrieved_chunks:
            return []
        
        # Step 4: Rerank（精排）
        try:
            reranked_chunks = self.reranker.rerank(
                query=query,
                retrieved_chunks=retrieved_chunks,
                top_k=10  # 最终返回10个
            )
        except Exception as e:
            print(f"  ⚠️  Rerank失败: {e}")
            return retrieved_chunks[:10]  # 如果rerank失败，直接返回前10个
        
        return reranked_chunks
    
    def _get_ground_truth_chunks(self, qa):
        """获取ground truth chunk信息"""
        source_doc = qa.get('source_doc', '')
        evidence_clause = qa.get('evidence_clause', '')
        
        # 查询该文档的所有子块
        try:
            results = self.milvus_client.child_collection.query(
                expr=f'parent_doc_name == "{source_doc}"',
                output_fields=["content", "chunk_index", "parent_doc_name"]
            )
            
            # 如果有evidence_clause，尝试精确匹配
            if evidence_clause and results:
                for chunk in results:
                    if evidence_clause in chunk.get('content', ''):
                        return [chunk]
            
            # 否则返回所有该文档的块
            return results if results else []
            
        except Exception as e:
            print(f"  ⚠️  获取ground truth失败: {e}")
            return []
    
    def _calculate_metrics(self, retrieved_chunks, ground_truth_chunks, k_values=[1, 3, 5, 10]):
        """计算检索指标"""
        metrics = {}
        
        if not ground_truth_chunks:
            return {f'recall@{k}': 0.0 for k in k_values}, 0.0, 0.0, 0.0
        
        # 提取ground truth文档名
        gt_docs = set()
        for chunk in ground_truth_chunks:
            doc_name = chunk.get('parent_doc_name', '')
            if doc_name:
                gt_docs.add(doc_name)
        
        # 提取检索到的文档名
        retrieved_docs = []
        for chunk in retrieved_chunks:
            if isinstance(chunk, dict):
                source = chunk.get('source', '')
            else:
                source = getattr(chunk, 'source', '')
            
            if source:
                retrieved_docs.append(source)
        
        # 计算Recall@K
        recall_at_k = {}
        for k in k_values:
            top_k_docs = set(retrieved_docs[:k])
            if gt_docs:
                recall = len(gt_docs & top_k_docs) / len(gt_docs)
            else:
                recall = 0.0
            recall_at_k[f'recall@{k}'] = recall
        
        # 计算MRR
        mrr = 0.0
        for i, doc in enumerate(retrieved_docs, 1):
            if doc in gt_docs:
                mrr = 1.0 / i
                break
        
        # 计算MAP (简化版：只考虑第一个相关文档)
        map_score = mrr
        
        # 计算NDCG@5
        dcg = 0.0
        for i, doc in enumerate(retrieved_docs[:5], 1):
            if doc in gt_docs:
                dcg += 1.0 / (i + 1)  # 简化版NDCG
        
        idcg = sum(1.0 / (i + 1) for i in range(min(len(gt_docs), 5)))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        
        return recall_at_k, mrr, map_score, ndcg
    
    def evaluate(self, dataset, top_k=50):
        """
        评估全局检索性能
        
        参数:
            dataset: 问答数据集
            top_k: 检索子块数量
        """
        results = {
            'total_questions': len(dataset),
            'recall': {1: [], 3: [], 5: [], 10: []},
            'mrr_scores': [],
            'map_scores': [],
            'ndcg_scores': [],
            'latencies': [],
            'failures': [],
            'config': {
                'top_k': top_k,
                'method': '全局检索（无分类、无规则词）'
            }
        }
        
        print(f"\n{'='*60}")
        print(f"开始评估 {self.llm_engine.upper()} 引擎（全局检索模式）")
        print(f"{'='*60}\n")
        
        for qa in tqdm(dataset, desc=f"评估{self.llm_engine.upper()}"):
            question = qa['question']
            
            # 计时
            start_time = time.time()
            
            # 执行全局检索
            try:
                retrieved_chunks = self.retrieve_global(question, top_k=top_k)
            except Exception as e:
                print(f"\n  ⚠️  检索失败: {e}")
                retrieved_chunks = []
            
            latency = time.time() - start_time
            results['latencies'].append(latency)
            
            # 获取ground truth
            ground_truth_chunks = self._get_ground_truth_chunks(qa)
            
            # 计算指标
            recall_at_k, mrr, map_score, ndcg = self._calculate_metrics(
                retrieved_chunks, 
                ground_truth_chunks,
                k_values=[1, 3, 5, 10]
            )
            
            # 记录结果
            for k in [1, 3, 5, 10]:
                results['recall'][k].append(recall_at_k[f'recall@{k}'])
            
            results['mrr_scores'].append(mrr)
            results['map_scores'].append(map_score)
            results['ndcg_scores'].append(ndcg)
            
            # 记录失败案例
            if mrr == 0.0:
                retrieved_docs = [
                    chunk.get('source', '') if isinstance(chunk, dict) 
                    else getattr(chunk, 'source', '')
                    for chunk in retrieved_chunks[:5]
                ]
                
                results['failures'].append({
                    'question': question,
                    'ground_truth': qa.get('source_doc', ''),
                    'category': qa.get('category', ''),
                    'retrieved': list(filter(None, retrieved_docs))
                })
        
        # 计算平均值
        results['avg_recall'] = {
            k: sum(results['recall'][k]) / len(dataset) if results['recall'][k] else 0.0
            for k in [1, 3, 5, 10]
        }
        results['avg_mrr'] = sum(results['mrr_scores']) / len(dataset) if results['mrr_scores'] else 0.0
        results['avg_map'] = sum(results['map_scores']) / len(dataset) if results['map_scores'] else 0.0
        results['avg_ndcg'] = sum(results['ndcg_scores']) / len(dataset) if results['ndcg_scores'] else 0.0
        results['avg_latency'] = sum(results['latencies']) / len(dataset) if results['latencies'] else 0.0
        
        # 打印摘要
        print(f"\n{'='*60}")
        print(f"{self.llm_engine.upper()} 引擎评估完成（全局检索）")
        print(f"{'='*60}")
        print(f"Recall@1: {results['avg_recall'][1]:.2%}")
        print(f"Recall@3: {results['avg_recall'][3]:.2%}")
        print(f"Recall@5: {results['avg_recall'][5]:.2%}")
        print(f"Recall@10: {results['avg_recall'][10]:.2%}")
        print(f"MRR: {results['avg_mrr']:.3f}")
        print(f"MAP: {results['avg_map']:.3f}")
        print(f"NDCG@5: {results['avg_ndcg']:.3f}")
        print(f"平均延迟: {results['avg_latency']:.2f}秒")
        print(f"失败案例: {len(results['failures'])} 个")
        print(f"{'='*60}\n")
        
        return results


def main():
    # 加载数据集
    dataset_path = '/root/workdir/project/rag_evaluation/data/qa_dataset.json'
    
    print("="*60)
    print("RAG系统全局检索评估（无分类、无规则词）")
    print("="*60)
    print()
    
    print("📂 加载评估数据集...")
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    print(f"✅ 已加载 {len(dataset)} 个问答对\n")
    
    # 测试不同的参数配置
    configs = [
        {'top_k': 50, 'name': '默认配置'},
        {'top_k': 100, 'name': '扩大配置'},
    ]
    
    for config in configs:
        print(f"\n{'='*60}")
        print(f"测试配置: {config['name']}")
        print(f"  - 全局子块检索数: {config['top_k']}")
        print(f"  - Rerank后保留: 10个")
        print(f"{'='*60}")
        
        # 评估vLLM引擎
        evaluator = GlobalSearchEvaluator(llm_engine='vllm')
        vllm_results = evaluator.evaluate(dataset, top_k=config['top_k'])
        
        # 保存结果
        output_path = f'/root/workdir/project/rag_evaluation/results/global_search_{config["name"]}_vllm.json'
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(vllm_results, f, ensure_ascii=False, indent=2)
        print(f"✅ 结果已保存: {output_path}")


if __name__ == '__main__':
    main()


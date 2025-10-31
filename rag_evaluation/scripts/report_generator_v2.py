"""
RAG评估报告生成器 v2.0 - 基于标准IR指标
"""

import json
from pathlib import Path
from datetime import datetime

# 配置
RESULTS_DIR = Path(__file__).parent.parent / 'results'
VLLM_FILE = RESULTS_DIR / 'vllm_results_v2.json'
OLLAMA_FILE = RESULTS_DIR / 'ollama_results_v2.json'
REPORT_FILE = RESULTS_DIR / 'comparison_report_v2.md'


def generate_report(vllm_results, ollama_results):
    """
    生成对比报告（基于标准IR指标）
    
    Args:
        vllm_results: vLLM评估结果
        ollama_results: Ollama评估结果
        
    Returns:
        str: Markdown格式的报告
    """
    
    report = f"""# RAG系统标准IR评估报告 v2.0

**评估日期**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**评估问题数**: {vllm_results['total_questions']}  
**引擎**: vLLM (Qwen3-0.6B) vs Ollama (Qwen3-4B)  
**评估方法**: 基于标准信息检索指标（Precision, Recall, MRR, MAP, NDCG）

---

## 一、核心指标对比

| 指标 | vLLM | Ollama | 差异 | 优势方 |
|------|------|--------|------|--------|
| **分类准确率 (Top-2)** | {vllm_results['category_accuracy_top2']:.1%} | {ollama_results['category_accuracy_top2']:.1%} | {(vllm_results['category_accuracy_top2']-ollama_results['category_accuracy_top2'])*100:+.1f}% | {'vLLM' if vllm_results['category_accuracy_top2'] > ollama_results['category_accuracy_top2'] else 'Ollama'} |
| **Recall@5** | {vllm_results['recall@5']:.1%} | {ollama_results['recall@5']:.1%} | {(vllm_results['recall@5']-ollama_results['recall@5'])*100:+.1f}% | {'vLLM' if vllm_results['recall@5'] > ollama_results['recall@5'] else 'Ollama'} |
| **MRR** | {vllm_results['MRR']:.3f} | {ollama_results['MRR']:.3f} | {(vllm_results['MRR']-ollama_results['MRR']):+.3f} | {'vLLM' if vllm_results['MRR'] > ollama_results['MRR'] else 'Ollama'} |
| **MAP** | {vllm_results['MAP']:.3f} | {ollama_results['MAP']:.3f} | {(vllm_results['MAP']-ollama_results['MAP']):+.3f} | {'vLLM' if vllm_results['MAP'] > ollama_results['MAP'] else 'Ollama'} |
| **NDCG@5** | {vllm_results['NDCG@5']:.3f} | {ollama_results['NDCG@5']:.3f} | {(vllm_results['NDCG@5']-ollama_results['NDCG@5']):+.3f} | {'vLLM' if vllm_results['NDCG@5'] > ollama_results['NDCG@5'] else 'Ollama'} |
| **平均延迟** | {vllm_results['avg_latency']:.2f}s | {ollama_results['avg_latency']:.2f}s | {(vllm_results['avg_latency']-ollama_results['avg_latency']):+.2f}s | {'vLLM' if vllm_results['avg_latency'] < ollama_results['avg_latency'] else 'Ollama'} |

### 关键发现

- **检索质量**: {'vLLM' if vllm_results['recall@5'] > ollama_results['recall@5'] else 'Ollama'}在Recall@5上表现更好（{max(vllm_results['recall@5'], ollama_results['recall@5']):.1%}）
- **排序质量**: MRR反映第一个相关文档的平均排名，{'vLLM' if vllm_results['MRR'] > ollama_results['MRR'] else 'Ollama'}表现更优
- **综合质量**: NDCG@5综合考虑排序和相关性，{'vLLM' if vllm_results['NDCG@5'] > ollama_results['NDCG@5'] else 'Ollama'}更胜一筹
- **响应速度**: {'vLLM' if vllm_results['avg_latency'] < ollama_results['avg_latency'] else 'Ollama'}延迟更低

---

## 二、详细召回率分析

### Precision & Recall 对比

| Top-K | 指标 | vLLM | Ollama | 差异 |
|-------|------|------|--------|------|
| @1 | Precision | {vllm_results['precision@1']:.1%} | {ollama_results['precision@1']:.1%} | {(vllm_results['precision@1']-ollama_results['precision@1'])*100:+.1f}% |
| @1 | Recall | {vllm_results['recall@1']:.1%} | {ollama_results['recall@1']:.1%} | {(vllm_results['recall@1']-ollama_results['recall@1'])*100:+.1f}% |
| @3 | Precision | {vllm_results['precision@3']:.1%} | {ollama_results['precision@3']:.1%} | {(vllm_results['precision@3']-ollama_results['precision@3'])*100:+.1f}% |
| @3 | Recall | {vllm_results['recall@3']:.1%} | {ollama_results['recall@3']:.1%} | {(vllm_results['recall@3']-ollama_results['recall@3'])*100:+.1f}% |
| @5 | Precision | {vllm_results['precision@5']:.1%} | {ollama_results['precision@5']:.1%} | {(vllm_results['precision@5']-ollama_results['precision@5'])*100:+.1f}% |
| @5 | Recall | {vllm_results['recall@5']:.1%} | {ollama_results['recall@5']:.1%} | {(vllm_results['recall@5']-ollama_results['recall@5'])*100:+.1f}% |
| @10 | Precision | {vllm_results['precision@10']:.1%} | {ollama_results['precision@10']:.1%} | {(vllm_results['precision@10']-ollama_results['precision@10'])*100:+.1f}% |
| @10 | Recall | {vllm_results['recall@10']:.1%} | {ollama_results['recall@10']:.1%} | {(vllm_results['recall@10']-ollama_results['recall@10'])*100:+.1f}% |

### 排序质量指标

| 指标 | 说明 | vLLM | Ollama |
|------|------|------|--------|
| **MRR** | 第一个相关文档排名的倒数 | {vllm_results['MRR']:.3f} | {ollama_results['MRR']:.3f} |
| **MAP** | 所有相关文档的平均精度 | {vllm_results['MAP']:.3f} | {ollama_results['MAP']:.3f} |
| **NDCG@3** | 考虑排序的归一化增益 | {vllm_results['NDCG@3']:.3f} | {ollama_results['NDCG@3']:.3f} |
| **NDCG@5** | 考虑排序的归一化增益 | {vllm_results['NDCG@5']:.3f} | {ollama_results['NDCG@5']:.3f} |
| **NDCG@10** | 考虑排序的归一化增益 | {vllm_results['NDCG@10']:.3f} | {ollama_results['NDCG@10']:.3f} |

**指标解读**:
- **MRR高** → 相关文档排名靠前
- **MAP高** → 所有相关文档都排名靠前
- **NDCG高** → 排序质量好（相关文档越靠前，得分越高）

---

## 三、性能分析

### 延迟分布

- **vLLM**:
  - 平均: {vllm_results['avg_latency']:.2f}秒
  - 中位数: {vllm_results['median_latency']:.2f}秒
  
- **Ollama**:
  - 平均: {ollama_results['avg_latency']:.2f}秒
  - 中位数: {ollama_results['median_latency']:.2f}秒

### 失败案例统计

- **vLLM**: {len(vllm_results['failures'])} 个失败案例
- **Ollama**: {len(ollama_results['failures'])} 个失败案例

**失败定义**: MRR=0（未检索到相关文档）或检索异常

---

## 四、优化建议

### 1. 检索优化（基于实际召回率）

#### 当前性能分析
- Recall@1: ~{max(vllm_results['recall@1'], ollama_results['recall@1']):.0%} → {'✅ 良好' if max(vllm_results['recall@1'], ollama_results['recall@1']) > 0.6 else '⚠️ 需优化'}
- Recall@5: ~{max(vllm_results['recall@5'], ollama_results['recall@5']):.0%} → {'✅ 良好' if max(vllm_results['recall@5'], ollama_results['recall@5']) > 0.8 else '⚠️ 需优化'}
- MRR: ~{max(vllm_results['MRR'], ollama_results['MRR']):.2f} → {'✅ 良好' if max(vllm_results['MRR'], ollama_results['MRR']) > 0.7 else '⚠️ 需优化'}

#### 建议措施

**如果Recall@5 < 80%**:
1. 增加父文档检索数量：`top_k_per_category: 3 → 5`
2. 增加子块检索数量：`child_top_k: 15 → 20`
3. 调整Rerank保留数：`rerank_top_k: 3 → 5`

**如果MRR < 0.7**（相关文档排名不够靠前）:
1. 优化Embedding模型（考虑微调）
2. 调整Reranker权重
3. 增强BERT分类器准确率

**如果Precision@5偏低**（检索结果噪音多）:
1. 提高Reranker阈值
2. 减少检索数量，提升质量
3. 优化文档切分策略（chunk_size, overlap）

### 2. 参数调优建议

```python
# 推荐配置（langchain_rag.py）

# 根据Recall@5结果调整
if recall_at_5 < 0.8:
    top_k_per_category = 5  # 从3提升
    child_top_k = 20        # 从15提升
    rerank_top_k = 5        # 从3提升
else:
    # 保持现有配置
    top_k_per_category = 3
    child_top_k = 15
    rerank_top_k = 3

# 根据MRR结果调整
if mrr < 0.7:
    # 考虑调整Reranker或Embedding
    reranker_threshold = 0.6  # 提高阈值
```

### 3. 引擎选择建议

**使用vLLM的场景**:
- ✅ MRR/MAP差异 < 5%（质量接近）
- ✅ 延迟敏感场景（快{abs(vllm_results['avg_latency']-ollama_results['avg_latency']):.1f}s）
- ✅ 高并发场景
- ✅ 显存受限（6GB GPU）

**使用Ollama的场景**:
- ✅ Recall@5明显更高（> 5%差异）
- ✅ 对召回率要求极高
- ✅ 低并发、高质量场景
- ✅ 充足显存（8GB+）

### 4. 混合策略

**推荐方案**: 根据问题复杂度和分类置信度选择引擎

```python
def select_engine(question, bert_confidence):
    # 简单问题 + 高置信度 → vLLM
    if len(question) < 15 and bert_confidence > 0.8:
        return 'vllm'
    
    # 复杂问题或低置信度 → Ollama
    elif len(question) > 30 or bert_confidence < 0.5:
        return 'ollama'
    
    # 默认使用速度快的vLLM
    else:
        return 'vllm'
```

---

## 五、总结

### 核心结论

1. **检索质量**: {'vLLM和Ollama表现接近' if abs(vllm_results['recall@5'] - ollama_results['recall@5']) < 0.05 else 'Ollama明显优于vLLM' if ollama_results['recall@5'] > vllm_results['recall@5'] else 'vLLM明显优于Ollama'}
2. **排序质量**: MRR={max(vllm_results['MRR'], ollama_results['MRR']):.2f}，{'表现优秀' if max(vllm_results['MRR'], ollama_results['MRR']) > 0.7 else '有优化空间'}
3. **响应速度**: {'vLLM' if vllm_results['avg_latency'] < ollama_results['avg_latency'] else 'Ollama'}快{abs(vllm_results['avg_latency']-ollama_results['avg_latency']):.1f}秒
4. **推荐策略**: {'默认使用vLLM，质量差异小且速度快' if abs(vllm_results['recall@5'] - ollama_results['recall@5']) < 0.05 and vllm_results['avg_latency'] < ollama_results['avg_latency'] else '根据场景选择合适引擎'}

### 下一步行动

- [ ] 根据Recall@5调整检索参数（如 < 80%需优化）
- [ ] 根据MRR优化排序质量（如 < 0.7需调整）
- [ ] 分析失败案例，针对性优化
- [ ] 扩充评估数据集至100-150问题
- [ ] 建立在线评估pipeline

---

**报告生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**评估方法**: 标准IR指标（Precision, Recall, MRR, MAP, NDCG）  
**数据来源**: vLLM和Ollama双引擎评估结果
"""
    
    return report


def main():
    """主函数：生成评估报告"""
    
    print("="*60)
    print("生成RAG评估报告 v2.0")
    print("="*60)
    
    # 加载评估结果
    print("\n📂 加载评估结果...")
    try:
        with open(VLLM_FILE, 'r', encoding='utf-8') as f:
            vllm_results = json.load(f)
        
        with open(OLLAMA_FILE, 'r', encoding='utf-8') as f:
            ollama_results = json.load(f)
        
        print("✅ 结果加载完成\n")
    except FileNotFoundError as e:
        print(f"❌ 错误: 找不到评估结果文件")
        print(f"   请先运行 evaluator_v2.py 进行评估")
        print(f"   缺失文件: {e.filename}")
        return
    
    # 生成报告
    print("📝 生成报告...")
    try:
        report = generate_report(vllm_results, ollama_results)
        
        # 保存报告
        with open(REPORT_FILE, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"✅ 报告已保存: {REPORT_FILE}\n")
    except Exception as e:
        print(f"❌ 报告生成失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 输出摘要
    print("="*60)
    print("报告摘要")
    print("="*60)
    print(f"\nvLLM:")
    print(f"  - Recall@5: {vllm_results['recall@5']:.1%}")
    print(f"  - MRR: {vllm_results['MRR']:.3f}")
    print(f"  - MAP: {vllm_results['MAP']:.3f}")
    print(f"  - NDCG@5: {vllm_results['NDCG@5']:.3f}")
    print(f"  - 平均延迟: {vllm_results['avg_latency']:.2f}s")
    
    print(f"\nOllama:")
    print(f"  - Recall@5: {ollama_results['recall@5']:.1%}")
    print(f"  - MRR: {ollama_results['MRR']:.3f}")
    print(f"  - MAP: {ollama_results['MAP']:.3f}")
    print(f"  - NDCG@5: {ollama_results['NDCG@5']:.3f}")
    print(f"  - 平均延迟: {ollama_results['avg_latency']:.2f}s")
    
    print(f"\n{'='*60}")
    print(f"✅ 完整报告: {REPORT_FILE}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()


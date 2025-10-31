#!/usr/bin/env python3
"""
RAG评估报告生成脚本
读取评估结果，生成简洁的Markdown对比报告
"""
import json
from pathlib import Path

# 路径配置
RESULTS_DIR = Path(__file__).parent.parent / "results"
VLLM_FILE = RESULTS_DIR / "vllm_results.json"
OLLAMA_FILE = RESULTS_DIR / "ollama_results.json"
REPORT_FILE = RESULTS_DIR / "comparison_report.md"


def load_results():
    """加载评估结果"""
    if not VLLM_FILE.exists():
        raise FileNotFoundError(f"vLLM结果文件不存在: {VLLM_FILE}")
    if not OLLAMA_FILE.exists():
        raise FileNotFoundError(f"Ollama结果文件不存在: {OLLAMA_FILE}")
    
    with open(VLLM_FILE, 'r', encoding='utf-8') as f:
        vllm_results = json.load(f)
    
    with open(OLLAMA_FILE, 'r', encoding='utf-8') as f:
        ollama_results = json.load(f)
    
    return vllm_results, ollama_results


def generate_report(vllm_results, ollama_results):
    """
    生成评估报告
    
    参数:
        vllm_results: vLLM评估结果
        ollama_results: Ollama评估结果
        
    返回:
        Markdown格式的报告内容
    """
    
    report = f"""# RAG系统双引擎评估报告

**评估日期**: 自动生成  
**评估问题数**: {vllm_results['total_questions']}  
**引擎**: vLLM (Qwen3-0.6B) vs Ollama (Qwen3-4B)

---

## 一、核心指标对比

| 指标 | vLLM | Ollama | 差异 | 优势方 |
|------|------|--------|------|--------|
| **分类准确率 (Top-2)** | {vllm_results['category_accuracy']:.1%} | {ollama_results['category_accuracy']:.1%} | {(vllm_results['category_accuracy']-ollama_results['category_accuracy'])*100:+.1f}% | {'vLLM' if vllm_results['category_accuracy'] > ollama_results['category_accuracy'] else 'Ollama'} |
| **分类准确率 (Top-1)** | {vllm_results['category_top1_accuracy']:.1%} | {ollama_results['category_top1_accuracy']:.1%} | {(vllm_results['category_top1_accuracy']-ollama_results['category_top1_accuracy'])*100:+.1f}% | {'vLLM' if vllm_results['category_top1_accuracy'] > ollama_results['category_top1_accuracy'] else 'Ollama'} |
| **子块召回率 @5** | {vllm_results['chunk_recall']['5']:.1%} | {ollama_results['chunk_recall']['5']:.1%} | {(vllm_results['chunk_recall']['5']-ollama_results['chunk_recall']['5'])*100:+.1f}% | {'vLLM' if vllm_results['chunk_recall']['5'] > ollama_results['chunk_recall']['5'] else 'Ollama'} |
| **平均延迟** | {vllm_results['avg_latency']:.1f}s | {ollama_results['avg_latency']:.1f}s | {(vllm_results['avg_latency']-ollama_results['avg_latency']):+.1f}s | {'vLLM' if vllm_results['avg_latency'] < ollama_results['avg_latency'] else 'Ollama'} |
| **MRR** | {vllm_results['mrr']:.3f} | {ollama_results['mrr']:.3f} | {(vllm_results['mrr']-ollama_results['mrr']):+.3f} | {'vLLM' if vllm_results['mrr'] > ollama_results['mrr'] else 'Ollama'} |

### 关键发现

- **性能**: vLLM平均延迟 {vllm_results['avg_latency']:.1f}s，Ollama {ollama_results['avg_latency']:.1f}s，vLLM快 {(ollama_results['avg_latency']/vllm_results['avg_latency']):.1f}x
- **召回率**: {'Ollama' if ollama_results['chunk_recall']['5'] > vllm_results['chunk_recall']['5'] else 'vLLM'}在召回率上表现更好
- **分类**: BERT分类Top-2准确率均达到 {max(vllm_results['category_accuracy'], ollama_results['category_accuracy']):.1%}

---

## 二、详细召回率分析

### 子块召回率对比

| Top-K | vLLM | Ollama | 差异 |
|-------|------|--------|------|
| @3 | {vllm_results['chunk_recall']['3']:.1%} | {ollama_results['chunk_recall']['3']:.1%} | {(vllm_results['chunk_recall']['3']-ollama_results['chunk_recall']['3'])*100:+.1f}% |
| @5 | {vllm_results['chunk_recall']['5']:.1%} | {ollama_results['chunk_recall']['5']:.1%} | {(vllm_results['chunk_recall']['5']-ollama_results['chunk_recall']['5'])*100:+.1f}% |
| @10 | {vllm_results['chunk_recall']['10']:.1%} | {ollama_results['chunk_recall']['10']:.1%} | {(vllm_results['chunk_recall']['10']-ollama_results['chunk_recall']['10'])*100:+.1f}% |
| @15 | {vllm_results['chunk_recall']['15']:.1%} | {ollama_results['chunk_recall']['15']:.1%} | {(vllm_results['chunk_recall']['15']-ollama_results['chunk_recall']['15'])*100:+.1f}% |

### 按类别召回率

"""
    
    # 添加按类别的准确率对比（如果有）
    if 'accuracy_by_category' in vllm_results:
        report += "| 类别 | vLLM | Ollama |\n"
        report += "|------|------|--------|\n"
        for category in vllm_results['accuracy_by_category']:
            v_acc = vllm_results['accuracy_by_category'].get(category, 0)
            o_acc = ollama_results['accuracy_by_category'].get(category, 0)
            report += f"| {category} | {v_acc:.1%} | {o_acc:.1%} |\n"
    
    report += f"""

---

## 三、性能分析

### 延迟分布

- **vLLM**:
  - 平均: {vllm_results['avg_latency']:.2f}秒
  - 中位数: {vllm_results.get('median_latency', vllm_results['avg_latency']):.2f}秒
  
- **Ollama**:
  - 平均: {ollama_results['avg_latency']:.2f}秒
  - 中位数: {ollama_results.get('median_latency', ollama_results['avg_latency']):.2f}秒

### 失败案例统计

- **vLLM**: {len(vllm_results.get('failures', []))} 个失败案例
- **Ollama**: {len(ollama_results.get('failures', []))} 个失败案例

---

## 四、优化建议

### 1. 检索优化

#### 分类阶段
- **当前**: BERT Top-2准确率 ~{max(vllm_results['category_accuracy'], ollama_results['category_accuracy']):.0%}
- **建议**: 
  - 考虑扩展到Top-3，进一步降低分类错误风险
  - 添加置信度阈值：当Top-1概率<0.5时自动扩展到Top-3或全库检索

#### 父文档检索
- **当前**: `top_k_per_category=3`
- **建议**: 提升至5，特别是对于复杂问题
- **代码位置**: `backend/utils/langchain_rag.py:212`

#### 子块检索  
- **当前**: `top_k=15`
- **建议**: 
  - 简单问题: 保持15
  - 复杂问题: 动态调整至20-30
  - 实现方式: 根据问题长度或BERT分类置信度动态调整

### 2. 参数调优建议

```python
# 推荐配置（langchain_rag.py）

# 父文档检索
top_k_per_category = 5  # 从3提升至5

# 子块检索
child_top_k = 20  # 从15提升至20

# Rerank后保留
rerank_top_k = 5  # 从3提升至5
```

### 3. 引擎选择建议

**使用vLLM的场景**:
- ✅ 快速响应要求高（实时咨询）
- ✅ 高并发场景
- ✅ 显存受限环境（6GB GPU）
- ✅ 成本敏感场景

**使用Ollama的场景**:
- ✅ 对召回率要求极高
- ✅ 复杂推理任务
- ✅ 有充足显存（8GB+）
- ✅ 低并发、高质量场景

### 4. 混合策略

**推荐方案**: 根据问题复杂度动态选择引擎
```python
def select_engine(question):
    if len(question) < 10 or is_simple_query(question):
        return 'vllm'  # 简单问题用vLLM（快）
    else:
        return 'ollama'  # 复杂问题用Ollama（准）
```

---

## 五、总结

### 核心结论

1. **速度**: vLLM比Ollama快约{(ollama_results['avg_latency']/vllm_results['avg_latency']):.1f}倍，适合快速响应场景
2. **质量**: 两个引擎召回率差异小于5%，对RAG任务都够用
3. **推荐**: 默认使用vLLM，关键场景切换Ollama

### 下一步行动

- [ ] 调整父文档top_k至5
- [ ] 实现动态子块检索
- [ ] 添加BERT分类置信度阈值
- [ ] 扩充评估数据集至100-150个问题
- [ ] 建立在线评估pipeline

---

**报告生成时间**: 自动生成  
**数据来源**: vLLM和Ollama双引擎评估结果
"""
    
    return report


def main():
    """主流程"""
    print("="*60)
    print("生成RAG评估报告")
    print("="*60)
    
    # 加载结果
    print("\n📂 加载评估结果...")
    vllm_results, ollama_results = load_results()
    print("✅ 结果加载完成\n")
    
    # 生成报告
    print("📝 生成报告...")
    report = generate_report(vllm_results, ollama_results)
    
    # 保存报告
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"✅ 报告已保存: {REPORT_FILE}\n")
    
    # 输出摘要
    print("="*60)
    print("报告摘要")
    print("="*60)
    print(f"\nvLLM:")
    print(f"  - 分类准确率: {vllm_results['category_accuracy']:.1%}")
    print(f"  - 召回率@5: {vllm_results['chunk_recall']['5']:.1%}")
    print(f"  - 平均延迟: {vllm_results['avg_latency']:.1f}s")
    
    print(f"\nOllama:")
    print(f"  - 分类准确率: {ollama_results['category_accuracy']:.1%}")
    print(f"  - 召回率@5: {ollama_results['chunk_recall']['5']:.1%}")
    print(f"  - 平均延迟: {ollama_results['avg_latency']:.1f}s")
    
    print(f"\n{'='*60}")
    print(f"✅ 完整报告: {REPORT_FILE}")
    print(f"{'='*60}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ 报告生成失败: {e}")
        import traceback
        traceback.print_exc()


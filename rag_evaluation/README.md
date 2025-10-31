# RAG 评估系统

本目录包含 RAG 系统的自动化评估工具和测试数据。

## 📁 目录结构

```
rag_evaluation/
├── data-json/           # 测试数据集
│   └── qa_dataset.json  # 50个标准问答对
├── results/             # 评估结果
├── scripts/             # 评估脚本
└── test_generation_eval.py  # 主评估脚本
```

## 🚀 快速使用

### 1. 准备环境

确保以下服务已启动：
- vLLM服务 (端口 8001)
- Milvus向量数据库

### 2. 运行评估

```bash
cd /root/workdir/project/rag_evaluation
python test_generation_eval.py
```

### 3. 查看结果

评估结果保存在 `results/` 目录:
- 详细结果 JSON 文件
- 包含每个问题的评分和答案

## 📊 评估指标

### BLEU (精确度导向)
- BLEU-1, BLEU-2, BLEU-3, BLEU-4
- 衡量生成答案与标准答案的n-gram重叠度

### ROUGE (召回率导向)
- ROUGE-1: 单词级重叠
- ROUGE-2: 双词组重叠
- ROUGE-L: 最长公共子序列

## 🎯 测试数据

数据集位于 `data-json/qa_dataset.json`:
- 总问题数: 50个
- 涵盖类别: 订单配送、优惠券、平台协议、商家入驻、其他
- 每个问题包含:
  - question: 问题文本
  - answer: 标准答案
  - category: 问题类别

## 📝 评估流程

1. **加载测试数据**: 从 qa_dataset.json 读取
2. **RAG检索**: 
   - BERT分类
   - 向量化
   - Milvus父子文档检索
   - CrossEncoder重排序
3. **答案生成**: 调用vLLM生成答案
4. **清理答案**: 移除`<think>`标签内容
5. **计算指标**: BLEU和ROUGE评分
6. **保存结果**: 输出到results目录

## 🔧 配置说明

在 `test_generation_eval.py` 中可配置:

```python
# vLLM配置
vllm_base_url = "http://localhost:8001/v1"
vllm_model = "Qwen3-0.6B"

# 检索配置
top_k_parent = 3  # 父文档数量
top_k_child = 15  # 子块数量
rerank_top_k = 3  # 重排序保留数量
```

## 📈 典型评估结果

```
总问题数: 50
成功评估: 50

整体指标:
- BLEU-1: 0.58
- BLEU-2: 0.45
- BLEU-4: 0.32
- ROUGE-1: 0.72
- ROUGE-L: 0.68

平均生成时间: 2.3s
```

## 💡 注意事项

1. 评估前确保vLLM服务已启动
2. 首次运行需要加载模型，需要一定时间
3. 生成答案中的`<think>`标签内容会被自动移除
4. 评估过程会显示实时进度

## 📖 更多信息

详细的评估系统说明请参考: [项目交付与历史文档](../docs/07-项目交付与历史.md)

---

**评估系统版本**: 1.0  
**更新日期**: 2025-10-31


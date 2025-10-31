#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
生成阶段评估报告生成器
"""

import json
import sys
from pathlib import Path
from datetime import datetime


def generate_markdown_report(stats_file: str, results_file: str, output_file: str):
    """
    生成Markdown格式的评估报告
    
    Args:
        stats_file: 统计数据JSON文件
        results_file: 详细结果JSON文件
        output_file: 输出Markdown文件
    """
    # 加载数据
    with open(stats_file, 'r', encoding='utf-8') as f:
        stats = json.load(f)
    
    with open(results_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    # 提取引擎和模式信息
    filename = Path(stats_file).stem
    parts = filename.split('_')
    engine = parts[1] if len(parts) > 1 else 'unknown'
    mode = parts[2] if len(parts) > 2 else 'unknown'
    
    # 开始生成报告
    report_lines = []
    
    # 标题
    report_lines.append("# RAG生成阶段评估报告")
    report_lines.append("")
    report_lines.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"**LLM引擎**: {engine.upper()}")
    report_lines.append(f"**检索模式**: {'全局检索' if mode == 'global' else 'BERT分类检索'}")
    report_lines.append(f"**评估问题数**: {stats['total_questions']}")
    report_lines.append("")
    
    # 执行摘要
    report_lines.append("## 📊 执行摘要")
    report_lines.append("")
    report_lines.append("### 整体性能")
    report_lines.append("")
    report_lines.append("| 指标类别 | 指标名称 | 分数 | 说明 |")
    report_lines.append("|---------|---------|------|------|")
    report_lines.append(f"| **BLEU** | BLEU-1 | {stats['avg_bleu-1']:.4f} | 单字匹配准确度 |")
    report_lines.append(f"| | BLEU-2 | {stats['avg_bleu-2']:.4f} | 双字匹配准确度 |")
    report_lines.append(f"| | BLEU-4 | {stats['avg_bleu-4']:.4f} | 四字匹配准确度（综合指标）|")
    report_lines.append(f"| **ROUGE** | ROUGE-1 | {stats['avg_rouge-1']:.4f} | 单字召回率 |")
    report_lines.append(f"| | ROUGE-2 | {stats['avg_rouge-2']:.4f} | 双字召回率 |")
    report_lines.append(f"| | ROUGE-L | {stats['avg_rouge-L']:.4f} | 最长公共子序列 |")
    report_lines.append(f"| **性能** | 平均延迟 | {stats['avg_latency']:.2f}s | 生成响应时间 |")
    report_lines.append("")
    
    # 指标解读
    report_lines.append("### 📈 指标解读")
    report_lines.append("")
    
    # BLEU解读
    bleu1 = stats['avg_bleu-1']
    bleu4 = stats['avg_bleu-4']
    if bleu1 > 0.5:
        bleu1_level = "优秀"
    elif bleu1 > 0.3:
        bleu1_level = "良好"
    elif bleu1 > 0.15:
        bleu1_level = "一般"
    else:
        bleu1_level = "较差"
    
    if bleu4 > 0.3:
        bleu4_level = "优秀"
    elif bleu4 > 0.15:
        bleu4_level = "良好"
    elif bleu4 > 0.05:
        bleu4_level = "一般"
    else:
        bleu4_level = "较差"
    
    report_lines.append(f"**BLEU评价**: ")
    report_lines.append(f"- BLEU-1 ({bleu1:.4f}): {bleu1_level}，表明生成文本的单字级别匹配度{'较高' if bleu1 > 0.3 else '需要改进'}")
    report_lines.append(f"- BLEU-4 ({bleu4:.4f}): {bleu4_level}，表明长句匹配能力{'较强' if bleu4 > 0.15 else '有待提升'}")
    report_lines.append("")
    
    # ROUGE解读
    rouge1 = stats['avg_rouge-1']
    rougeL = stats['avg_rouge-L']
    if rouge1 > 0.5:
        rouge1_level = "优秀"
    elif rouge1 > 0.3:
        rouge1_level = "良好"
    elif rouge1 > 0.15:
        rouge1_level = "一般"
    else:
        rouge1_level = "较差"
    
    if rougeL > 0.4:
        rougeL_level = "优秀"
    elif rougeL > 0.25:
        rougeL_level = "良好"
    elif rougeL > 0.12:
        rougeL_level = "一般"
    else:
        rougeL_level = "较差"
    
    report_lines.append(f"**ROUGE评价**: ")
    report_lines.append(f"- ROUGE-1 ({rouge1:.4f}): {rouge1_level}，表明内容召回率{'较高' if rouge1 > 0.3 else '需要改进'}")
    report_lines.append(f"- ROUGE-L ({rougeL:.4f}): {rougeL_level}，表明语义连贯性{'较好' if rougeL > 0.25 else '有待提升'}")
    report_lines.append("")
    
    # 按难度统计
    report_lines.append("## 📊 按难度分析")
    report_lines.append("")
    report_lines.append("| 难度 | 问题数 | BLEU-1 | BLEU-4 | ROUGE-1 | ROUGE-L |")
    report_lines.append("|------|--------|--------|--------|---------|---------|")
    
    for difficulty in ['简单', '中等', '困难']:
        if difficulty in stats['by_difficulty']:
            d = stats['by_difficulty'][difficulty]
            report_lines.append(
                f"| {difficulty} | {d['count']} | "
                f"{d['avg_bleu-1']:.4f} | {d['avg_bleu-4']:.4f} | "
                f"{d['avg_rouge-1']:.4f} | {d['avg_rouge-L']:.4f} |"
            )
    report_lines.append("")
    
    # 按类别统计
    report_lines.append("## 📊 按类别分析")
    report_lines.append("")
    report_lines.append("| 类别 | 问题数 | BLEU-1 | BLEU-4 | ROUGE-1 | ROUGE-L |")
    report_lines.append("|------|--------|--------|--------|---------|---------|")
    
    for category, data in stats['by_category'].items():
        report_lines.append(
            f"| {category} | {data['count']} | "
            f"{data['avg_bleu-1']:.4f} | {data['avg_bleu-4']:.4f} | "
            f"{data['avg_rouge-1']:.4f} | {data['avg_rouge-L']:.4f} |"
        )
    report_lines.append("")
    
    # 最佳案例
    report_lines.append("## ✅ 最佳生成案例 (Top 3)")
    report_lines.append("")
    
    # 按ROUGE-L排序
    sorted_results = sorted(results, key=lambda x: x['rouge']['rouge-L'], reverse=True)
    for i, result in enumerate(sorted_results[:3], 1):
        report_lines.append(f"### 案例 {i}")
        report_lines.append(f"**问题**: {result['question']}")
        report_lines.append("")
        report_lines.append(f"**参考答案**:  ")
        report_lines.append(f"{result['reference_answer']}")
        report_lines.append("")
        report_lines.append(f"**生成答案**:  ")
        report_lines.append(f"{result['generated_answer']}")
        report_lines.append("")
        report_lines.append(f"**评分**:")
        report_lines.append(f"- BLEU-1: {result['bleu']['bleu-1']:.4f}")
        report_lines.append(f"- BLEU-4: {result['bleu']['bleu-4']:.4f}")
        report_lines.append(f"- ROUGE-1: {result['rouge']['rouge-1']:.4f}")
        report_lines.append(f"- ROUGE-L: {result['rouge']['rouge-L']:.4f}")
        report_lines.append("")
    
    # 最差案例
    report_lines.append("## ⚠️ 待改进案例 (Bottom 3)")
    report_lines.append("")
    
    for i, result in enumerate(sorted_results[-3:], 1):
        report_lines.append(f"### 案例 {i}")
        report_lines.append(f"**问题**: {result['question']}")
        report_lines.append("")
        report_lines.append(f"**参考答案**:  ")
        report_lines.append(f"{result['reference_answer']}")
        report_lines.append("")
        report_lines.append(f"**生成答案**:  ")
        report_lines.append(f"{result['generated_answer']}")
        report_lines.append("")
        report_lines.append(f"**评分**:")
        report_lines.append(f"- BLEU-1: {result['bleu']['bleu-1']:.4f}")
        report_lines.append(f"- BLEU-4: {result['bleu']['bleu-4']:.4f}")
        report_lines.append(f"- ROUGE-1: {result['rouge']['rouge-1']:.4f}")
        report_lines.append(f"- ROUGE-L: {result['rouge']['rouge-L']:.4f}")
        report_lines.append("")
    
    # 优化建议
    report_lines.append("## 💡 优化建议")
    report_lines.append("")
    
    # 基于BLEU分数给建议
    if bleu4 < 0.1:
        report_lines.append("### 1. 生成质量改进")
        report_lines.append("- **问题**: BLEU-4分数较低，表明生成的长句与参考答案差异较大")
        report_lines.append("- **建议**:")
        report_lines.append("  - 优化Prompt，引导模型生成更接近参考答案的结构")
        report_lines.append("  - 增加检索文档的数量和质量")
        report_lines.append("  - 考虑使用更大的模型（如Qwen3-4B）")
        report_lines.append("")
    
    # 基于ROUGE分数给建议
    if rouge1 < 0.3:
        report_lines.append("### 2. 内容覆盖度改进")
        report_lines.append("- **问题**: ROUGE-1分数较低，表明生成内容覆盖度不足")
        report_lines.append("- **建议**:")
        report_lines.append("  - 提升检索召回率，确保关键信息被检索到")
        report_lines.append("  - 优化重排序策略，保留更多相关文档")
        report_lines.append("  - 调整生成策略，减少无关信息")
        report_lines.append("")
    
    # 基于延迟给建议
    if stats['avg_latency'] > 2.0:
        report_lines.append("### 3. 响应速度优化")
        report_lines.append(f"- **问题**: 平均延迟{stats['avg_latency']:.2f}s，超过2秒阈值")
        report_lines.append("- **建议**:")
        report_lines.append("  - 使用vLLM引擎加速推理")
        report_lines.append("  - 减少检索文档数量")
        report_lines.append("  - 优化GPU配置，提高吞吐量")
        report_lines.append("")
    
    # 基于难度表现给建议
    if '困难' in stats['by_difficulty']:
        difficult_bleu4 = stats['by_difficulty']['困难']['avg_bleu-4']
        if difficult_bleu4 < stats['avg_bleu-4'] * 0.7:
            report_lines.append("### 4. 困难问题处理")
            report_lines.append("- **问题**: 困难问题的BLEU-4分数显著低于平均水平")
            report_lines.append("- **建议**:")
            report_lines.append("  - 针对复杂问题增强检索策略")
            report_lines.append("  - 使用全局检索模式提升召回率")
            report_lines.append("  - 增加思维链(Chain-of-Thought)提示")
            report_lines.append("")
    
    # 总结
    report_lines.append("## 📝 总结")
    report_lines.append("")
    
    overall_score = (bleu1 + bleu4 + rouge1 + rougeL) / 4
    if overall_score > 0.35:
        overall_level = "优秀"
        emoji = "🎉"
    elif overall_score > 0.20:
        overall_level = "良好"
        emoji = "👍"
    elif overall_score > 0.10:
        overall_level = "一般"
        emoji = "📊"
    else:
        overall_level = "需要改进"
        emoji = "⚠️"
    
    report_lines.append(f"{emoji} **总体评价**: {overall_level} (综合得分: {overall_score:.4f})")
    report_lines.append("")
    report_lines.append(f"本次评估共测试 {stats['total_questions']} 个问题，")
    report_lines.append(f"BLEU-1平均分 {bleu1:.4f}，ROUGE-L平均分 {rougeL:.4f}。")
    report_lines.append(f"平均响应时间 {stats['avg_latency']:.2f}秒。")
    report_lines.append("")
    
    # 写入文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    print(f"✅ 报告已生成: {output_file}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='生成RAG生成阶段评估报告')
    parser.add_argument('--stats', required=True, help='统计数据JSON文件')
    parser.add_argument('--results', required=True, help='详细结果JSON文件')
    parser.add_argument('--output', required=True, help='输出Markdown文件')
    
    args = parser.parse_args()
    
    generate_markdown_report(args.stats, args.results, args.output)


if __name__ == "__main__":
    main()



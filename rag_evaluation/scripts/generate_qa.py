#!/usr/bin/env python3
"""
RAG评估数据集生成脚本
使用硅基流动API (Qwen3-Next-80B-A3B-Instruct) 生成60个问答对
"""
import os
import sys
import json
import requests
import time
from pathlib import Path
from tqdm import tqdm

# API配置
API_KEY = "sk-xmakmuxbrcfafojjwdgoxplqkqzrikbaizhlmhirlpylanmx"
BASE_URL = "https://api.siliconflow.cn/v1/chat/completions"
MODEL = "Qwen/Qwen3-Next-80B-A3B-Instruct"

# 路径配置
MDS_DIR = Path("/root/workdir/mds")
OUTPUT_FILE = Path(__file__).parent.parent / "data" / "qa_dataset.json"

# 5个类别
CATEGORIES = ["交易活动", "协议专区", "市场管理", "招商入住", "营销活动"]


def call_siliconflow_api(messages, temperature=0.7, max_tokens=2000):
    """
    调用硅基流动API
    
    参数:
        messages: 消息列表
        temperature: 温度参数
        max_tokens: 最大token数
        
    返回:
        API响应的content字符串
    """
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": MODEL,
        "messages": messages,
        "enable_thinking": False,  # 关键：关闭思考模式
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    
    try:
        response = requests.post(
            BASE_URL,
            json=payload,
            headers=headers,
            timeout=120
        )
        response.raise_for_status()
        
        result = response.json()
        content = result['choices'][0]['message']['content']
        return content
        
    except requests.exceptions.RequestException as e:
        print(f"API调用失败: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"响应内容: {e.response.text}")
        return None


def load_documents():
    """
    加载所有markdown文档
    
    返回:
        {category: [(doc_name, content), ...], ...}
    """
    print("📚 加载markdown文档...")
    docs_by_category = {cat: [] for cat in CATEGORIES}
    
    for category in CATEGORIES:
        category_path = MDS_DIR / category
        if not category_path.exists():
            print(f"⚠️  类别文件夹不存在: {category_path}")
            continue
        
        md_files = list(category_path.glob("*.md"))
        for md_file in md_files:
            try:
                with open(md_file, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                if content:
                    docs_by_category[category].append((md_file.name, content))
            except Exception as e:
                print(f"❌ 读取文件失败 {md_file}: {e}")
        
        print(f"  ✅ {category}: {len(docs_by_category[category])} 个文件")
    
    total = sum(len(docs) for docs in docs_by_category.values())
    print(f"✅ 共加载 {total} 个文档\n")
    
    return docs_by_category


def generate_qa_for_doc(doc_name, doc_content, category, num_questions=3):
    """
    为单个文档生成问答对
    
    参数:
        doc_name: 文档名
        doc_content: 文档内容
        category: 类别
        num_questions: 生成问题数量
        
    返回:
        问答对列表
    """
    # 截取前4000字符（避免超出token限制）
    content_preview = doc_content[:4000]
    
    prompt = f"""你是外卖平台规则专家。请基于以下文档生成{num_questions}个高质量评估问答对。

【文档信息】
类别: {category}
文档名: {doc_name}

【文档内容】
{content_preview}

【生成要求】
1. 问题必须真实、具体，模拟用户咨询场景
2. 答案必须完全基于文档内容，包含明确的条款引用
3. 覆盖不同难度：简单、中等、困难各1个
4. 标注正确答案所在的具体条款

【输出格式】
严格按照以下JSON数组格式输出，不要有任何其他文字：
[
  {{
    "question": "具体问题内容？",
    "answer": "根据《{doc_name}》第X条，详细答案内容...",
    "evidence_clause": "第X条" 或 "第X条第(Y)款",
    "difficulty": "简单" 或 "中等" 或 "困难",
    "category": "{category}",
    "source_doc": "{doc_name}"
  }},
  ...
]

请确保输出的是合法的JSON数组。"""

    messages = [
        {"role": "system", "content": "你是专业的RAG评估数据标注专家，擅长生成高质量问答对。"},
        {"role": "user", "content": prompt}
    ]
    
    # 调用API
    response = call_siliconflow_api(messages, temperature=0.7, max_tokens=2000)
    
    if not response:
        return []
    
    # 解析JSON
    try:
        # 尝试提取JSON数组（处理可能的额外文字）
        import re
        json_match = re.search(r'\[.*\]', response, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            qa_pairs = json.loads(json_str)
            
            # 验证并补充字段
            validated_pairs = []
            for qa in qa_pairs:
                if 'question' in qa and 'answer' in qa:
                    # 确保所有必需字段存在
                    qa.setdefault('evidence_clause', '未标注')
                    qa.setdefault('difficulty', '中等')
                    qa.setdefault('category', category)
                    qa.setdefault('source_doc', doc_name)
                    validated_pairs.append(qa)
            
            return validated_pairs
        else:
            print(f"  ⚠️ 无法提取JSON: {response[:200]}")
            return []
            
    except json.JSONDecodeError as e:
        print(f"  ❌ JSON解析失败: {e}")
        print(f"  响应内容: {response[:500]}")
        return []


def generate_dataset():
    """
    生成完整的评估数据集
    
    策略:
        - 每个类别生成12个问题 (5类 × 12 = 60个)
        - 均匀分配到各个文档
    """
    print("=" * 60)
    print("开始生成RAG评估数据集")
    print("=" * 60)
    
    # 加载文档
    docs_by_category = load_documents()
    
    # 计算每个类别需要生成的问题数
    target_per_category = 12
    
    all_qa_pairs = []
    
    for category in CATEGORIES:
        docs = docs_by_category[category]
        if not docs:
            print(f"⚠️  {category}: 无文档，跳过")
            continue
        
        print(f"\n{'='*60}")
        print(f"处理类别: {category}")
        print(f"{'='*60}")
        
        # 计算每个文档生成多少问题
        num_docs = len(docs)
        questions_per_doc = max(1, target_per_category // num_docs)
        
        # 选择前几个文档（确保覆盖重要文档）
        selected_docs = docs[:min(num_docs, target_per_category // questions_per_doc + 1)]
        
        category_qa = []
        
        for doc_name, doc_content in tqdm(selected_docs, desc=f"{category}"):
            qa_pairs = generate_qa_for_doc(
                doc_name, 
                doc_content, 
                category,
                num_questions=questions_per_doc
            )
            
            if qa_pairs:
                category_qa.extend(qa_pairs)
                print(f"  ✅ {doc_name}: 生成 {len(qa_pairs)} 个问答对")
            else:
                print(f"  ❌ {doc_name}: 生成失败")
            
            # 控制速率（避免API限流）
            time.sleep(1)
            
            # 如果已经达到目标数量，停止
            if len(category_qa) >= target_per_category:
                category_qa = category_qa[:target_per_category]
                break
        
        all_qa_pairs.extend(category_qa)
        print(f"\n✅ {category}: 共生成 {len(category_qa)} 个问答对")
    
    # 添加唯一ID
    for i, qa in enumerate(all_qa_pairs):
        qa['id'] = f"qa_{i+1:03d}"
    
    # 保存结果
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_qa_pairs, f, ensure_ascii=False, indent=2)
    
    # 统计
    print("\n" + "=" * 60)
    print("数据集生成完成！")
    print("=" * 60)
    print(f"总问答对数: {len(all_qa_pairs)}")
    print(f"输出文件: {OUTPUT_FILE}")
    
    # 按类别统计
    print("\n类别分布:")
    for category in CATEGORIES:
        count = sum(1 for qa in all_qa_pairs if qa['category'] == category)
        print(f"  {category}: {count} 个")
    
    # 按难度统计
    print("\n难度分布:")
    for difficulty in ['简单', '中等', '困难']:
        count = sum(1 for qa in all_qa_pairs if qa['difficulty'] == difficulty)
        print(f"  {difficulty}: {count} 个")
    
    print("\n" + "=" * 60)
    
    return all_qa_pairs


if __name__ == "__main__":
    try:
        dataset = generate_dataset()
        print("\n✅ 全部完成！")
        
        # 显示前3个示例
        print("\n示例问答对:")
        print("-" * 60)
        for qa in dataset[:3]:
            print(f"\n问题: {qa['question']}")
            print(f"类别: {qa['category']} | 难度: {qa['difficulty']}")
            print(f"答案: {qa['answer'][:100]}...")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断")
    except Exception as e:
        print(f"\n\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


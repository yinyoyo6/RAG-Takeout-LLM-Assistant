"""
BERT文本分类器
使用微调后的BERT模型进行5分类
支持返回Top-K类别（用于多类别检索策略）
"""
import os
import sys
import torch
from transformers import BertTokenizer, BertForSequenceClassification

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CATEGORIES


# 微调后的BERT模型路径
FINETUNED_MODEL_PATH = "/root/workdir/models-finetune/bert-classifier-5class/final_model"


class BERTClassifier:
    """BERT文本分类器（使用微调后的模型）"""
    
    def __init__(self, use_finetuned=True):
        """
        初始化分类器
        
        参数:
            use_finetuned: 是否使用微调后的模型（默认True）
        
        说明：
            - 优先使用微调后的BERT模型（准确率78.9%）
            - 如果模型加载失败，会降级到规则匹配方式
        """
        self.use_finetuned = use_finetuned and os.path.exists(FINETUNED_MODEL_PATH)
        
        if self.use_finetuned:
            try:
                print("🔄 加载微调后的BERT分类器...")
                
                # 加载Tokenizer
                self.tokenizer = BertTokenizer.from_pretrained(FINETUNED_MODEL_PATH)
                
                # 加载微调后的模型
                self.model = BertForSequenceClassification.from_pretrained(FINETUNED_MODEL_PATH)
                self.model.eval()
                
                # 设置设备（GPU优先）
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                self.model.to(self.device)
                
                # 类别映射
                self.id2label = self.model.config.id2label
                self.label2id = self.model.config.label2id
                
                device_name = "GPU" if torch.cuda.is_available() else "CPU"
                print(f"✅ BERT分类器初始化完成（微调模型，设备: {device_name}）")
                
            except Exception as e:
                print(f"⚠️ 微调模型加载失败: {e}")
                print("⚠️ 降级使用规则匹配方式")
                self.use_finetuned = False
                self._init_rule_based()
        else:
            print(f"⚠️ 微调模型不存在: {FINETUNED_MODEL_PATH}")
            print("⚠️ 使用规则匹配方式")
            self._init_rule_based()
    
    def _init_rule_based(self):
        """初始化规则匹配方式（降级方案）"""
        self.category_keywords = {
            "交易活动": [
                "配送", "订单", "退款", "交易", "发货", "送餐", "配送员",
                "取消订单", "退餐", "评价", "纠纷", "争议", "维权",
                "食品安全", "投诉", "举报", "违法", "处置", "自查"
            ],
            "协议专区": [
                "隐私", "协议", "条款", "服务条款", "用户协议", "隐私政策",
                "商家协议", "环保", "承诺", "授权", "使用协议"
            ],
            "市场管理": [
                "违规", "处罚", "评价", "管理", "卖家", "买家", "信息发布",
                "直播", "抽奖", "盲盒", "粉丝群", "自配送", "监管"
            ],
            "招商入住": [
                "入驻", "招商", "审查", "资质", "登记", "餐饮服务",
                "提供者", "入网", "商户", "加盟", "申请"
            ],
            "营销活动": [
                "红包", "优惠券", "代金券", "活动", "营销", "促销",
                "品牌", "授权", "使用规则", "首单", "新用户", "折扣"
            ]
        }
        print("✅ BERT分类器初始化完成（规则匹配）")
    
    def classify(self, text: str) -> str:
        """
        对文本进行分类（返回top-1类别）
        
        参数：
            text: 输入文本
            
        返回：
            类别名称（5类之一）
        """
        if self.use_finetuned:
            return self._classify_bert(text)
        else:
            return self._classify_rules(text)
    
    def classify_top_k(self, text: str, top_k: int = 2) -> list:
        """
        对文本进行分类，返回Top-K类别及其概率
        
        参数：
            text: 输入文本
            top_k: 返回前k个类别（默认2）
            
        返回：
            [(类别名称, 概率), ...] 列表，按概率降序
            例如: [("协议专区", 0.65), ("交易活动", 0.25)]
        
        说明：
            这个方法用于支持多类别检索策略
            在概率最高的k个类别中都进行文档检索，避免分类错误导致漏检
        """
        if self.use_finetuned:
            return self._classify_bert_top_k(text, top_k)
        else:
            return self._classify_rules_top_k(text, top_k)
    
    def classify_with_confidence(self, text: str) -> tuple:
        """
        对文本进行分类，并返回置信度
        
        参数：
            text: 输入文本
            
        返回：
            (类别名称, 置信度分数)
        """
        top_results = self.classify_top_k(text, top_k=1)
        if top_results:
            return top_results[0]  # (category, confidence)
        else:
            return ("交易活动", 0.5)  # 默认值
    
    # ========== BERT模型推理方法 ==========
    
    def _classify_bert(self, text: str) -> str:
        """使用微调后的BERT模型进行分类"""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        predicted_class = outputs.logits.argmax(dim=-1).item()
        return self.id2label.get(predicted_class, self.id2label.get(str(predicted_class), "交易活动"))
    
    def _classify_bert_top_k(self, text: str, top_k: int = 2) -> list:
        """使用BERT模型返回Top-K类别及概率"""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # 计算概率分布
        probs = torch.softmax(outputs.logits, dim=-1)[0]
        
        # 获取top-k
        top_k = min(top_k, len(probs))  # 确保k不超过类别数
        top_probs, top_indices = torch.topk(probs, top_k)
        
        # 构建结果列表
        results = []
        for prob, idx in zip(top_probs, top_indices):
            label = self.id2label.get(idx.item(), self.id2label.get(str(idx.item()), "交易活动"))
            results.append((label, prob.item()))
        
        return results
    
    # ========== 规则匹配方法（降级方案）==========
    
    def _classify_rules(self, text: str) -> str:
        """使用规则匹配进行分类"""
        scores = {category: 0 for category in CATEGORIES}
        text_lower = text.lower()
        
        for category, keywords in self.category_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    scores[category] += 1
        
        max_score = max(scores.values())
        if max_score == 0:
            return "交易活动"
        
        for category, score in scores.items():
            if score == max_score:
                return category
        
        return "交易活动"
    
    def _classify_rules_top_k(self, text: str, top_k: int = 2) -> list:
        """使用规则匹配返回Top-K类别及概率"""
        scores = {category: 0 for category in CATEGORIES}
        text_lower = text.lower()
        
        for category, keywords in self.category_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    scores[category] += 1
        
        total_matches = sum(scores.values())
        
        # 如果没有匹配，返回默认值
        if total_matches == 0:
            return [("交易活动", 0.5)]
        
        # 计算概率并排序
        results = []
        for category, score in scores.items():
            if score > 0:
                prob = score / total_matches
                results.append((category, prob))
        
        # 按概率降序排序
        results.sort(key=lambda x: -x[1])
        
        # 返回top-k
        return results[:top_k]


# ========== 全局单例 ==========

_classifier_instance = None


def get_classifier():
    """
    获取分类器单例实例
    
    返回：
        BERTClassifier实例
    """
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = BERTClassifier(use_finetuned=True)
    return _classifier_instance


def classify_by_rules(text: str) -> str:
    """
    便捷函数：对文本进行分类
    
    参数：
        text: 输入文本
        
    返回：
        类别名称
    """
    classifier = get_classifier()
    return classifier.classify(text)


# ========== 测试代码 ==========

if __name__ == "__main__":
    print("=" * 80)
    print("测试BERT分类器（微调模型 + Top-K策略）")
    print("=" * 80)
    
    # 初始化分类器
    classifier = get_classifier()
    
    # 测试用例
    test_cases = [
        "外卖优惠券怎么使用？",
        "如何取消订单？",
        "配送员违规怎么投诉？",
        "商家入驻需要什么资质？",
        "用户隐私政策是什么？",
        "平台对卖家的处罚规则",
        "红包使用规则",
        "配送时间一般多久？"
    ]
    
    print("\n📊 Top-1分类测试：")
    print("-" * 80)
    for text in test_cases:
        category = classifier.classify(text)
        print(f"文本: {text}")
        print(f"  → 类别: {category}")
    
    print("\n" + "=" * 80)
    print("📊 Top-2分类测试（用于多类别检索）：")
    print("-" * 80)
    for text in test_cases:
        top_2 = classifier.classify_top_k(text, top_k=2)
        print(f"\n文本: {text}")
        for i, (category, prob) in enumerate(top_2, 1):
            bar = "█" * int(prob * 30)
            print(f"  {i}. {category:8s} {prob:6.2%} {bar}")
    
    print("\n" + "=" * 80)
    print("✅ 测试完成")
    print("=" * 80)

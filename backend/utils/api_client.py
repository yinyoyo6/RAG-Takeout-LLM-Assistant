"""
硅基流动API客户端（预留接口）
用于调用硅基流动的在线大模型API
支持：Qwen2.5、DeepSeek、GLM-4等模型
"""
import requests
import json
import os
import sys

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SILICONFLOW_API_KEY, SILICONFLOW_BASE_URL


class SiliconFlowClient:
    """硅基流动API客户端（预留接口）"""
    
    def __init__(self, api_key: str = None):
        """
        初始化硅基流动API客户端
        
        参数：
            api_key: API密钥（如果不提供，从配置文件读取）
        
        说明：
            硅基流动提供多种开源大模型的在线API服务
            价格便宜，适合作为Ollama的补充
        """
        # 使用传入的API key，如果没有则从配置文件读取
        self.api_key = api_key or SILICONFLOW_API_KEY
        self.base_url = SILICONFLOW_BASE_URL
        
        # 检查API key是否有效
        if not self.api_key or self.api_key == "your_api_key_here":
            print("⚠️  警告: 硅基流动API key未设置，请在config.py中配置")
        else:
            print("✅ 硅基流动API客户端初始化完成")
    
    def chat_completions(self, 
                        messages: list, 
                        model: str = "Qwen/Qwen2.5-7B-Instruct", 
                        stream: bool = True,
                        temperature: float = 0.7,
                        max_tokens: int = 2048) -> requests.Response:
        """
        调用硅基流动Chat Completions API
        
        参数：
            messages: 对话消息列表
                格式：[
                    {"role": "system", "content": "系统提示"},
                    {"role": "user", "content": "用户问题"}
                ]
            model: 模型名称（默认：Qwen2.5-7B-Instruct）
                支持的模型：
                - Qwen/Qwen2.5-7B-Instruct（通义千问2.5-7B）
                - Qwen/Qwen2.5-14B-Instruct（通义千问2.5-14B）
                - deepseek-ai/DeepSeek-V3（DeepSeek-V3）
                - THUDM/glm-4-flash（智谱GLM-4-Flash）
            stream: 是否流式返回（默认True）
            temperature: 温度参数（0-1，默认0.7）
            max_tokens: 最大生成token数（默认2048）
            
        返回：
            requests.Response对象
            - 如果stream=True，需要迭代response.iter_lines()获取流式结果
            - 如果stream=False，直接response.json()获取完整结果
        
        示例用法（流式）：
            response = client.chat_completions(
                messages=[{"role": "user", "content": "你好"}],
                stream=True
            )
            for line in response.iter_lines():
                if line:
                    print(line.decode('utf-8'))
        
        示例用法（非流式）：
            response = client.chat_completions(
                messages=[{"role": "user", "content": "你好"}],
                stream=False
            )
            result = response.json()
            print(result['choices'][0]['message']['content'])
        """
        # 构建请求头
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        # 构建请求体
        payload = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        try:
            # 发送POST请求
            response = requests.post(
                self.base_url,
                json=payload,
                headers=headers,
                stream=stream,  # 如果stream=True，返回流式响应
                timeout=60  # 60秒超时
            )
            
            # 检查HTTP状态码
            response.raise_for_status()
            
            return response
            
        except requests.exceptions.HTTPError as e:
            # HTTP错误（4xx, 5xx）
            print(f"❌ HTTP错误: {e}")
            print(f"响应内容: {e.response.text}")
            raise
        except requests.exceptions.Timeout:
            # 超时错误
            print("❌ 请求超时")
            raise
        except requests.exceptions.RequestException as e:
            # 其他请求错误
            print(f"❌ 请求失败: {e}")
            raise
    
    def chat_stream_generator(self, messages: list, model: str = "Qwen/Qwen2.5-7B-Instruct"):
        """
        便捷方法：返回流式生成器
        
        参数：
            messages: 对话消息列表
            model: 模型名称
            
        返回：
            生成器，逐个yield生成的文本块
        
        说明：
            封装了流式响应的解析逻辑，使用更方便
        
        示例用法：
            for chunk in client.chat_stream_generator(messages):
                print(chunk, end='', flush=True)
        """
        # 调用API
        response = self.chat_completions(messages=messages, model=model, stream=True)
        
        # 迭代响应行
        for line in response.iter_lines():
            if not line:
                continue
            
            # 解码字节流
            line_str = line.decode('utf-8')
            
            # 跳过注释行和空行
            if not line_str.startswith('data: '):
                continue
            
            # 去掉"data: "前缀
            data_str = line_str[6:]
            
            # 检查是否结束
            if data_str.strip() == '[DONE]':
                break
            
            try:
                # 解析JSON
                data = json.loads(data_str)
                
                # 提取生成的文本
                if 'choices' in data and len(data['choices']) > 0:
                    delta = data['choices'][0].get('delta', {})
                    content = delta.get('content', '')
                    
                    if content:
                        yield content
                        
            except json.JSONDecodeError:
                # 跳过解析失败的行
                continue


# 测试代码
if __name__ == "__main__":
    print("=" * 60)
    print("测试硅基流动API客户端")
    print("=" * 60)
    
    # 初始化客户端
    client = SiliconFlowClient()
    
    # 检查API key是否配置
    if client.api_key == "your_api_key_here":
        print("\n⚠️  API key未配置，跳过测试")
        print("如需测试，请在config.py中设置SILICONFLOW_API_KEY")
    else:
        # 测试对话
        print("\n测试流式对话:")
        print("-" * 60)
        
        messages = [
            {"role": "system", "content": "你是一个有帮助的助手。"},
            {"role": "user", "content": "介绍一下外卖平台的优惠券规则"}
        ]
        
        print("问题: 介绍一下外卖平台的优惠券规则\n")
        print("AI回复: ", end="", flush=True)
        
        try:
            for chunk in client.chat_stream_generator(messages):
                print(chunk, end="", flush=True)
            print("\n")
            print("✅ 测试成功！")
        except Exception as e:
            print(f"\n❌ 测试失败: {e}")


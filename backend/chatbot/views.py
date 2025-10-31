"""
Chatbot API视图
实现所有API接口（逐行注释）
"""
from django.http import StreamingHttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
import json
import sys
import os

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.langchain_rag import get_rag_chatbot
from utils.bert_classifier import get_classifier
from pymilvus import connections


# ================================
# 全局初始化RAG实例（支持双引擎：Ollama和vLLM）
# ================================
print("🔄 正在初始化RAG聊天机器人...")
rag_bots = {}  # 存储不同引擎的实例

# 初始化Ollama引擎（默认）
try:
    print("  - 初始化Ollama引擎...")
    rag_bots['ollama'] = get_rag_chatbot(llm_engine='ollama')
    print("✅ Ollama引擎初始化成功")
except Exception as e:
    import logging
    logging.error(f"❌ Ollama引擎初始化失败: {e}")
    rag_bots['ollama'] = None

# 初始化vLLM引擎（可选）
try:
    print("  - 初始化vLLM引擎...")
    rag_bots['vllm'] = get_rag_chatbot(llm_engine='vllm')
    print("✅ vLLM引擎初始化成功")
except Exception as e:
    import logging
    logging.error(f"⚠️  vLLM引擎初始化失败（可选）: {e}")
    rag_bots['vllm'] = None

print(f"✅ RAG聊天机器人初始化完成，可用引擎: {[k for k, v in rag_bots.items() if v is not None]}")


@csrf_exempt  # 必须加上，否则Django拒绝所有非GET请求
def chat(request):
    """
    POST /api/chat
    流式对话接口（支持双引擎）
    
    请求体：{
        "message": "用户问题",
        "engine": "ollama"  // 可选，默认"ollama"，可选值："ollama"或"vllm"
    }
    响应：流式返回AI回答（text/plain格式）
    
    说明：
        这是核心对话接口，使用Server-Sent Events流式返回
        支持选择不同的LLM引擎（Ollama或vLLM）
        前端可以逐字显示AI回复，提升用户体验
    """
    # 1. 检查请求方法
    if request.method != 'POST':
        return JsonResponse({'error': 'Method not allowed'}, status=405)
    
    try:
        # 2. 解析请求体（JSON格式）
        data = json.loads(request.body)
        user_message = data.get('message', '').strip()
        llm_engine = data.get('engine', 'ollama').lower()  # 获取引擎参数，默认ollama
        use_global_search = data.get('use_global_search', False)  # 获取检索模式参数，默认False（BERT检索）
        
        # 3. 验证消息不为空
        if not user_message:
            return JsonResponse({'error': '消息不能为空'}, status=400)
        
        # 4. 验证引擎参数
        if llm_engine not in ['ollama', 'vllm']:
            return JsonResponse({'error': f'无效的引擎: {llm_engine}，仅支持ollama或vllm'}, status=400)
        
        # 5. 获取对应引擎的RAG实例
        rag_bot = rag_bots.get(llm_engine)
        if rag_bot is None:
            return JsonResponse({
                'error': f'{llm_engine.upper()}引擎未初始化或初始化失败'
            }, status=503)
        
        # 6. 定义流式生成器
        # 这是关键：使用生成器yield逐字返回AI回复
        def generate():
            """
            生成器函数：逐字返回AI回复
            
            说明：
                通过yield关键字，每次产生一小块文本
                Django的StreamingHttpResponse会自动将这些块发送给前端
            """
            try:
                # 调用RAG chatbot的流式对话接口
                # chat_stream()返回一个生成器，逐字yield文本
                # 传递use_global_search参数选择检索模式
                for chunk in rag_bot.chat_stream(user_message, use_global_search=use_global_search):
                    yield chunk  # 将每个文本块发送给前端
                    
            except Exception as e:
                # 如果生成过程中出错，也流式返回错误信息
                yield f"\n\n[错误] {str(e)}"
        
        # 7. 返回流式响应
        # StreamingHttpResponse：Django的流式HTTP响应类
        # content_type='text/plain'：纯文本格式（前端逐字接收）
        return StreamingHttpResponse(
            generate(),
            content_type='text/plain; charset=utf-8'
        )
    
    except json.JSONDecodeError:
        # JSON解析失败
        return JsonResponse({'error': '无效的JSON格式'}, status=400)
    
    except Exception as e:
        # 其他未预期的错误
        return JsonResponse({'error': f'服务器错误: {str(e)}'}, status=500)


@csrf_exempt
def classify(request):
    """
    POST /api/classify
    文本分类测试接口
    
    请求体：{"text": "测试文本"}
    响应：{"category": "交易活动", "confidence": 0.95}
    
    说明：
        用于测试BERT分类器的效果
        可以查看某个文本会被分类到哪个类别
    """
    # 1. 检查请求方法
    if request.method != 'POST':
        return JsonResponse({'error': 'Method not allowed'}, status=405)
    
    try:
        # 2. 解析请求体
        data = json.loads(request.body)
        text = data.get('text', '').strip()
        
        # 3. 验证文本不为空
        if not text:
            return JsonResponse({'error': '文本不能为空'}, status=400)
        
        # 4. 调用分类器
        classifier = get_classifier()
        category, confidence = classifier.classify_with_confidence(text)
        
        # 5. 返回分类结果
        return JsonResponse({
            'category': category,
            'confidence': confidence,
            'text': text[:100]  # 返回前100个字符作为确认
        })
    
    except json.JSONDecodeError:
        return JsonResponse({'error': '无效的JSON格式'}, status=400)
    
    except Exception as e:
        return JsonResponse({'error': f'分类失败: {str(e)}'}, status=500)


def health(request):
    """
    GET /api/health
    健康检查接口（支持双引擎）
    
    响应：{
        "status": "ok",
        "engines": {
            "ollama": "ready",
            "vllm": "ready"
        },
        "milvus": "connected"
    }
    
    说明：
        检查系统各组件的运行状态
        可用于监控和调试
    """
    # 初始化状态字典
    status = {
        "status": "ok",
        "engines": {},
        "milvus": "unknown"
    }
    
    # 1. 检查RAG引擎实例
    for engine_name, rag_bot in rag_bots.items():
        if rag_bot is not None:
            try:
                if rag_bot.llm:
                    status["engines"][engine_name] = "ready"
                else:
                    status["engines"][engine_name] = "no_llm"
            except Exception as e:
                status["engines"][engine_name] = f"error: {str(e)}"
                status["status"] = "degraded"
        else:
            status["engines"][engine_name] = "not_initialized"
            if engine_name == "ollama":  # Ollama是必需的
                status["status"] = "degraded"
    
    # 2. 检查Milvus连接
    try:
        # 尝试列出集合（验证连接）
        from pymilvus import utility
        collections = utility.list_collections()
        status["milvus"] = "connected"
        status["milvus_collections"] = len(collections)
    except Exception as e:
        status["milvus"] = f"error: {str(e)}"
        status["status"] = "degraded"
    
    # 返回状态
    return JsonResponse(status)


@csrf_exempt
def reset(request):
    """
    POST /api/reset
    重置会话记忆（支持双引擎）
    
    请求体：{"engine": "ollama"}  // 可选，默认"ollama"
    响应：{"status": "session_reset", "engine": "ollama"}
    
    说明：
        清空指定引擎的对话历史，开始新的会话
        当用户想换个话题或重新开始时调用
    """
    # 1. 检查请求方法
    if request.method != 'POST':
        return JsonResponse({'error': 'Method not allowed'}, status=405)
    
    try:
        # 2. 解析请求体
        data = json.loads(request.body) if request.body else {}
        llm_engine = data.get('engine', 'ollama').lower()
        
        # 3. 验证引擎参数
        if llm_engine not in ['ollama', 'vllm']:
            return JsonResponse({'error': f'无效的引擎: {llm_engine}'}, status=400)
        
        # 4. 获取对应引擎的RAG实例
        rag_bot = rag_bots.get(llm_engine)
        if rag_bot is None:
            return JsonResponse({
                'error': f'{llm_engine.upper()}引擎未初始化'
            }, status=503)
        
        # 5. 重置记忆
        rag_bot.reset_memory()
        
        # 6. 返回成功响应
        return JsonResponse({
            'status': 'session_reset',
            'engine': llm_engine,
            'message': f'{llm_engine.upper()}引擎对话记忆已清空'
        })
    
    except json.JSONDecodeError:
        return JsonResponse({'error': '无效的JSON格式'}, status=400)
    except Exception as e:
        return JsonResponse({'error': f'重置失败: {str(e)}'}, status=500)


def index(request):
    """
    GET /api/
    API根路径
    
    响应：API信息和使用说明
    """
    return JsonResponse({
        'name': '外卖RAG咨询助手API',
        'version': '1.0.0',
        'endpoints': {
            '/api/chat': 'POST - 对话接口（流式）',
            '/api/classify': 'POST - 文本分类测试',
            '/api/health': 'GET - 健康检查',
            '/api/reset': 'POST - 重置会话'
        },
        'description': '基于LangChain和Milvus的RAG外卖咨询助手',
        'features': [
            'BERT 5分类',
            '父子文档检索',
            'CrossEncoder Rerank',
            '4轮对话记忆',
            '流式响应'
        ]
    })


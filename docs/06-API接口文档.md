# 外卖RAG咨询助手 - API接口文档

## 目录

1. [接口概述](#1-接口概述)
2. [流式对话接口](#2-流式对话接口)
3. [文本分类接口](#3-文本分类接口)
4. [健康检查接口](#4-健康检查接口)
5. [重置会话接口](#5-重置会话接口)
6. [错误码说明](#6-错误码说明)
7. [使用示例](#7-使用示例)

---

## 1. 接口概述

### 1.1 基础信息

| 项目 | 值 |
|------|-----|
| 协议 | HTTP/1.1 |
| 基础URL | `http://localhost:8888/api` |
| 内容类型 | `application/json` |
| 字符编码 | UTF-8 |
| 认证方式 | 无需认证（内部系统） |

### 1.2 接口列表

| 接口 | 方法 | 路径 | 功能 |
|------|------|------|------|
| 流式对话 | POST | `/api/chat` | RAG对话生成 |
| 文本分类 | POST | `/api/classify` | BERT文本分类 |
| 健康检查 | GET | `/api/health` | 系统状态检查 |
| 重置会话 | POST | `/api/reset` | 清空对话记忆 |

### 1.3 通用响应格式

**成功响应**:
```json
{
  "status": "success",
  "data": {...}
}
```

**错误响应**:
```json
{
  "error": "错误描述",
  "code": 错误码
}
```

---

## 2. 流式对话接口

### 2.1 接口信息

| 项目 | 值 |
|------|-----|
| 接口名称 | 流式对话接口 |
| 请求方法 | POST |
| 请求路径 | `/api/chat` |
| 响应类型 | Stream (text/plain) |
| 功能描述 | RAG检索增强生成，流式返回AI答案，支持双引擎和双检索模式 |

### 2.2 请求参数

**Content-Type**: `application/json`

**Body参数**:

| 参数名 | 类型 | 必填 | 说明 | 示例 |
|--------|------|------|------|------|
| message | string | 是 | 用户问题 | "外卖优惠券怎么使用？" |
| engine | string | 否 | LLM引擎选择，默认"ollama" | "vllm" 或 "ollama" |
| use_global_search | boolean | 否 | 检索模式，默认false（BERT检索） | true（全局检索）或 false |

**请求示例**:
```json
{
  "message": "外卖优惠券怎么使用？",
  "engine": "vllm",
  "use_global_search": false
}
```

### 2.3 响应说明

**响应类型**: `text/plain; charset=utf-8`

**流式返回**: 使用Server-Sent Events (SSE)风格的流式响应

**响应示例**:
```text
<think>
好的，用户问的是"外卖优惠券怎么使用？"，我需要根据提供的规则文档来回答...
</think>

根据美团外卖代金券使用规则，优惠券的使用需满足以下条件：

1. **支付方式**：仅限线上支付使用（参考1第四条C1）；
2. **使用范围**：仅限在发放该代金券的店铺内使用（参考1第四条C2）；
3. **使用条件**：需满足代金券上标注的使用规则（如金额、品类、有效期等限制）（参考1第四条C3）；
4. **单券使用**：每张代金券仅限使用一次，不可拆分、叠加或与其他优惠券同时使用（参考2第八条、参考3第三条）；
5. **订单类型**：不支持到店自取订单使用（参考3第三条）。

**注意**：若代金券有特殊限制（如满额门槛），需在下单时满足对应条件。违规使用（如拆分使用、重复使用）可能导致订单失效或需补足差价（参考2第九条）。
```

**流的组成**:
1. `<think>` 标签：AI的思考过程（可选，可在前端过滤）
2. 正文内容：逐字返回的答案
3. 参考引用：标注信息来源

### 2.4 流式处理方式

**JavaScript示例**:
```javascript
async function* streamChat(message) {
  const response = await fetch('http://localhost:8888/api/chat', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ message })
  })
  
  const reader = response.body.getReader()
  const decoder = new TextDecoder('utf-8')
  
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    
    const chunk = decoder.decode(value, { stream: true })
    yield chunk  // 逐字返回
  }
}

// 使用示例
for await (const chunk of streamChat("你好")) {
  console.log(chunk)  // 逐字打印
}
```

**Python示例**:
```python
import requests

def stream_chat(message):
    response = requests.post(
        'http://localhost:8888/api/chat',
        json={'message': message},
        stream=True  # 启用流式
    )
    
    for chunk in response.iter_content(chunk_size=None):
        if chunk:
            print(chunk.decode('utf-8'), end='', flush=True)

stream_chat("外卖优惠券怎么使用？")
```

### 2.5 错误响应

| HTTP状态码 | 错误说明 |
|-----------|---------|
| 400 | 请求参数错误（如message为空） |
| 405 | 请求方法错误（只接受POST） |
| 500 | 服务器内部错误（RAG未初始化、Milvus连接失败等） |

**错误示例**:
```json
{
  "error": "Message cannot be empty"
}
```

或者流式返回错误：
```text
[错误] 生成回复时出错: Connection error.
```

### 2.6 引擎和检索模式说明

**引擎选择**:
- **vLLM** (推荐快速场景): Qwen3-0.6B，首字延迟~1s，速度快
- **Ollama** (推荐质量场景): Qwen3-4B，首字延迟~2s，质量高

**检索模式**:
- **BERT检索** (use_global_search=false): 先分类后检索，速度快，精准度高，召回率76%
- **全局检索** (use_global_search=true): 全库检索，召回率89%，适合复杂查询

### 2.7 性能指标

| 指标 | vLLM引擎 | Ollama引擎 |
|------|----------|-----------|
| 首字节时间（TTFB） | ~1秒 | ~2秒 |
| 完整响应时间 | 4-10秒 | 5-15秒 |
| 并发支持 | 10个并发请求 | 10个并发请求 |

---

## 3. 文本分类接口

### 3.1 接口信息

| 项目 | 值 |
|------|-----|
| 接口名称 | 文本分类接口 |
| 请求方法 | POST |
| 请求路径 | `/api/classify` |
| 响应类型 | JSON |
| 功能描述 | 使用BERT对文本进行5类分类 |

### 3.2 请求参数

**Content-Type**: `application/json`

**Body参数**:

| 参数名 | 类型 | 必填 | 说明 | 示例 |
|--------|------|------|------|------|
| text | string | 是 | 待分类文本 | "外卖优惠券怎么使用？" |

**请求示例**:
```json
{
  "text": "外卖优惠券怎么使用？"
}
```

### 3.3 响应说明

**响应格式**: JSON

**成功响应**:
```json
{
  "category": "营销活动",
  "confidence": 0.95
}
```

**字段说明**:

| 字段 | 类型 | 说明 | 示例 |
|------|------|------|------|
| category | string | 分类结果 | "营销活动" |
| confidence | float | 置信度（0-1） | 0.95 |

**类别列表**:
1. `交易活动` - 订单、配送、退款、交易纠纷等
2. `协议专区` - 用户协议、隐私政策、服务条款等
3. `市场管理` - 平台管理规则、评价管理、违规处罚等
4. `招商入住` - 商家入驻流程、资质审核等
5. `营销活动` - 优惠券、红包、促销活动等

### 3.4 使用示例

**curl**:
```bash
curl -X POST http://localhost:8888/api/classify \
  -H "Content-Type: application/json" \
  -d '{"text":"外卖优惠券怎么使用？"}'
```

**JavaScript**:
```javascript
async function classifyText(text) {
  const response = await fetch('http://localhost:8888/api/classify', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ text })
  })
  
  const result = await response.json()
  console.log(`类别: ${result.category}`)
  console.log(`置信度: ${result.confidence}`)
  
  return result
}

classifyText("外卖优惠券怎么使用？")
// 输出: 类别: 营销活动, 置信度: 0.95
```

**Python**:
```python
import requests

def classify_text(text):
    response = requests.post(
        'http://localhost:8888/api/classify',
        json={'text': text}
    )
    return response.json()

result = classify_text("外卖优惠券怎么使用？")
print(f"类别: {result['category']}")
print(f"置信度: {result['confidence']}")
```

### 3.5 错误响应

| HTTP状态码 | 错误说明 |
|-----------|---------|
| 400 | 参数错误（text为空或格式错误） |
| 405 | 方法错误（只接受POST） |
| 500 | 服务器错误（分类器未初始化） |

---

## 4. 健康检查接口

### 4.1 接口信息

| 项目 | 值 |
|------|-----|
| 接口名称 | 健康检查接口 |
| 请求方法 | GET |
| 请求路径 | `/api/health` |
| 响应类型 | JSON |
| 功能描述 | 检查系统各组件状态 |

### 4.2 请求参数

无需参数

### 4.3 响应说明

**成功响应**:
```json
{
  "status": "ok",
  "rag": "ready",
  "milvus": "connected",
  "ollama": "ready",
  "milvus_collections": 2
}
```

**字段说明**:

| 字段 | 类型 | 可能值 | 说明 |
|------|------|--------|------|
| status | string | "ok", "error" | 整体状态 |
| rag | string | "ready", "not_initialized" | RAG组件状态 |
| milvus | string | "connected", "error: ..." | Milvus连接状态 |
| ollama | string | "ready", "unavailable", "unknown" | Ollama状态 |
| milvus_collections | int | 0, 1, 2 | Milvus集合数量 |

### 4.4 使用示例

**curl**:
```bash
curl http://localhost:8888/api/health | jq
```

**JavaScript**:
```javascript
async function checkHealth() {
  const response = await fetch('http://localhost:8888/api/health')
  const status = await response.json()
  
  console.log('系统状态:', status.status)
  console.log('RAG:', status.rag)
  console.log('Milvus:', status.milvus)
  console.log('Ollama:', status.ollama)
  
  return status
}

checkHealth()
```

**Python**:
```python
import requests

def check_health():
    response = requests.get('http://localhost:8888/api/health')
    return response.json()

status = check_health()
print(f"系统状态: {status['status']}")
print(f"RAG: {status['rag']}")
print(f"Milvus: {status['milvus']}")
print(f"Ollama: {status['ollama']}")
```

### 4.5 状态判断

**判断系统是否正常**:
```javascript
function isSystemHealthy(status) {
  return status.status === 'ok' &&
         status.rag === 'ready' &&
         status.milvus === 'connected' &&
         status.ollama === 'ready' &&
         status.milvus_collections === 2
}
```

---

## 5. 重置会话接口

### 5.1 接口信息

| 项目 | 值 |
|------|-----|
| 接口名称 | 重置会话接口 |
| 请求方法 | POST |
| 请求路径 | `/api/reset` |
| 响应类型 | JSON |
| 功能描述 | 清空对话记忆，开始新对话 |

### 5.2 请求参数

无需参数

### 5.3 响应说明

**成功响应**:
```json
{
  "status": "success",
  "message": "对话已重置"
}
```

### 5.4 使用示例

**curl**:
```bash
curl -X POST http://localhost:8888/api/reset
```

**JavaScript**:
```javascript
async function resetSession() {
  const response = await fetch('http://localhost:8888/api/reset', {
    method: 'POST'
  })
  
  const result = await response.json()
  console.log(result.message)  // "对话已重置"
  
  return result
}

resetSession()
```

**Python**:
```python
import requests

def reset_session():
    response = requests.post('http://localhost:8888/api/reset')
    return response.json()

result = reset_session()
print(result['message'])  # "对话已重置"
```

### 5.5 使用场景

- 用户点击"新对话"按钮
- 对话上下文混乱，需要重新开始
- 切换话题，清空历史记忆
- 系统重置或测试

---

## 6. 错误码说明

### 6.1 HTTP状态码

| 状态码 | 说明 | 常见原因 |
|--------|------|----------|
| 200 | 成功 | 请求正常处理 |
| 400 | 请求参数错误 | 缺少必填参数、参数格式错误 |
| 405 | 方法不允许 | 使用了错误的HTTP方法 |
| 500 | 服务器内部错误 | RAG未初始化、数据库连接失败 |
| 502 | 网关错误 | 后端服务未启动 |
| 503 | 服务不可用 | 服务临时不可用 |

### 6.2 业务错误码

| 错误码 | 说明 | 解决方法 |
|--------|------|----------|
| RAG_NOT_INITIALIZED | RAG组件未初始化 | 重启后端服务 |
| MILVUS_CONNECTION_ERROR | Milvus连接失败 | 检查Milvus服务、网络配置 |
| OLLAMA_CONNECTION_ERROR | Ollama连接失败 | 检查Ollama服务、配置host.docker.internal |
| INVALID_PARAMETER | 参数错误 | 检查请求参数格式 |
| EMPTY_MESSAGE | 消息为空 | 提供非空的message参数 |

---

## 7. 使用示例

### 7.1 完整对话流程

**JavaScript前端示例**:
```javascript
class RAGChatbot {
  constructor(apiBaseUrl = 'http://localhost:8888/api') {
    this.apiBaseUrl = apiBaseUrl
  }
  
  // 流式对话
  async *chat(message) {
    const response = await fetch(`${this.apiBaseUrl}/chat`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ message })
    })
    
    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`)
    }
    
    const reader = response.body.getReader()
    const decoder = new TextDecoder('utf-8')
    
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      yield decoder.decode(value, { stream: true })
    }
  }
  
  // 文本分类
  async classify(text) {
    const response = await fetch(`${this.apiBaseUrl}/classify`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ text })
    })
    return await response.json()
  }
  
  // 健康检查
  async checkHealth() {
    const response = await fetch(`${this.apiBaseUrl}/health`)
    return await response.json()
  }
  
  // 重置会话
  async resetSession() {
    const response = await fetch(`${this.apiBaseUrl}/reset`, {
      method: 'POST'
    })
    return await response.json()
  }
}

// 使用示例
const chatbot = new RAGChatbot()

// 1. 健康检查
const health = await chatbot.checkHealth()
console.log('系统状态:', health)

// 2. 分类测试
const classification = await chatbot.classify('外卖优惠券怎么使用？')
console.log('分类结果:', classification)

// 3. 对话测试
console.log('AI回复:')
for await (const chunk of chatbot.chat('外卖优惠券怎么使用？')) {
  process.stdout.write(chunk)
}

// 4. 重置会话
await chatbot.resetSession()
console.log('会话已重置')
```

### 7.2 Python客户端示例

```python
import requests

class RAGChatbot:
    def __init__(self, api_base_url='http://localhost:8888/api'):
        self.api_base_url = api_base_url
    
    def chat(self, message):
        """流式对话"""
        response = requests.post(
            f'{self.api_base_url}/chat',
            json={'message': message},
            stream=True
        )
        
        for chunk in response.iter_content(chunk_size=None):
            if chunk:
                yield chunk.decode('utf-8')
    
    def classify(self, text):
        """文本分类"""
        response = requests.post(
            f'{self.api_base_url}/classify',
            json={'text': text}
        )
        return response.json()
    
    def check_health(self):
        """健康检查"""
        response = requests.get(f'{self.api_base_url}/health')
        return response.json()
    
    def reset_session(self):
        """重置会话"""
        response = requests.post(f'{self.api_base_url}/reset')
        return response.json()

# 使用示例
chatbot = RAGChatbot()

# 1. 健康检查
health = chatbot.check_health()
print(f"系统状态: {health}")

# 2. 分类测试
classification = chatbot.classify('外卖优惠券怎么使用？')
print(f"分类: {classification['category']}, 置信度: {classification['confidence']}")

# 3. 对话测试
print("AI回复: ", end='', flush=True)
for chunk in chatbot.chat('外卖优惠券怎么使用？'):
    print(chunk, end='', flush=True)
print()

# 4. 重置会话
chatbot.reset_session()
print("会话已重置")
```

### 7.3 命令行测试

```bash
# 1. 健康检查
curl http://localhost:8888/api/health | jq

# 2. 文本分类
curl -X POST http://localhost:8888/api/classify \
  -H "Content-Type: application/json" \
  -d '{"text":"外卖优惠券怎么使用？"}' | jq

# 3. 流式对话
curl -X POST http://localhost:8888/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"外卖优惠券怎么使用？"}'

# 4. 重置会话
curl -X POST http://localhost:8888/api/reset | jq
```

---

## 8. 最佳实践

### 8.1 错误处理

```javascript
async function safeChat(message) {
  try {
    let response = ''
    for await (const chunk of streamChat(message)) {
      response += chunk
    }
    return response
  } catch (error) {
    console.error('对话失败:', error)
    
    // 检查健康状态
    const health = await checkHealth()
    if (health.milvus !== 'connected') {
      return '系统错误: Milvus连接失败，请联系管理员'
    }
    if (health.ollama !== 'ready') {
      return '系统错误: Ollama服务不可用，请联系管理员'
    }
    
    return '抱歉，系统遇到错误，请稍后重试'
  }
}
```

### 8.2 超时处理

```javascript
async function chatWithTimeout(message, timeout = 30000) {
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), timeout)
  
  try {
    const response = await fetch('http://localhost:8888/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ message }),
      signal: controller.signal
    })
    
    clearTimeout(timeoutId)
    return response
  } catch (error) {
    if (error.name === 'AbortError') {
      throw new Error('请求超时，请稍后重试')
    }
    throw error
  }
}
```

### 8.3 重试机制

```javascript
async function chatWithRetry(message, maxRetries = 3) {
  for (let i = 0; i < maxRetries; i++) {
    try {
      return await chat(message)
    } catch (error) {
      console.log(`重试 ${i + 1}/${maxRetries}`)
      if (i === maxRetries - 1) throw error
      await new Promise(resolve => setTimeout(resolve, 1000 * (i + 1)))
    }
  }
}
```

---

## 9. API变更日志

| 版本 | 日期 | 变更内容 |
|------|------|----------|
| 1.0 | 2025-10-29 | 初始版本发布 |

---

**文档版本**: 1.0  
**最后更新**: 2025-10-29  
**维护者**: 项目开发团队  
**技术支持**: support@example.com


/**
 * Chat API封装
 * 支持流式请求和打字机效果
 */

// API基础URL（使用已映射的8888端口）
const API_BASE_URL = 'http://localhost:8888/api'

/**
 * 流式对话生成器（支持引擎选择和检索模式选择）
 * 
 * @param {string} message - 用户消息
 * @param {string} engine - LLM引擎选择 ("ollama" 或 "vllm")
 * @param {boolean} useGlobalSearch - 是否使用全局检索模式（默认false，使用BERT检索）
 * @returns {AsyncGenerator} - 异步生成器，逐字返回AI回复
 * 
 * 使用示例：
 *   for await (const chunk of streamChat("你好", "vllm", true)) {
 *     console.log(chunk)
 *   }
 */
export async function* streamChat(message, engine = 'ollama', useGlobalSearch = false) {
  // 发送POST请求
  const response = await fetch(`${API_BASE_URL}/chat`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ 
      message, 
      engine,
      use_global_search: useGlobalSearch  // 添加检索模式参数
    })
  })

  // 检查响应状态
  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`)
  }

  // 获取可读流
  const reader = response.body.getReader()
  const decoder = new TextDecoder('utf-8')

  // 持续读取流
  while (true) {
    const { done, value } = await reader.read()
    
    // 流结束
    if (done) break
    
    // 解码并返回文本块
    const chunk = decoder.decode(value, { stream: true })
    yield chunk
  }
}

/**
 * 文本分类
 * 
 * @param {string} text - 要分类的文本
 * @returns {Promise<Object>} - 分类结果 {category, confidence}
 */
export async function classifyText(text) {
  const response = await fetch(`${API_BASE_URL}/classify`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ text })
  })

  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`)
  }

  return await response.json()
}

/**
 * 健康检查
 * 
 * @returns {Promise<Object>} - 系统状态信息
 */
export async function checkHealth() {
  const response = await fetch(`${API_BASE_URL}/health`)
  
  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`)
  }

  return await response.json()
}

/**
 * 重置会话（支持引擎选择）
 * 
 * @param {string} engine - LLM引擎选择 ("ollama" 或 "vllm")
 * @returns {Promise<Object>} - 重置结果
 */
export async function resetSession(engine = 'ollama') {
  const response = await fetch(`${API_BASE_URL}/reset`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ engine })
  })

  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`)
  }

  return await response.json()
}


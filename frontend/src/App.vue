<template>
  <div class="app-container">
    <!-- 左侧菜单栏 -->
    <div class="sidebar">
      <!-- Logo -->
      <!-- <div class="logo-area">
        <span class="logo-icon"></span>
        <span class="logo-text"> 外卖咨询</span>
      </div> -->

      <!-- 新建对话 -->
      <button @click="resetChat" class="new-chat-btn">
         新建对话
      </button>

      <!-- 引擎选择 -->
      <div class="menu-section">
        <div class="section-title">引擎选择</div>
        <button 
          @click="switchEngine('vllm')" 
          :class="['menu-item', { active: currentEngine === 'vllm' }]"
        >
          <span class="icon"></span>
          <span>vLLM (快速)</span>
        </button>
        <button 
          @click="switchEngine('ollama')" 
          :class="['menu-item', { active: currentEngine === 'ollama' }]"
        >
          <span class="icon"></span>
          <span>Ollama (强大)</span>
        </button>
      </div>

      <!-- 检索模式 -->
      <div class="menu-section">
        <div class="section-title">检索模式</div>
        <button 
          @click="toggleSearchMode"
          :class="['menu-item', { active: !useGlobalSearch }]"
        >
          <span class="icon"></span>
          <span>BERT检索</span>
        </button>
        <button 
          @click="toggleSearchMode"
          :class="['menu-item', { active: useGlobalSearch }]"
        >
          <span class="icon"></span>
          <span>全局检索</span>
        </button>
      </div>

      <!-- 系统状态 -->
      <div class="system-status">
        <span :class="['status-dot', systemStatus]"></span>
        <span class="status-text">{{ statusText }}</span>
      </div>
    </div>

    <!-- 中间对话白板 -->
    <div class="chat-board">
      <!-- 消息区域 -->
      <div class="messages-area" ref="messagesContainer">
        <!-- 欢迎消息 -->
        <div v-if="messages.length === 0" class="welcome-screen">
          <h1> 欢迎使用外卖RAG咨询助手</h1>
          <p>我可以帮您解答关于外卖平台的各种问题</p>
          <div class="quick-questions">
            <button class="quick-btn">📦 订单配送问题</button>
            <button class="quick-btn">🎫 优惠券使用规则</button>
            <button class="quick-btn">📜 平台协议查询</button>
            <button class="quick-btn">🏪 商家入驻咨询</button>
          </div>
        </div>

        <!-- 消息列表 -->
        <div
          v-for="(msg, index) in messages"
          :key="index"
          :class="['message', msg.role]"
        >
          <div class="message-avatar">
            <img 
              :src="msg.role === 'user' ? userAvatar : aiAvatar" 
              alt="avatar"
            />
          </div>
          <div class="message-bubble">
            <div class="message-text">{{ msg.content }}</div>
            <div class="message-time">{{ msg.time }}</div>
          </div>
        </div>

        <!-- 加载中 -->
        <div v-if="isLoading" class="message assistant">
          <div class="message-avatar">
            <img :src="aiAvatar" alt="avatar" />
          </div>
          <div class="message-bubble">
            <div class="typing">
              <span></span>
              <span></span>
              <span></span>
            </div>
          </div>
        </div>
      </div>

      <!-- 输入区域 -->
      <div class="input-area">
        <div class="input-container">
          <textarea
            v-model="inputMessage"
            @keydown.enter.exact.prevent="sendMessage"
            placeholder="请输入您的问题... (Enter发送)"
            :disabled="isLoading"
            rows="1"
            ref="inputArea"
          ></textarea>
          <button
            @click="sendMessage"
            :disabled="!inputMessage.trim() || isLoading"
            class="send-btn"
          >
            {{ isLoading ? '⏳' : '发送' }}
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, nextTick, onMounted } from 'vue'
import { streamChat, resetSession, checkHealth } from './api/chat.js'
import userAvatar from '../assects/用户.png'
import aiAvatar from '../assects/ai.png'

// 响应式状态
const messages = ref([])
const inputMessage = ref('')
const isLoading = ref(false)
const messagesContainer = ref(null)
const inputArea = ref(null)
const systemStatus = ref('unknown')
const statusText = ref('正在连接...')
const currentEngine = ref('vllm')  // 默认使用vLLM引擎（更快）
const useGlobalSearch = ref(false)  // 默认使用BERT检索（快速）

// 格式化时间
const formatTime = () => {
  const now = new Date()
  return now.toLocaleTimeString('zh-CN', { 
    hour: '2-digit', 
    minute: '2-digit' 
  })
}

// 滚动到底部
const scrollToBottom = async () => {
  await nextTick()
  if (messagesContainer.value) {
    messagesContainer.value.scrollTop = messagesContainer.value.scrollHeight
  }
}

// 添加消息
const addMessage = (role, content) => {
  messages.value.push({
    role,
    content,
    time: formatTime()
  })
  scrollToBottom()
}

// 发送消息
const sendMessage = async () => {
      const message = inputMessage.value.trim()
      if (!message || isLoading.value) return

      // 添加用户消息
      addMessage('user', message)
      inputMessage.value = ''

      // 开始加载
      isLoading.value = true

      try {
        // 创建AI消息占位符
        const aiMessageIndex = messages.value.length
        addMessage('assistant', '')

        // 流式接收AI回复（使用当前选择的引擎和检索模式）
        for await (const chunk of streamChat(message, currentEngine.value, useGlobalSearch.value)) {
          // 更新AI消息内容（打字机效果）
          messages.value[aiMessageIndex].content += chunk
          scrollToBottom()
        }

      } catch (error) {
        console.error('发送消息失败:', error)
        addMessage('assistant', `抱歉，发生错误：${error.message}`)
      } finally {
        isLoading.value = false
      }
    }

// 切换引擎
const switchEngine = (engine) => {
      if (currentEngine.value === engine) return
      
      const engineNames = {
        'ollama': 'Ollama (Qwen3-4B)',
        'vllm': 'vLLM (Qwen3-0.6B)'
      }
      
      if (messages.value.length > 0) {
        if (!confirm(`切换到${engineNames[engine]}将清空当前对话。确定要切换吗？`)) {
          return
        }
      }
      
      currentEngine.value = engine
      messages.value = []
      inputMessage.value = ''
      
      // 添加系统消息提示
      addMessage('assistant', `已切换到${engineNames[engine]}引擎 ${engine === 'vllm' ? '⚡️ 更快' : '🚀 更强'}`)
    }

// 重置对话
const resetChat = async () => {
      if (!confirm('确定要开始新对话吗？当前对话记录将被清空。')) {
        return
      }

      try {
        await resetSession(currentEngine.value)
        messages.value = []
        inputMessage.value = ''
        alert('对话已重置！')
      } catch (error) {
        console.error('重置对话失败:', error)
        alert('重置失败，请重试')
      }
    }

// 切换检索模式
const toggleSearchMode = () => {
      useGlobalSearch.value = !useGlobalSearch.value
      
      const modeName = useGlobalSearch.value ? '全局检索（高召回率89%）' : 'BERT检索（快速）'
      console.log(`✅ 已切换到: ${modeName}`)
      
      // 如果有对话记录，提示用户
      if (messages.value.length > 0) {
        addMessage('assistant', `已切换到${modeName}模式`)
      }
    }

// Shift+Enter换行
const onShiftEnter = (e) => {
  // 允许默认行为（换行）
}

// 检查系统状态
const checkSystemStatus = async () => {
      try {
        const status = await checkHealth()
        
        if (status.status === 'ok') {
          systemStatus.value = 'online'
          statusText.value = '系统正常'
        } else {
          systemStatus.value = 'warning'
          statusText.value = '系统部分功能异常'
        }
      } catch (error) {
        systemStatus.value = 'offline'
        statusText.value = '无法连接到服务器'
      }
    }

    // 组件挂载时检查状态
    onMounted(() => {
      checkSystemStatus()
      // 每30秒检查一次
      setInterval(checkSystemStatus, 30000)
    })

</script>

<style scoped>
/* ==================== 全局容器 ==================== */
.app-container {
  display: flex;
  width: 100vw;
  height: 100vh;
  background: #f5f7fa;
  overflow: hidden;
}

/* ==================== 左侧菜单栏 ==================== */
.sidebar {
  width: 280px;
  background: #ffffff;
  border-right: 1px solid #e8eaed;
  display: flex;
  flex-direction: column;
  padding: 36px 28px;
  flex-shrink: 0;
  overflow-y: auto;
}

/* Logo区域
.logo-area {
  display: flex;
  align-items: center;
  gap: 16px;
  padding: 20px 24px;
  margin-bottom: 36px;
  background: linear-gradient(135deg, #f4ea36 0%, #e9f840 100%);
  border-radius: 16px;
  color: white;
  box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
} */

.logo-icon {
  font-size: 32px;
}

.logo-text {
  font-size: 22px;
  font-weight: 600;
  letter-spacing: 0.3px;
}

/* 新建对话按钮 */
.new-chat-btn {
  width: 100%;
  padding: 18px 28px;
  background: #ffffff;
  color: #1a202c;
  border: 2px solid #e8eaed;
  border-radius: 14px;
  font-size: 17px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.3s;
  margin-bottom: 48px;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
  text-align: center;
}

.new-chat-btn:hover {
  background: #f7f9fc;
  border-color: #667eea;
  color: #667eea;
  transform: translateY(-2px);
  box-shadow: 0 6px 16px rgba(102, 126, 234, 0.2);
}

/* 菜单分组 */
.menu-section {
  margin-bottom: 48px;
}

.section-title {
  font-size: 14px;
  color: #8f9bb3;
  font-weight: 600;
  margin-bottom: 18px;
  padding: 0 8px;
  text-transform: uppercase;
  letter-spacing: 0.8px;
}

.menu-item {
  width: 100%;
  padding: 16px 24px;
  background: #ffffff;
  border: 2px solid #e8eaed;
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 16px;
  cursor: pointer;
  transition: all 0.25s;
  margin-bottom: 12px;
  font-size: 16px;
  color: #1a202c;
  text-align: center;
}

.menu-item .icon {
  font-size: 22px;
}

.menu-item:hover {
  background: #f7f9fc;
  border-color: #667eea;
  color: #667eea;
  transform: translateY(-2px);
}

.menu-item.active {
  background: #667eea;
  border-color: #667eea;
  color: #ffffff;
  font-weight: 600;
  box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
}

/* 系统状态 */
.system-status {
  margin-top: auto;
  padding: 16px 24px;
  background: #f7f9fc;
  border-radius: 12px;
  display: flex;
  align-items: center;
  gap: 14px;
  font-size: 15px;
  color: #718096;
}

.status-dot {
  width: 12px;
  height: 12px;
  border-radius: 50%;
  animation: pulse 2s infinite;
}

.status-dot.online {
  background: #10b981;
  box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.4);
}

.status-dot.offline {
  background: #ef4444;
}

.status-dot.warning {
  background: #f59e0b;
}

@keyframes pulse {
  0%, 100% {
    box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.4);
  }
  50% {
    box-shadow: 0 0 0 8px rgba(16, 185, 129, 0);
  }
}

/* ==================== 中间对话白板 ==================== */
.chat-board {
  flex: 1;
  display: flex;
  flex-direction: column;
  background: #ffffff;
  margin: 28px 28px 28px 0;
  border-radius: 24px;
  box-shadow: 0 8px 30px rgba(0, 0, 0, 0.08);
  overflow: hidden;
}

/* 消息区域 */
.messages-area {
  flex: 1;
  overflow-y: auto;
  padding: 56px;
  scroll-behavior: smooth;
}

/* 欢迎屏幕 */
.welcome-screen {
  max-width: 750px;
  margin: 120px auto;
  text-align: center;
}

.welcome-screen h1 {
  font-size: 40px;
  color: #1a202c;
  margin-bottom: 24px;
  font-weight: 600;
  letter-spacing: -0.5px;
}

.welcome-screen p {
  font-size: 19px;
  color: #718096;
  margin-bottom: 56px;
  line-height: 1.7;
}

.quick-questions {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 24px;
}

.quick-btn {
  padding: 24px 32px;
  background: #ffffff;
  border: 2px solid #e8eaed;
  border-radius: 16px;
  font-size: 16px;
  color: #1a202c;
  cursor: pointer;
  transition: all 0.3s;
  font-weight: 500;
  text-align: center;
}

.quick-btn:hover {
  background: #f7f9fc;
  border-color: #667eea;
  color: #667eea;
  transform: translateY(-3px);
  box-shadow: 0 6px 18px rgba(102, 126, 234, 0.2);
}

/* 消息样式 */
.message {
  display: flex;
  gap: 18px;
  margin-bottom: 36px;
  animation: slideIn 0.4s ease;
}

@keyframes slideIn {
  from {
    opacity: 0;
    transform: translateY(15px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

.message.user {
  justify-content: flex-end;
}

.message.user .message-avatar {
  order: 2;
}

.message-avatar {
  width: 48px;
  height: 48px;
  border-radius: 50%;
  background: #f7f9fc;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 26px;
  flex-shrink: 0;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
  overflow: hidden;
}

.message-avatar img {
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.message-bubble {
  max-width: 68%;
  animation: fadeIn 0.4s ease;
}

@keyframes fadeIn {
  from { opacity: 0; }
  to { opacity: 1; }
}

.message-text {
  padding: 18px 26px;
  border-radius: 20px;
  font-size: 17px;
  line-height: 1.75;
  word-wrap: break-word;
  white-space: pre-wrap;
}

.message.user .message-text {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: white;
  border-bottom-right-radius: 6px;
  box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
}

.message.assistant .message-text {
  background: #f7f9fc;
  color: #2d3748;
  border-bottom-left-radius: 6px;
  border: 1px solid #e8eaed;
}

.message-time {
  font-size: 13px;
  color: #a0aec0;
  margin-top: 10px;
  padding: 0 8px;
}

/* 打字动画 */
.typing {
  padding: 18px 26px;
  background: #f7f9fc;
  border-radius: 20px;
  border-bottom-left-radius: 6px;
  display: inline-flex;
  gap: 10px;
  border: 1px solid #e8eaed;
}

.typing span {
  width: 11px;
  height: 11px;
  background: #cbd5e0;
  border-radius: 50%;
  animation: bounce 1.4s infinite ease-in-out;
}

.typing span:nth-child(1) {
  animation-delay: 0s;
}

.typing span:nth-child(2) {
  animation-delay: 0.2s;
}

.typing span:nth-child(3) {
  animation-delay: 0.4s;
}

@keyframes bounce {
  0%, 80%, 100% {
    transform: translateY(0);
    opacity: 0.5;
  }
  40% {
    transform: translateY(-10px);
    opacity: 1;
  }
}

/* ==================== 输入区域 ==================== */
.input-area {
  padding: 32px 56px 40px;
  background: #ffffff;
  border-top: 1px solid #e8eaed;
}

.input-container {
  display: flex;
  gap: 18px;
  align-items: flex-end;
}

.input-container textarea {
  flex: 1;
  padding: 18px 26px;
  border: 2px solid #e8eaed;
  border-radius: 16px;
  font-size: 17px;
  line-height: 1.6;
  resize: none;
  font-family: inherit;
  transition: all 0.3s;
  min-height: 60px;
  max-height: 160px;
}

.input-container textarea:focus {
  outline: none;
  border-color: #667eea;
  box-shadow: 0 0 0 4px rgba(102, 126, 234, 0.12);
}

.input-container textarea:disabled {
  background: #f7f9fc;
  cursor: not-allowed;
  opacity: 0.6;
}

.send-btn {
  width: 60px;
  height: 60px;
  background: linear-gradient(135deg, #ffffff 0%, #fffefe 100%);
  color: black;
  border: none;
  border-radius: 16px;
  font-size: 24px;
  cursor: pointer;
  transition: all 0.3s;
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
}

.send-btn:hover:not(:disabled) {
  transform: translateY(-3px);
  box-shadow: 0 8px 24px rgba(102, 126, 234, 0.5);
}

.send-btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
  transform: none;
}

/* ==================== 滚动条美化 ==================== */
.messages-area::-webkit-scrollbar,
.sidebar::-webkit-scrollbar {
  width: 10px;
}

.messages-area::-webkit-scrollbar-track,
.sidebar::-webkit-scrollbar-track {
  background: transparent;
}

.messages-area::-webkit-scrollbar-thumb,
.sidebar::-webkit-scrollbar-thumb {
  background: #cbd5e0;
  border-radius: 6px;
}

.messages-area::-webkit-scrollbar-thumb:hover,
.sidebar::-webkit-scrollbar-thumb:hover {
  background: #a0aec0;
}

/* ==================== 响应式设计 ==================== */
@media (max-width: 768px) {
  .sidebar {
    position: fixed;
    left: -320px;
    top: 0;
    height: 100vh;
    z-index: 100;
    transition: left 0.3s;
    box-shadow: 4px 0 12px rgba(0, 0, 0, 0.1);
  }

  .sidebar.open {
    left: 0;
  }

  .chat-board {
    margin: 16px;
    border-radius: 20px;
  }

  .messages-area {
    padding: 28px;
  }

  .input-area {
    padding: 20px 28px 24px;
  }

  .message-bubble {
    max-width: 85%;
  }

  .quick-questions {
    grid-template-columns: 1fr;
    gap: 16px;
  }

  .welcome-screen {
    margin: 60px auto;
  }

  .welcome-screen h1 {
    font-size: 32px;
  }
}
</style>


# 外卖RAG咨询助手

[![Docker Hub](https://img.shields.io/docker/v/yinyoyo6/rag-takeout-assistant?label=Docker%20Hub&logo=docker)](https://hub.docker.com/r/yinyoyo6/rag-takeout-assistant)
[![Docker Pulls](https://img.shields.io/docker/pulls/yinyoyo6/rag-takeout-assistant)](https://hub.docker.com/r/yinyoyo6/rag-takeout-assistant)
[![Docker Image Size](https://img.shields.io/docker/image-size/yinyoyo6/rag-takeout-assistant/latest)](https://hub.docker.com/r/yinyoyo6/rag-takeout-assistant)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/yinyoyo6/RAG-Takeout-LLM-Assistant)

基于 RAG（检索增强生成）技术的智能外卖咨询系统，支持双引擎、双检索模式。

🐳 **Docker Hub**: https://hub.docker.com/r/yinyoyo6/rag-takeout-assistant

## 🚀 快速启动

### 方式1: 使用Docker镜像（推荐）

```bash
# 1. 拉取镜像
docker pull yinyoyo6/rag-takeout-assistant:latest

# 2. 运行容器
docker run -d \
  --name rag-assistant \
  -v <下载的项目的路径>：root/workdir \ # 将项目挂载，必须是root/workdir，否则需要自己改路径
  -p 8888:8888 \
  -p 5173:5173 \
  --network milvus \
  yinyoyo6/rag-takeout-assistant:latest

# 3. 访问服务
# 前端: http://localhost:5173
# 后端: http://localhost:8888

# 4.模型下载
  5个模型
  1.vllm部署的模型
  2.ollama部署的模型
  3.分类的模型
  4.embedding的模型
  5.rerank中的cross embedding模型
  可自行根据算力选择合适的模型
  推荐将模型目录与project并行：
  例子：modles/models/qwen/Qwen3-4B
```

# 构建向量数据库
数据集：通过网盘分享的文件：mds.zip
链接: https://pan.baidu.com/s/1tgYXTwGstxmHNNafYlrxZg 提取码: emj6
拿到数据集后运行\project\backend\data文件即可（若使用data文件需要使用milvus数据库，否则也可以选择自己的数据库）
  
  

**注意**: 需要先启动Milvus服务，并确保容器连接到milvus网络。

### 方式2: 本地启动所有服务

#### 1. 一键启动所有服务

```bash
./start_all.sh
```

启动内容：
- 后端服务 (Django): http://localhost:8888
- 前端服务 (Vue3): http://localhost:5173  
- vLLM引擎: http://localhost:8001

#### 2. 访问界面

打开浏览器访问: **http://localhost:5173**

#### 3. 停止服务

```bash
./stop_all.sh
```

## 📋 核心功能

✅ **智能问答**: 基于 RAG 的知识检索和生成  
✅ **双引擎**: vLLM (快速) / Ollama (强大)  
✅ **双模式**: BERT检索 (精准) / 全局检索 (全面)  
✅ **流式响应**: 实时显示生成内容  
✅ **多轮对话**: 支持上下文记忆

## 🛠️ 系统要求

### 硬件
- CPU: 8核+
- 内存: 16GB+
- GPU: 8GB+ VRAM (推荐)
- 磁盘: 50GB+

### 软件
- Docker + Docker Compose
- Python 3.10+
- Node.js 18+
- Ollama (用于 Qwen3-4B)
- vLLM (用于 Qwen3-0.6B)

## 📖 完整文档

所有详细文档请查看 **[docs 目录](./docs/README.md)**:

| 文档 | 说明 |
|------|------|
| [01-项目架构设计](./docs/01-项目架构设计.md) | 系统架构、技术栈、设计思路 |
| [02-目录结构说明](./docs/02-目录结构说明.md) | 完整目录结构和文件说明 |
| [03-核心模块说明](./docs/03-核心模块说明.md) | 代码模块详解和使用示例 |
| [04-部署运维指南](./docs/04-部署运维指南.md) | 部署、配置、运维操作 |
| [05-问题排查手册](./docs/05-问题排查手册.md) | ⭐ 常见问题和解决方案 |
| [06-API接口文档](./docs/06-API接口文档.md) | HTTP API 接口说明 |
| [07-项目交付与历史](./docs/07-项目交付与历史.md) | 交付清单和开发历史 |

## 🔧 常用命令

### 服务管理
```bash
./start_all.sh      # 启动所有服务
./stop_all.sh       # 停止所有服务
./restart_all.sh    # 重启所有服务
./check_status.sh   # 检查服务状态
```

### Docker 容器
```bash
docker ps                           # 查看运行的容器
docker exec -it yinyoyo_v1_0 bash   # 进入容器
docker logs -f yinyoyo_v1_0         # 查看日志
```

### 后端服务
```bash
# 在容器内
cd /app/backend
python manage.py runserver 0.0.0.0:8000
```

### 前端服务
```bash
# 在容器内
cd /app/frontend
npm run dev
```

## 🌐 端口说明

| 服务 | 端口 | 说明 |
|------|------|------|
| Django后端 | 8888 | HTTP API接口 |
| Vue3前端 | 5173 | Web界面 |
| vLLM引擎 | 8001 | OpenAI兼容接口 |
| Ollama引擎 | 11434 | LLM服务 |
| Milvus | 19530 | 向量数据库 |

## 📊 技术栈

### 后端
- **框架**: Django 5.2.7
- **RAG**: LangChain 0.3.25
- **向量数据库**: Milvus 2.4.0
- **AI框架**: Transformers 4.57.1, PyTorch 2.5.1

### AI模型
- **分类**: bert-base-chinese (5类)
- **向量化**: Qwen3-Embedding-0.6B (1024维)
- **重排序**: mmarco-mMiniLMv2-L12-H384-v1
- **生成**: Qwen3-0.6B (vLLM) / Qwen3-4B (Ollama)

### 前端
- **框架**: Vue 3.4 + Vite 5.0
- **样式**: 现代化UI设计

## 🎯 使用示例

### 1. 发送问题
```bash
curl -X POST http://localhost:8888/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "订单配送超时怎么办？",
    "engine": "vllm",
    "use_global_search": false
  }'
```

### 2. 健康检查
```bash
curl http://localhost:8888/api/health
```

### 3. 重置会话
```bash
curl -X POST http://localhost:8888/api/reset \
  -H "Content-Type: application/json" \
  -d '{"engine": "vllm"}'
```

## ❓ 常见问题

### 服务启动失败
1. 检查端口是否被占用
2. 查看日志: `docker logs yinyoyo_v1_0`
3. 参考 [05-问题排查手册](./docs/05-问题排查手册.md)

### 前端无法连接后端
1. 确认后端服务已启动: `curl http://localhost:8888/api/health`
2. 检查前端配置: `frontend/src/api/chat.js` 中的 API_BASE_URL
3. 清除浏览器缓存

### vLLM/Ollama 连接失败
1. 确认服务已启动
2. 检查端口: vLLM 8001, Ollama 11434
3. 容器内使用 `host.docker.internal` 访问宿主机

更多问题请查看 **[问题排查手册](./docs/05-问题排查手册.md)**

## 📞 技术支持

- **文档**: [docs 目录](./docs/README.md)
- **邮箱**: support@example.com
- **工作时间**: 周一至周五 9:00-18:00

## 📝 更新日志

### v2.0 (2025-10-31)
- ✅ Docker镜像发布到Docker Hub
- ✅ 添加Docker快速部署方式
- ✅ 项目开源到GitHub
- ✅ README文档优化，添加徽章和链接

### v1.1 (2025-10-31)
- ✅ 前端界面优化，添加图片头像
- ✅ 文档整理，统一到 docs 目录
- ✅ 项目交付文档完善

### v1.0 (2025-10-30)
- ✅ RAG 系统完成
- ✅ 双引擎支持 (vLLM + Ollama)
- ✅ 双检索模式 (BERT + 全局)
- ✅ 自动化评估系统
- ✅ 完整技术文档

## 📄 许可证

内部项目，仅供授权团队使用。

---

**祝您使用愉快！** 🎉

如需详细了解，请阅读 [完整技术文档](./docs/README.md)


<p align="center">
  <img src="https://img.shields.io/badge/Google_Cloud-4285F4?style=for-the-badge&logo=googlecloud&logoColor=white" alt="Google Cloud" />
  <img src="https://img.shields.io/badge/Vertex_AI-EA4335?style=for-the-badge&logo=googlecloud&logoColor=white" alt="Vertex AI" />
  <img src="https://img.shields.io/badge/Gemini_API-8E75B2?style=for-the-badge&logo=google&logoColor=white" alt="Gemini" />
  <img src="https://img.shields.io/badge/OpenAI_Compatible-412991?style=for-the-badge&logo=openai&logoColor=white" alt="OpenAI Compatible" />
</p>

<h1 align="center">⚡ GemBridge</h1>
<h3 align="center">Google Cloud Vertex AI Gemini → OpenAI API 适配网关</h3>

<p align="center">
  <strong>🚀 一行代码，让你的 OpenAI 应用无缝切换到 Google Gemini</strong>
</p>

<p align="center">
  基于 <a href="https://cloud.google.com/vertex-ai">Google Cloud Vertex AI</a> 构建 | 企业级稳定 | 零改动迁移
</p>

<p align="center">
  <a href="#-为什么选择-gembridge">为什么选择</a> •
  <a href="#-快速开始">快速开始</a> •
  <a href="#-支持的模型">模型</a> •
  <a href="#-api-文档">API</a> •
  <a href="#️-配置说明">配置</a> •
  <a href="#-贡献">贡献</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.8+-blue.svg" alt="Python 3.8+" />
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License MIT" />
  <img src="https://img.shields.io/badge/PRs-welcome-brightgreen.svg" alt="PRs Welcome" />
</p>

---

## 💡 为什么选择 GemBridge？

> **问题**：你已有基于 OpenAI API 的应用，想用 Google Cloud 的 Gemini 但不想重写代码？
> 
> **方案**：只需改一行 `base_url`，其他代码完全不动！

```python
# 之前：使用 OpenAI
client = OpenAI(api_key="sk-xxx")

# 之后：使用 Gemini（只改这一行！）
client = OpenAI(base_url="http://your-server:8046/v1", api_key="your-key")

# 代码完全不用改 ✨
response = client.chat.completions.create(
    model="gemini-2.5-flash",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

## ✨ 特性

| 特性 | 描述 |
|:-----|:-----|
| 🔄 **100% OpenAI 兼容** | 直接使用 OpenAI SDK、LangChain、AutoGen 等工具 |
| 🌊 **原生流式输出** | SSE 实时响应，打字机效果体验 |
| 🛠️ **Tool Calling** | 完整函数调用支持，构建 AI Agent |
| 🖼️ **多模态理解** | 图片分析、Base64/URL 输入 |
| 🧠 **思维链透传** | `reasoning_content` 直接输出 |
| 🎯 **智能模型路由** | 通配符匹配，版本号自动解析 |
| 🔐 **API Key 认证** | 可选的访问控制保护 |
| 📊 **Embeddings** | 文本向量化接口 |

## 🎯 支持的模型

### Gemini 系列 (Google Cloud Vertex AI)

| 模型 | 资源 ID | 说明 |
|:-----|:--------|:-----|
| `gemini-3-pro-preview` | `google/gemini-3-pro-preview` | 🏆 最强 Agent 与编码 |
| `gemini-3-pro-image-preview` | `google/gemini-3-pro-image-preview` | 🎨 图像生成能力 |
| `gemini-3-flash-preview` | `google/gemini-3-flash-preview` | ⚡ 快速 Agent 模型 |
| `gemini-2.5-pro` | `google/gemini-2.5-pro` | 💪 强大复杂推理 |
| `gemini-2.5-flash` | `google/gemini-2.5-flash` | 🎯 平衡推理与速度 |
| `gemini-2.5-flash-lite` | `google/gemini-2.5-flash-lite` | 🚀 低延迟场景 |
| `gemini-2.0-flash` | `google/gemini-2.0-flash-001` | 📱 日常任务工作台 |

## 🚀 快速开始

### 前置要求

- Python 3.8+
- Google Cloud 项目（已启用 Vertex AI API）
- 已配置 Google Cloud 认证

### 安装

```bash
# 克隆项目
git clone https://github.com/yourusername/gembridge.git
cd gembridge

# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑 .env 填入你的配置
```

### 认证 Google Cloud

```bash
gcloud auth application-default login
```

### 启动服务

```bash
python app.py
```

服务将在 `http://localhost:8046` 启动。

## 📖 API 文档

### Chat Completions

```bash
curl http://localhost:8046/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $API_KEY" \
  -d '{
    "model": "gemini-2.5-flash",
    "messages": [
      {"role": "user", "content": "用 Python 写一个快速排序"}
    ],
    "stream": true
  }'
```

### 使用 OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8046/v1",
    api_key="your-api-key"
)

# 普通对话
response = client.chat.completions.create(
    model="gemini-2.5-flash",
    messages=[
        {"role": "user", "content": "Hello!"}
    ]
)
print(response.choices[0].message.content)

# 流式输出
stream = client.chat.completions.create(
    model="gemini-2.5-flash",
    messages=[{"role": "user", "content": "写一首诗"}],
    stream=True
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

### 多模态 (图片理解)

```python
response = client.chat.completions.create(
    model="gemini-2.5-flash",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "这张图片里有什么？"},
            {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}}
        ]
    }]
)
```

### Tool Calling

```python
response = client.chat.completions.create(
    model="gemini-2.5-flash",
    messages=[{"role": "user", "content": "北京今天天气怎么样？"}],
    tools=[{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称"}
                },
                "required": ["city"]
            }
        }
    }]
)
```

### Embeddings

```python
response = client.embeddings.create(
    model="text-embedding-004",
    input="Hello, world!"
)
print(response.data[0].embedding[:5])  # [0.123, -0.456, ...]
```

## 🔌 API 端点

| 方法 | 端点 | 说明 |
|:-----|:-----|:-----|
| `POST` | `/v1/chat/completions` | Chat Completions API |
| `POST` | `/v1/completions` | Legacy Completions API |
| `POST` | `/v1/embeddings` | Embeddings API |
| `GET` | `/v1/models` | 列出所有模型 |
| `GET` | `/v1/models/{id}` | 获取模型详情 |
| `GET` | `/health` | 健康检查 |
| `GET` | `/api/proxy/status` | 代理状态 |
| `GET/POST` | `/api/proxy/mapping` | 模型映射管理 |

## ⚙️ 配置说明

### 环境变量

| 变量 | 必填 | 默认值 | 说明 |
|:-----|:----:|:-------|:-----|
| `PROJECT_ID` | ✅ | - | Google Cloud 项目 ID |
| `LOCATION` | ❌ | `global` | API 区域 |
| `PROXY_HOST` | ❌ | `0.0.0.0` | 监听地址 |
| `PROXY_PORT` | ❌ | `8046` | 监听端口 |
| `API_KEY` | ❌ | - | API 密钥（留空不验证） |
| `DEFAULT_MODEL` | ❌ | `google/gemini-2.5-flash` | 默认模型 |

### 模型映射

支持智能通配符匹配：

```python
# 自动处理各种模型名称格式
"gemini-2.5-flash"        → "google/gemini-2.5-flash"
"gemini-2.5-flash-latest" → "google/gemini-2.5-flash"
"gemini-2.5-pro"          → "google/gemini-2.5-pro"
```

### 自定义映射

通过 API 动态添加映射：

```bash
curl -X POST http://localhost:8046/api/proxy/mapping \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "mapping": {
      "my-model": "google/gemini-2.5-pro"
    }
  }'
```

## 🐳 Docker 部署

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8046
CMD ["python", "app.py"]
```

```bash
docker build -t gembridge .
docker run -p 8046:8046 \
  -v ~/.config/gcloud:/root/.config/gcloud \
  -e PROJECT_ID=your-project-id \
  -e API_KEY=your-api-key \
  gembridge
```

## 🔧 开发

```bash
# 安装开发依赖
pip install -r requirements.txt

# 运行测试
python test_proxy.py

# 格式化代码
black app.py
```

## 📝 更新日志

### v2.0.0 - GemBridge

- ✨ 全新项目名称与品牌
- ✨ Gemini 3.x 系列模型支持
- 🚀 智能通配符模型路由
- 🔐 环境变量安全配置
- 📊 Embeddings API 支持

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m 'Add amazing feature'`)
4. 推送分支 (`git push origin feature/amazing-feature`)
5. 开启 Pull Request

## 📄 License

本项目采用 [MIT License](LICENSE) 开源协议。

## 🙏 致谢

- [Google Cloud](https://cloud.google.com/) - 强大的云计算平台
- [Google Vertex AI](https://cloud.google.com/vertex-ai) - 企业级 AI/ML 平台
- [Google Gemini](https://deepmind.google/technologies/gemini/) - 下一代多模态 AI 模型
- [OpenAI API Specification](https://platform.openai.com/docs/api-reference)

---

<p align="center">
  Made with ❤️ by the community
</p>

<p align="center">
  <a href="#-gembridge">⬆️ 回到顶部</a>
</p>

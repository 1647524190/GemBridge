"""
GemBridge - Gemini to OpenAI API Adapter
一行代码，让你的 OpenAI 应用无缝切换到 Google Gemini
"""

from flask import Flask, request, Response, jsonify, stream_with_context
from flask_cors import CORS
import openai
import json
import time
import uuid
import logging
import hashlib
from google.auth import default
from google.auth.transport.requests import Request
from typing import Optional, Generator, Dict, List, Any
import fnmatch
import os
import requests as http_requests

# 尝试加载 dotenv（可选依赖）
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ====== 配置部分 ======
PROJECT_ID = os.environ.get("PROJECT_ID")
LOCATION = os.environ.get("LOCATION", "global")
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "google/gemini-2.5-flash")

# 中转服务器配置
PROXY_HOST = os.environ.get("PROXY_HOST", "0.0.0.0")
PROXY_PORT = int(os.environ.get("PROXY_PORT", "8046"))
API_KEY = os.environ.get("API_KEY")

# ====== 模型映射配置 ======
# 基础映射为空，所有模型通过通配符映射处理
MODEL_MAPPING: Dict[str, str] = {}

# 通配符映射
WILDCARD_MAPPING: Dict[str, str] = {
    # Gemini 系列 - 支持带版本号的模型名称
    "gemini-3-flash-preview*": "google/gemini-3-flash-preview",
    "gemini-3-pro-image-preview*": "google/gemini-3-pro-image-preview",
    "gemini-3-pro-preview*": "google/gemini-3-pro-preview",
    "gemini-3-flash*": "google/gemini-3-flash-preview",
    "gemini-3-pro*": "google/gemini-3-pro-preview",
    "gemini-2.5-flash-lite-preview*": "google/gemini-2.5-flash-lite-preview-09-2025",
    "gemini-2.5-flash-preview*": "google/gemini-2.5-flash-preview-09-2025",
    "gemini-2.5-flash-lite*": "google/gemini-2.5-flash-lite",
    "gemini-2.5-pro*": "google/gemini-2.5-pro",
    "gemini-2.5-flash*": "google/gemini-2.5-flash",
    "gemini-2.0-flash-lite*": "google/gemini-2.0-flash-lite-001",
    "gemini-2.0-flash*": "google/gemini-2.0-flash-001",
    "gemini-1.5-pro*": "google/gemini-1.5-pro",
    "gemini-1.5-flash*": "google/gemini-1.5-flash",
    "gemini-pro*": "google/gemini-2.5-pro",
    "gemini-*": "google/gemini-2.5-flash",
}

# 用户自定义映射
custom_mapping: Dict[str, str] = {}

# ====== 日志配置 ======
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - [%(name)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("GeminiProxy")

# ====== Flask 应用 ======
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# 全局客户端
gemini_client: Optional[openai.OpenAI] = None
credentials = None


# ====== 初始化 ======
def init_gemini_client():
    """初始化 Gemini 客户端"""
    global gemini_client, credentials

    credentials, _ = default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    credentials.refresh(Request())

    api_host = "aiplatform.googleapis.com"
    if LOCATION != "global":
        api_host = f"{LOCATION}-aiplatform.googleapis.com"

    gemini_client = openai.OpenAI(
        base_url=f"https://{api_host}/v1/projects/{PROJECT_ID}/locations/{LOCATION}/endpoints/openapi",
        api_key=credentials.token,
    )
    logger.info(f"✓ Gemini 客户端初始化成功")
    logger.info(f"  项目: {PROJECT_ID}, 区域: {LOCATION}")


def refresh_token_if_needed():
    """检查并刷新 token"""
    global gemini_client, credentials

    if credentials and credentials.expired:
        logger.info("Token 已过期，正在刷新...")
        credentials.refresh(Request())
        gemini_client.api_key = credentials.token


# ====== 模型路由解析 ======
def wildcard_match(pattern: str, text: str) -> bool:
    """通配符匹配"""
    return fnmatch.fnmatch(text, pattern)


def resolve_model_route(original_model: str) -> str:
    """
    核心模型路由解析引擎
    优先级：用户自定义精确 > 用户自定义通配符 > 系统精确 > 系统通配符 > 直接传递
    """
    # 1. 用户自定义精确匹配
    if original_model in custom_mapping:
        return custom_mapping[original_model]

    # 2. 用户自定义通配符匹配（按特异性选择最佳匹配）
    best_match, best_specificity = None, -1
    for pattern, target in custom_mapping.items():
        if '*' in pattern and wildcard_match(pattern, original_model):
            specificity = len(pattern) - pattern.count('*')
            if specificity > best_specificity:
                best_match, best_specificity = target, specificity
    if best_match:
        return best_match

    # 3. 系统精确匹配
    if original_model in MODEL_MAPPING:
        return MODEL_MAPPING[original_model]

    # 4. 系统通配符匹配
    best_match, best_specificity = None, -1
    for pattern, target in WILDCARD_MAPPING.items():
        if wildcard_match(pattern, original_model):
            specificity = len(pattern) - pattern.count('*')
            if specificity > best_specificity:
                best_match, best_specificity = target, specificity
    if best_match:
        return best_match

    # 5. 如果已经是 Gemini 格式
    if original_model.startswith("google/"):
        return original_model
    if original_model.startswith("gemini"):
        return f"google/{original_model}"

    return DEFAULT_MODEL


def get_all_available_models() -> List[str]:
    """获取所有可用模型列表"""
    models = set(MODEL_MAPPING.keys())
    for key in custom_mapping.keys():
        if '*' not in key:
            models.add(key)
    models.update([
        "gemini-1.5-pro", "gemini-1.5-flash", "gemini-2.0-flash",
        "gemini-2.5-flash", "gemini-2.5-pro", "gemini-3-flash", "gemini-3-pro",
        "gpt-4", "gpt-4-turbo", "gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo",
    ])
    return sorted(list(models))


# ====== 认证 ======
def verify_api_key(auth_header: Optional[str]) -> bool:
    """验证 API Key"""
    if not API_KEY:
        return True

    token = None
    if auth_header:
        token = auth_header[7:] if auth_header.startswith("Bearer ") else auth_header
    if not token:
        token = request.headers.get('x-api-key') or request.headers.get('x-goog-api-key')

    return token == API_KEY


# ====== finish_reason 映射 ======
def map_finish_reason(gemini_reason: Optional[str]) -> str:
    """
    映射 Gemini finish reason 到 OpenAI 格式
    参考 Antigravity-Manager response.rs
    """
    if not gemini_reason:
        return "stop"
    mapping = {
        "STOP": "stop",
        "MAX_TOKENS": "length",
        "SAFETY": "content_filter",
        "RECITATION": "content_filter",
        "FINISH_REASON_UNSPECIFIED": "stop",
    }
    return mapping.get(gemini_reason, "stop")


# ====== 响应转换 ======
def create_openai_response(gemini_response: Any, model: str) -> Dict:
    """
    将 Gemini 响应转换为 OpenAI Chat Completion 格式
    参考 Antigravity-Manager response.rs 的 transform_openai_response
    """
    choice = gemini_response.choices[0] if gemini_response.choices else None
    message = choice.message if choice else None

    # 构建响应消息
    response_message: Dict[str, Any] = {
        "role": "assistant",
        "content": message.content if message else None,
    }

    # 处理 tool_calls（如果有）
    if message and hasattr(message, 'tool_calls') and message.tool_calls:
        tool_calls = []
        for tc in message.tool_calls:
            tool_calls.append({
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                }
            })
        response_message["tool_calls"] = tool_calls
        # 当有 tool_calls 时，content 可能为 null
        if not message.content:
            response_message["content"] = None

    # 处理 reasoning_content（思维模型）
    if message and hasattr(message, 'reasoning_content') and message.reasoning_content:
        response_message["reasoning_content"] = message.reasoning_content

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": response_message,
            "finish_reason": map_finish_reason(choice.finish_reason if choice else None),
        }],
        "usage": {
            "prompt_tokens": getattr(gemini_response.usage, 'prompt_tokens', 0) if gemini_response.usage else 0,
            "completion_tokens": getattr(gemini_response.usage, 'completion_tokens', 0) if gemini_response.usage else 0,
            "total_tokens": getattr(gemini_response.usage, 'total_tokens', 0) if gemini_response.usage else 0,
        }
    }


def stream_generator(gemini_stream: Any, model: str) -> Generator:
    """
    生成 OpenAI 兼容的 SSE 流式响应
    参考 Antigravity-Manager streaming.rs 的 create_openai_sse_stream
    """
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    created_ts = int(time.time())
    first_chunk = True
    emitted_tool_calls = set()

    try:
        for chunk in gemini_stream:
            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            delta = choice.delta if choice.delta else None
            finish_reason = map_finish_reason(choice.finish_reason) if choice.finish_reason else None

            # 构建 delta
            delta_obj: Dict[str, Any] = {}

            # 第一个块包含 role
            if first_chunk:
                delta_obj["role"] = "assistant"
                first_chunk = False

            # 处理内容
            if delta and delta.content:
                delta_obj["content"] = delta.content

            # 处理 reasoning_content（思维内容）
            if delta and hasattr(delta, 'reasoning_content') and delta.reasoning_content:
                # 先发送 reasoning_content chunk
                reasoning_chunk = {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "reasoning_content": delta.reasoning_content,
                        },
                        "finish_reason": None,
                    }]
                }
                yield f"data: {json.dumps(reasoning_chunk)}\n\n"

            # 处理 tool_calls
            if delta and hasattr(delta, 'tool_calls') and delta.tool_calls:
                for tc in delta.tool_calls:
                    # 生成稳定的 call_id 用于去重
                    call_key = f"{tc.function.name}:{tc.function.arguments}" if tc.function else str(tc.id)
                    if call_key in emitted_tool_calls:
                        continue
                    emitted_tool_calls.add(call_key)

                    call_id = tc.id or f"call_{hashlib.md5(call_key.encode()).hexdigest()[:16]}"

                    tool_call_chunk = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [{
                                    "index": 0,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments or "",
                                    }
                                }]
                            },
                            "finish_reason": None,
                        }]
                    }
                    yield f"data: {json.dumps(tool_call_chunk)}\n\n"

            # 发送正常内容 chunk
            if delta_obj or finish_reason:
                openai_chunk = {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": delta_obj,
                        "finish_reason": finish_reason,
                    }]
                }
                yield f"data: {json.dumps(openai_chunk)}\n\n"

    except Exception as e:
        logger.error(f"Stream error: {e}")
        error_chunk = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created_ts,
            "model": model,
            "choices": [],
            "error": {"type": "stream_error", "message": str(e)}
        }
        yield f"data: {json.dumps(error_chunk)}\n\n"

    yield "data: [DONE]\n\n"


# ====== 消息预处理 ======
def preprocess_messages(messages: List[Dict]) -> List[Dict]:
    """
    预处理消息：处理多模态内容、合并连续相同角色消息
    参考 Antigravity-Manager request.rs
    """
    processed = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")

        # 处理 developer 角色（映射到 system）
        if role == "developer":
            role = "system"

        # 处理多模态内容
        if isinstance(content, list):
            # 内容是数组格式（可能包含文本和图片）
            processed_content = []
            for part in content:
                if isinstance(part, dict):
                    part_type = part.get("type", "")
                    if part_type == "text":
                        processed_content.append({"type": "text", "text": part.get("text", "")})
                    elif part_type == "image_url":
                        image_url = part.get("image_url", {})
                        url = image_url.get("url", "") if isinstance(image_url, dict) else str(image_url)
                        processed_content.append({
                            "type": "image_url",
                            "image_url": {"url": url}
                        })
                else:
                    processed_content.append({"type": "text", "text": str(part)})

            processed.append({
                "role": role,
                "content": processed_content,
                **{k: v for k, v in msg.items() if k not in ["role", "content"]}
            })
        else:
            # 简单字符串内容
            processed.append({
                "role": role,
                "content": content,
                **{k: v for k, v in msg.items() if k not in ["role", "content"]}
            })

    return processed


# ====== API 路由 ======
@app.route('/v1/chat/completions', methods=['POST', 'OPTIONS'])
def chat_completions():
    """
    OpenAI 兼容的 Chat Completions 接口
    """
    if request.method == 'OPTIONS':
        return '', 204

    if not verify_api_key(request.headers.get('Authorization')):
        return jsonify({"error": {"message": "Invalid API key", "type": "invalid_request_error"}}), 401

    try:
        refresh_token_if_needed()

        data = request.json
        messages = data.get('messages', [])
        original_model = data.get('model', DEFAULT_MODEL)
        stream = data.get('stream', False)

        # 模型路由解析
        mapped_model = resolve_model_route(original_model)
        logger.info(f"Chat: {original_model} -> {mapped_model}, msgs: {len(messages)}, stream: {stream}")

        # 预处理消息
        processed_messages = preprocess_messages(messages)

        # 调试：检查是否包含图片
        for msg in processed_messages:
            if isinstance(msg.get("content"), list):
                for part in msg["content"]:
                    if part.get("type") == "image_url":
                        url = part.get("image_url", {}).get("url", "")
                        if url.startswith("data:"):
                            logger.info(f"  包含 base64 图片, 长度: {len(url)} 字符")
                        else:
                            logger.info(f"  包含 URL 图片: {url[:100]}...")

        # 构建请求参数
        request_params = {
            'model': mapped_model,
            'messages': processed_messages,
            'stream': stream,
        }

        # 添加可选参数
        optional_params = ['temperature', 'max_tokens', 'top_p', 'stop', 'n',
                           'tools', 'tool_choice', 'response_format']
        for param in optional_params:
            if param in data and data[param] is not None:
                request_params[param] = data[param]

        # 调用 Gemini API
        response = gemini_client.chat.completions.create(**request_params)

        # 返回响应
        if stream:
            return Response(
                stream_with_context(stream_generator(response, original_model)),
                mimetype='text/event-stream',
                headers={
                    'Cache-Control': 'no-cache',
                    'X-Accel-Buffering': 'no',
                    'Connection': 'keep-alive',
                    'X-Mapped-Model': mapped_model,
                }
            )
        else:
            result = create_openai_response(response, original_model)
            resp = jsonify(result)
            resp.headers['X-Mapped-Model'] = mapped_model
            return resp

    except openai.APIStatusError as e:
        logger.error(f"API error: {e.status_code} - {e.message}")
        return jsonify({
            "error": {"message": e.message, "type": "api_error", "code": e.status_code}
        }), e.status_code

    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": {"message": str(e), "type": "server_error"}}), 500


@app.route('/v1/completions', methods=['POST', 'OPTIONS'])
def completions():
    """Legacy Completions API"""
    if request.method == 'OPTIONS':
        return '', 204

    if not verify_api_key(request.headers.get('Authorization')):
        return jsonify({"error": {"message": "Invalid API key"}}), 401

    try:
        data = request.json
        prompt = data.get('prompt', '')

        if isinstance(prompt, list):
            prompt = '\n'.join(prompt)

        chat_data = {
            'model': data.get('model', DEFAULT_MODEL),
            'messages': [{'role': 'user', 'content': prompt}],
            'stream': data.get('stream', False),
        }

        for param in ['temperature', 'max_tokens', 'top_p', 'stop']:
            if param in data:
                chat_data[param] = data[param]

        with app.test_request_context(
            '/v1/chat/completions', method='POST',
            json=chat_data, headers=dict(request.headers)
        ):
            return chat_completions()

    except Exception as e:
        return jsonify({"error": {"message": str(e), "type": "server_error"}}), 500


@app.route('/v1/models', methods=['GET'])
def list_models():
    """列出可用模型"""
    models = [{
        "id": model_id,
        "object": "model",
        "created": 1706745600,
        "owned_by": "gemini-proxy",
        "permission": [],
        "root": model_id,
        "parent": None,
    } for model_id in get_all_available_models()]

    return jsonify({"object": "list", "data": models})


@app.route('/v1/models/<model_id>', methods=['GET'])
def get_model(model_id: str):
    """获取模型详情"""
    return jsonify({
        "id": model_id,
        "object": "model",
        "created": 1706745600,
        "owned_by": "gemini-proxy",
    })


# ====== Embeddings API ======
EMBEDDING_MODEL_MAPPING: Dict[str, str] = {
    "text-embedding-ada-002": "text-embedding-004",
    "text-embedding-3-small": "text-embedding-004",
    "text-embedding-3-large": "text-embedding-004",
    "text-embedding-004": "text-embedding-004",
    "gemini-embedding-001": "gemini-embedding-001",
}

def get_embedding_model(model: str) -> str:
    """解析 embedding 模型名称"""
    return EMBEDDING_MODEL_MAPPING.get(model, "text-embedding-004")


@app.route('/v1/embeddings', methods=['POST', 'OPTIONS'])
def embeddings():
    """
    OpenAI 兼容的 Embeddings 接口
    使用 Vertex AI 原生 API (非 OpenAI 兼容层)
    """
    if request.method == 'OPTIONS':
        return '', 204

    if not verify_api_key(request.headers.get('Authorization')):
        return jsonify({"error": {"message": "Invalid API key", "type": "invalid_request_error"}}), 401

    try:
        refresh_token_if_needed()

        data = request.json
        input_text = data.get('input', '')
        original_model = data.get('model', 'text-embedding-004')

        # 处理输入：可以是字符串或字符串数组
        if isinstance(input_text, str):
            texts = [input_text]
        else:
            texts = input_text

        mapped_model = get_embedding_model(original_model)
        logger.info(f"Embeddings: {original_model} -> {mapped_model}, inputs: {len(texts)}")

        # 构建 Vertex AI 原生 API 请求
        api_host = "aiplatform.googleapis.com"
        if LOCATION != "global":
            api_host = f"{LOCATION}-aiplatform.googleapis.com"

        url = f"https://{api_host}/v1/projects/{PROJECT_ID}/locations/{LOCATION}/publishers/google/models/{mapped_model}:predict"

        # 构建请求体
        instances = [{"content": text} for text in texts]
        payload = {"instances": instances}

        headers = {
            "Authorization": f"Bearer {credentials.token}",
            "Content-Type": "application/json",
        }

        response = http_requests.post(url, json=payload, headers=headers)

        if response.status_code != 200:
            error_msg = response.text
            logger.error(f"Embedding API error: {response.status_code} - {error_msg}")
            return jsonify({
                "error": {"message": error_msg, "type": "api_error", "code": response.status_code}
            }), response.status_code

        result = response.json()

        # 转换为 OpenAI 格式
        embeddings_data = []
        total_tokens = 0

        predictions = result.get("predictions", [])
        for idx, pred in enumerate(predictions):
            # Vertex AI 返回格式: {"embeddings": {"values": [...], "statistics": {...}}}
            embedding_obj = pred.get("embeddings", pred)
            values = embedding_obj.get("values", [])
            stats = embedding_obj.get("statistics", {})
            total_tokens += stats.get("token_count", 0)

            embeddings_data.append({
                "object": "embedding",
                "index": idx,
                "embedding": values,
            })

        return jsonify({
            "object": "list",
            "data": embeddings_data,
            "model": original_model,
            "usage": {
                "prompt_tokens": total_tokens,
                "total_tokens": total_tokens,
            }
        })

    except Exception as e:
        logger.error(f"Embedding error: {e}")
        return jsonify({"error": {"message": str(e), "type": "server_error"}}), 500


# ====== 管理接口 ======
@app.route('/api/proxy/mapping', methods=['GET', 'POST'])
def manage_mapping():
    """管理模型映射"""
    if not verify_api_key(request.headers.get('Authorization')):
        return jsonify({"error": "Unauthorized"}), 401

    global custom_mapping

    if request.method == 'GET':
        return jsonify({
            "custom_mapping": custom_mapping,
            "system_mapping": MODEL_MAPPING,
            "wildcard_mapping": WILDCARD_MAPPING,
        })

    try:
        data = request.json
        custom_mapping = data.get('mapping', {})
        logger.info(f"Custom mapping updated: {custom_mapping}")
        return jsonify({"status": "ok", "mapping": custom_mapping})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route('/api/proxy/status', methods=['GET'])
def proxy_status():
    """获取代理状态"""
    return jsonify({
        "status": "running",
        "project_id": PROJECT_ID,
        "location": LOCATION,
        "default_model": DEFAULT_MODEL,
    })


# ====== 健康检查 ======
@app.route('/health', methods=['GET'])
@app.route('/healthz', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({"status": "ok", "project": PROJECT_ID, "location": LOCATION})


# ====== 首页 ======
@app.route('/', methods=['GET'])
def index():
    """首页"""
    return jsonify({
        "name": "GemBridge",
        "description": "Google Cloud Vertex AI Gemini → OpenAI API Gateway",
        "version": "2.0.0",
        "powered_by": "Google Cloud Vertex AI",
        "features": [
            "OpenAI Chat Completions API 兼容",
            "流式响应 (SSE)",
            "Tool/Function 调用支持",
            "多模态 (图片) 支持",
            "模型映射 (精确 + 通配符)",
            "reasoning_content (思维模型)",
        ],
        "endpoints": {
            "chat": "/v1/chat/completions",
            "completions": "/v1/completions",
            "models": "/v1/models",
            "health": "/health",
            "mapping": "/api/proxy/mapping",
        },
        "links": {
            "google_cloud": "https://cloud.google.com/",
            "vertex_ai": "https://cloud.google.com/vertex-ai",
            "gemini": "https://deepmind.google/technologies/gemini/",
        },
        "usage": {
            "base_url": f"http://localhost:{PROXY_PORT}/v1",
            "api_key": API_KEY,
        }
    })


# ====== 启动 ======
def main():
    """启动服务器"""
    print("=" * 60)
    print("⚡ GemBridge - Google Cloud Vertex AI Gateway")
    print("   Gemini → OpenAI API Adapter")
    print("=" * 60)

    try:
        init_gemini_client()
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        print("\n请确保:")
        print("1. 已配置 Google Cloud 认证: gcloud auth application-default login")
        print("2. PROJECT_ID 已正确设置")
        print("3. 已启用 Vertex AI API")
        return

    print(f"\n✓ Google Cloud 配置:")
    print(f"  项目 ID: {PROJECT_ID}")
    print(f"  区域: {LOCATION}")

    print(f"\n✓ 服务器配置:")
    print(f"  监听地址: {PROXY_HOST}:{PROXY_PORT}")
    print(f"  API Key: {'已设置' if API_KEY else '未设置 (无需认证)'}")
    print(f"  默认模型: {DEFAULT_MODEL}")

    print(f"\n✓ 支持模型:")
    print(f"  - Google Gemini 系列 (via Vertex AI)")

    print(f"\n✓ 支持特性:")
    print(f"  - OpenAI Chat Completions API 兼容")
    print(f"  - 流式响应 (SSE)")
    print(f"  - Tool/Function 调用")
    print(f"  - 多模态 (图片)")
    print(f"  - 模型智能路由 (通配符匹配)")

    print(f"\n✓ 测试命令:")
    print(f"""
curl http://localhost:{PROXY_PORT}/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer {API_KEY or 'your-api-key'}" \\
  -d '{{"model": "gemini-2.5-flash", "messages": [{{"role": "user", "content": "Hello!"}}]}}'
""")

    print("=" * 60)
    print(f"服务器启动中... 访问 http://localhost:{PROXY_PORT}")
    print("=" * 60 + "\n")

    app.run(host=PROXY_HOST, port=PROXY_PORT, debug=False, threaded=True)


if __name__ == "__main__":
    main()

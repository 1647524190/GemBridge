"""
测试中转服务器的客户端示例
完整测试：基础对话、流式响应、多轮对话、Embeddings、图像输入、Tool调用
"""

import openai
import requests
import base64
import os
from pathlib import Path

# 尝试加载 .env 文件
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / '.env')
except ImportError:
    pass

# 从环境变量读取配置
API_KEY = os.environ.get("API_KEY", "sk-test-key")
PROXY_HOST = os.environ.get("PROXY_HOST", "localhost")
PROXY_PORT = os.environ.get("PROXY_PORT", "8046")
BASE_URL = f"http://{PROXY_HOST}:{PROXY_PORT}/v1"

# 配置客户端连接到中转服务器
client = openai.OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY
)

print("=" * 60)
print("测试 Vertex AI Gateway 中转服务器")
print(f"地址: {BASE_URL}")
print("=" * 60)


# ====== 测试1: 基础对话 ======
def test_basic_chat():
    print("\n【测试1: 基础对话】")
    try:
        response = client.chat.completions.create(
            model="gpt-4",  # 使用OpenAI模型名，会自动映射到Gemini
            messages=[
                {"role": "user", "content": "用一句话介绍Python"}
            ]
        )
        print(f"✓ 回答: {response.choices[0].message.content}")
        return True
    except Exception as e:
        print(f"✗ 失败: {e}")
        return False


# ====== 测试2: 流式响应 ======
def test_streaming():
    print("\n【测试2: 流式响应】")
    try:
        print("✓ 回答: ", end="", flush=True)
        stream = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "user", "content": "写一首关于代码的短诗，限制在50字以内"}
            ],
            stream=True
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                print(chunk.choices[0].delta.content, end="", flush=True)
        print()
        return True
    except Exception as e:
        print(f"\n✗ 失败: {e}")
        return False


# ====== 测试3: 多轮对话 ======
def test_multi_turn():
    print("\n【测试3: 多轮对话】")
    try:
        messages = [
            {"role": "system", "content": "你是一个友好的助手"},
            {"role": "user", "content": "我叫小明"},
            {"role": "assistant", "content": "你好小明！很高兴认识你。"},
            {"role": "user", "content": "我叫什么名字?"}
        ]

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages
        )
        print(f"✓ 回答: {response.choices[0].message.content}")
        return True
    except Exception as e:
        print(f"✗ 失败: {e}")
        return False


# ====== 测试4: Embeddings ======
def test_embeddings():
    print("\n【测试4: Embeddings】")
    try:
        # 测试单个文本
        response = client.embeddings.create(
            model="text-embedding-ada-002",
            input="Hello, world!"
        )
        embedding = response.data[0].embedding
        print(f"✓ 单文本 embedding 维度: {len(embedding)}")
        print(f"  前5个值: {embedding[:5]}")

        # 测试多个文本
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=["Hello", "World", "Test"]
        )
        print(f"✓ 多文本 embedding 数量: {len(response.data)}")
        print(f"  Token 使用: {response.usage.total_tokens}")
        return True
    except Exception as e:
        print(f"✗ 失败: {e}")
        return False


# ====== 测试5: 图像输入 (多模态) ======
def test_image_input():
    print("\n【测试5: 图像输入 (本地图片 demo.webp)】")
    try:
        # 读取本地 demo.webp 文件
        image_path = Path(__file__).parent / "demo.webp"
        if not image_path.exists():
            print(f"✗ 图片文件不存在: {image_path}")
            return False

        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "这张图片里有什么？简短描述。"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/webp;base64,{image_data}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=4096
        )
        print(f"✓ 图片描述: {response.choices[0].message.content}")
        return True
    except Exception as e:
        print(f"✗ 失败: {e}")
        return False


# ====== 测试6: Base64 图像输入 ======
def test_base64_image():
    print("\n【测试6: Base64 图像输入 (demo.webp 再次测试)】")
    try:
        # 使用同一个 demo.webp 但询问不同问题
        image_path = Path(__file__).parent / "demo.webp"
        if not image_path.exists():
            print(f"✗ 图片文件不存在: {image_path}")
            return False

        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "这张图片里有什么？简短描述。"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/webp;base64,{image_data}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=4096
        )
        print(f"✓ 回答: {response.choices[0].message.content}")
        return True
    except Exception as e:
        print(f"✗ 失败: {e}")
        return False


# ====== 测试7: Tool/Function 调用 ======
def test_tool_calling():
    print("\n【测试7: Tool/Function 调用】")
    try:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "获取指定城市的天气信息",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "城市名称，如：北京、上海"
                            },
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                                "description": "温度单位"
                            }
                        },
                        "required": ["city"]
                    }
                }
            }
        ]

        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "user", "content": "北京今天天气怎么样？"}
            ],
            tools=tools,
            tool_choice="auto"
        )

        message = response.choices[0].message
        if message.tool_calls:
            tc = message.tool_calls[0]
            print(f"✓ Tool 调用: {tc.function.name}")
            print(f"  参数: {tc.function.arguments}")
            return True
        else:
            print(f"✓ 直接回答: {message.content[:100]}...")
            return True
    except Exception as e:
        print(f"✗ 失败: {e}")
        return False


# ====== 测试8: 流式 Tool 调用 ======
def test_streaming_tool_call():
    print("\n【测试8: 流式 Tool 调用】")
    try:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": "计算数学表达式",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {
                                "type": "string",
                                "description": "数学表达式"
                            }
                        },
                        "required": ["expression"]
                    }
                }
            }
        ]

        stream = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "user", "content": "计算 123 * 456"}
            ],
            tools=tools,
            stream=True
        )

        tool_name = ""
        tool_args = ""
        content = ""

        for chunk in stream:
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta.content:
                    content += delta.content
                if hasattr(delta, 'tool_calls') and delta.tool_calls:
                    for tc in delta.tool_calls:
                        if tc.function.name:
                            tool_name = tc.function.name
                        if tc.function.arguments:
                            tool_args += tc.function.arguments

        if tool_name:
            print(f"✓ 流式 Tool: {tool_name}")
            print(f"  参数: {tool_args}")
        elif content:
            print(f"✓ 流式回答: {content[:100]}...")
        return True
    except Exception as e:
        print(f"✗ 失败: {e}")
        return False


# ====== 测试9: developer 角色 (映射到 system) ======
def test_developer_role():
    print("\n【测试9: developer 角色映射】")
    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "developer", "content": "你必须用英文回答"},
                {"role": "user", "content": "你好"}
            ]
        )
        print(f"✓ 回答 (应为英文): {response.choices[0].message.content}")
        return True
    except Exception as e:
        print(f"✗ 失败: {e}")
        return False


# ====== 测试10: 列出模型 ======
def test_list_models():
    print("\n【测试10: 列出可用模型】")
    try:
        models = client.models.list()
        model_ids = [m.id for m in models.data]
        print(f"✓ 可用模型数量: {len(model_ids)}")
        print(f"  示例: {model_ids[:5]}...")
        return True
    except Exception as e:
        print(f"✗ 失败: {e}")
        return False


# ====== 测试11: Legacy Completions API ======
def test_legacy_completions():
    print("\n【测试11: Legacy Completions API】")
    try:
        import requests
        response = requests.post(
            "http://localhost:8000/v1/completions",
            headers={
                "Authorization": "Bearer sk-custom-key-12345",
                "Content-Type": "application/json"
            },
            json={
                "model": "gpt-3.5-turbo",
                "prompt": "Say hello in Chinese:",
                "max_tokens": 50
            }
        )
        result = response.json()
        if "choices" in result:
            print(f"✓ 回答: {result['choices'][0]['message']['content']}")
            return True
        else:
            print(f"✗ 响应: {result}")
            return False
    except Exception as e:
        print(f"✗ 失败: {e}")
        return False


# ====== 测试12: 参数传递 (temperature, max_tokens) ======
def test_parameters():
    print("\n【测试12: 参数传递测试】")
    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "user", "content": "随机生成一个1-100的数字"}
            ],
            temperature=1.0,
            max_tokens=20,
            top_p=0.9
        )
        print(f"✓ 回答: {response.choices[0].message.content}")
        print(f"  finish_reason: {response.choices[0].finish_reason}")
        return True
    except Exception as e:
        print(f"✗ 失败: {e}")
        return False


# ====== 运行所有测试 ======
def run_all_tests():
    tests = [
        # ("基础对话", test_basic_chat),
        # ("流式响应", test_streaming),
        # ("多轮对话", test_multi_turn),
        # ("Embeddings", test_embeddings),
        ("图像输入 (URL)", test_image_input),
        ("Base64 图像", test_base64_image),
        # ("Tool 调用", test_tool_calling),
        # ("流式 Tool", test_streaming_tool_call),
        # ("developer 角色", test_developer_role),
        # ("列出模型", test_list_models),
        # ("Legacy Completions", test_legacy_completions),
        # ("参数传递", test_parameters),
    ]

    results = []
    for name, test_func in tests:
        try:
            success = test_func()
            results.append((name, success))
        except Exception as e:
            print(f"✗ {name} 异常: {e}")
            results.append((name, False))

    # 打印汇总
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)

    passed = sum(1 for _, s in results if s)
    failed = sum(1 for _, s in results if not s)

    for name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"  {status}: {name}")

    print("-" * 60)
    print(f"通过: {passed}/{len(results)}, 失败: {failed}/{len(results)}")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()

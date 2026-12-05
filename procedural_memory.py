"""プロシージャルメモリ: エージェントの「振る舞い方（プロンプト）」を記憶として更新する。

ユーザーフィードバックを受けてシステムプロンプトを段階的に改善していく。
LangMem の create_prompt_optimizer を使う。
"""

import litellm
from langchain_core.messages import AIMessage, HumanMessage
from langchain_litellm import ChatLiteLLM
from langmem import create_prompt_optimizer

litellm.modify_params = True

llm = ChatLiteLLM(model="openai/gpt-5-mini")
optimizer = create_prompt_optimizer(
    "anthropic:claude-sonnet-4-6",
    kind="prompt_memory",
)

initial_prompt = "あなたは丁寧なアシスタントです。質問に答えてください。"

# 過去のフィードバック付き会話
trajectories = [
    (
        [
            HumanMessage(content="プログラミングの質問があります"),
            AIMessage(content="どのような質問ですか？お気軽にどうぞ"),
        ],
        {"feedback": "もっとコード例を示してほしかった"},
    ),
    (
        [
            HumanMessage(content="JSONのパースについて"),
            AIMessage(content="Pythonでは json モジュールを使います。"),
        ],
        {"feedback": "実際のコード例があると助かる"},
    ),
]

# プロンプトをフィードバックを反映して最適化
better_prompt = optimizer.invoke({"trajectories": trajectories, "prompt": initial_prompt})
print("=== 最適化前のプロンプト ===")
print(initial_prompt)
print("\n=== 最適化後のプロンプト ===")
print(better_prompt)

# 最適化後のプロンプトで実際に応答してみる
response = llm.invoke(
    [
        {"role": "system", "content": str(better_prompt)},
        {"role": "user", "content": "JSONのパースを教えてください"},
    ]
)
print("\n=== 最適化後のプロンプトでの応答 ===")
print(response.content)

"""エピソディックメモリ: 過去の会話エピソードを丸ごと記憶し、類似シーンで参照する。

「以前ユーザーが似た質問をしたとき、どう答えたか」を記憶として残す。
ここでは LangMem の ReflectionExecutor を使って会話終了後に
バックグラウンドで記憶を抽出する例を示す。
"""

import litellm
from langchain_core.messages import HumanMessage
from langchain_litellm import ChatLiteLLM
from langgraph.store.memory import InMemoryStore
from langmem import ReflectionExecutor, create_memory_store_manager

litellm.modify_params = True

llm = ChatLiteLLM(model="openai/gpt-5-mini")

store = InMemoryStore(
    index={"dims": 1536, "embed": "openai:text-embedding-3-small"},
)

# create_memory_store_manager は会話メッセージから自動で記憶を抽出する
manager = create_memory_store_manager(
    "anthropic:claude-sonnet-4-6",
    namespace=("episodes", "{user_id}"),
    instructions=(
        "ユーザーの質問の傾向や、どのように答えると喜ばれたか、といったエピソードを記憶として抽出してください。"
    ),
)

# ReflectionExecutor: 会話の後ろでバックグラウンドに記憶抽出を走らせる
reflection = ReflectionExecutor(manager, store=store)


def turn(messages: list, user_id: str) -> str:
    """1ターンの会話を実行し、その後エピソードを抽出する。"""
    response = llm.invoke(messages)
    new_messages = [*messages, response]

    # バックグラウンドでエピソード抽出を依頼
    config = {"configurable": {"user_id": user_id}}
    reflection.submit(
        {"messages": new_messages},
        config=config,
        after_seconds=0,
    )
    return str(response.content)


# サンプル会話
messages = [HumanMessage(content="Pythonでリスト内包表記を簡潔に書く方法を教えてください")]
ans = turn(messages, "alice")
print("AI:", ans[:200])

# 背景で動いている記憶抽出ジョブが完了するまで待つ
# wait=True でキュー内の全ジョブの完了を待ってからシャットダウンする
reflection.shutdown(wait=True)

items = store.search(("episodes", "alice"))
print(f"\n抽出されたエピソード: {len(items)} 件")
for item in items[:3]:
    print(f"  - {item.value}")

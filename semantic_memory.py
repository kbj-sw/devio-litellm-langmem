"""セマンティックメモリ: ユーザーに関する事実をベクトル検索で取り出す。

LangMem の create_memory_store_manager / create_search_memory_tool を使い、
会話から自動的に事実を抽出してストアに保存し、関連時に検索する。
"""

from langchain.agents import create_agent
from langchain_litellm import ChatLiteLLM
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langmem import create_manage_memory_tool, create_search_memory_tool

# ストアと checkpointer
# Store: 長期記憶（スレッド横断）
# Checkpointer: 短期記憶（スレッド内の会話履歴）
store = InMemoryStore(
    index={"dims": 1536, "embed": "openai:text-embedding-3-small"},
)
checkpointer = InMemorySaver()

llm = ChatLiteLLM(model="openai/gpt-5-mini")

# LangMem の標準ツール: 記憶の保存と検索
# namespace で「誰の記憶か」を指定する
NAMESPACE = ("memories", "{user_id}")
agent = create_agent(
    model=llm,
    tools=[
        create_manage_memory_tool(namespace=NAMESPACE),
        create_search_memory_tool(namespace=NAMESPACE),
    ],
    system_prompt=(
        "ユーザーに関する重要な事実は manage_memory で保存し、"
        "次回以降の会話で必要なら search_memory で検索して活用してください。"
    ),
    checkpointer=checkpointer,
    store=store,
)


def chat(user_id: str, text: str) -> str:
    config = {"configurable": {"thread_id": user_id, "user_id": user_id}}
    result = agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        config=config,
    )
    return str(result["messages"][-1].content)


# 1日目: ユーザーが好みを伝える
print("=== Day 1 ===")
print("AI:", chat("alice", "私はマグロが好きです。アレルギーはエビです。"))

# 2日目: 別スレッドで好みを参照する（Checkpointerは短期なので参照できないが、Storeから検索される）
print("\n=== Day 2（新スレッド） ===")
config = {"configurable": {"thread_id": "alice-day2", "user_id": "alice"}}
result = agent.invoke(
    {"messages": [{"role": "user", "content": "今日のおすすめのお寿司を教えてください"}]},
    config=config,
)
print("AI:", result["messages"][-1].content)

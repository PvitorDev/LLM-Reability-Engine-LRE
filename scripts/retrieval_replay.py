import json
from pathlib import Path

from lre import ContextManager, ContextPolicy, InsufficientContextError
from lre.core.models import Message, MessageRole
from scripts.context_quality import questions, verify

EVIDENCE = Path(__file__).resolve().parents[1] / "docs/evidence/validation-context-quality.json"


def replay() -> tuple[int, int]:
    data = json.loads(EVIDENCE.read_text(encoding="utf8"))
    verify(data)
    documents = data["docs"]
    manager = ContextManager(
        lambda msgs: sum(len(m.content.split()) + 4 for m in msgs), additive_tokens=True
    )
    manager.create_session("demo", "diary")
    indices = {
        manager.append("demo", "diary", Message(role=MessageRole.USER, content=text)): i
        for i, text in enumerate(documents)
    }
    policy = ContextPolicy(initial_tokens=24)
    print("LRE   /   OFFLINE EVIDENCE RETRIEVAL   /   NO MODEL CALLS")
    print("249 records   |   no pinned facts   |   one question per window")
    print("ID   STATUS    BUDGET    SELECTED RECORDS    QUESTION")
    passed = blocked = 0
    for number, item in enumerate(questions(len(documents)), 1):
        try:
            window = manager.retrieve("demo", "diary", item.text, max_tokens=180, policy=policy)
        except InsufficientContextError:
            if item.sources:
                raise
            blocked += 1
            print(f"{number:02}   BLOCKED   -         -                   {item.text}")
            continue
        selected = [indices[key] for key in window.selected_message_ids]
        if not item.sources or not set(item.sources) <= set(selected):
            raise ValueError(f"Source mismatch on question {number}")
        if window.retrieval is None or not window.retrieval.quality.valid:
            raise ValueError("Failed context quality checks")
        passed += 1
        records = ",".join(f"{i + 1:03}" for i in selected)
        print(
            f"{number:02}   FOUND     24->{window.retrieval.budget:<4}  {records:<19} {item.text}"
        )
    print(f"Sources recovered: {passed}/9   |   Expected blocks: {blocked}/1")
    print("Budgets in word-based units. This measures retrieval, not answer accuracy.")
    return passed, blocked


if __name__ == "__main__":
    replay()

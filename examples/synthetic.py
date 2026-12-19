import json
from datetime import datetime, timezone
from pathlib import Path


def sample():
    conversations = []
    for month in range(1, 7):
        for topic, prompts in [
            (
                "Garden",
                [
                    "When should I plant tomatoes?"
                    if month % 2
                    else "What is the best time to plant tomatoes?",
                    "Why are the tomato leaves yellow?",
                    "How do I check soil moisture?",
                ],
            ),
            (
                "Travel",
                [
                    "Which rail pass is cheaper?",
                    "Should I book the train now?",
                    "Are you sure the train ticket is refundable?",
                ],
            ),
            (
                "Photography",
                [
                    "Which lens is best for portraits?",
                    "Should I rent a camera?",
                    "Can you verify the rental cost?",
                ],
            ),
        ]:
            time = datetime(2025, month, 10, tzinfo=timezone.utc).timestamp()
            mapping = {}
            parent = None
            for index, prompt in enumerate(prompts):
                for role, text in [
                    ("user", prompt),
                    ("assistant", "Synthetic reply for context."),
                ]:
                    key = str(len(mapping))
                    mapping[key] = dict(
                        parent=parent,
                        message=dict(
                            author=dict(role=role),
                            content=dict(parts=[text]),
                            create_time=time + len(mapping),
                        ),
                    )
                    parent = key
            conversations.append(
                dict(
                    id=f"{topic}-{month}",
                    title=f"{topic} · {month}",
                    mapping=mapping,
                    current_node=parent,
                )
            )
    return conversations


if __name__ == "__main__":
    Path(__file__).with_name("sample.json").write_text(json.dumps(sample()))

"""Build examples/demo.json, a larger fictional archive with a known topic per conversation.

Everything here is invented. The topic is the first part of each conversation id, which
lets tests/evaluate.py score the clustering. Run: python examples/demo.py
"""

import json
import random
from datetime import datetime, timezone
from pathlib import Path

# topic: (first month, last month, prompts)
TOPICS = {
    "garden": (0, 17, [
        "Why are my tomato leaves turning yellow?",
        "What makes tomato leaves go yellow?",
        "How often should I water basil in a pot?",
        "Which compost is better for raised beds?",
        "When should I plant garlic?",
        "Aphids are all over my roses, what can I spray?",
        "How do I check soil moisture without a meter?",
        "Plan a small vegetable bed for a shady garden",
    ]),
    "travel": (2, 14, [
        "Which rail pass is cheaper for two weeks in Japan?",
        "Is the rail pass worth it for a two week trip to Japan?",
        "Plan a four day itinerary for Lisbon",
        "Should I book the night train or fly to Vienna?",
        "Are you sure the train ticket is refundable?",
        "What should I pack for a hiking trip in Norway?",
        "Find a quiet neighbourhood to stay in near Kyoto station",
        "How early do I need to be at the airport for an international flight?",
    ]),
    "python": (0, 17, [
        "Why does my pandas merge create duplicate rows?",
        "My pandas merge is producing duplicated rows, why?",
        "Fix this Python error: list index out of range",
        "How do I read a large CSV in chunks with pandas?",
        "Explain Python decorators with a simple example",
        "Write a Python script that renames files by date",
        "Should I use a dataclass or a dictionary here?",
        "How do I mock an API call in pytest?",
    ]),
    "cooking": (0, 17, [
        "How long should I roast chicken thighs?",
        "How long do chicken thighs need in the oven?",
        "What can I use instead of buttermilk in pancakes?",
        "Why is my sourdough bread so dense?",
        "Give me a quick lentil soup recipe",
        "Which flour is best for pizza dough?",
        "Can I freeze cooked rice safely?",
        "Plan five vegetarian dinners for this week",
    ]),
    "career": (5, 17, [
        "Rewrite my CV summary for a data analyst role",
        "How do I answer the salary expectations question in an interview?",
        "What should I say when an interviewer asks about salary?",
        "Draft a cover letter for a junior analyst job",
        "Should I accept the job offer or negotiate?",
        "Give me mock interview questions for a product analyst",
        "How do I explain a career gap on my CV?",
        "Is it worth getting a certificate to change career?",
    ]),
    "fitness": (3, 12, [
        "Build a beginner strength training programme for three days a week",
        "How do I fix my squat form?",
        "Why do my knees hurt after running?",
        "What causes knee pain after a run?",
        "Should I do cardio before or after weights?",
        "How much protein do I need to build muscle?",
        "Plan a ten week training schedule for a 10k race",
        "Which stretches help tight hamstrings?",
    ]),
    "spanish": (6, 17, [
        "Explain the difference between ser and estar",
        "When do I use ser and when do I use estar?",
        "Correct my Spanish sentence: yo soy cansado",
        "How do I practise Spanish listening every day?",
        "Give me ten common Spanish verbs in the past tense",
        "Translate this paragraph into Spanish",
        "What is the subjunctive in Spanish?",
        "Quiz me on Spanish food vocabulary",
    ]),
    "photography": (0, 9, [
        "Which lens is best for portraits?",
        "What is a good lens for portrait photos?",
        "How do I photograph the night sky without blur?",
        "Explain aperture and shutter speed simply",
        "Should I shoot in RAW or JPEG?",
        "Why are my indoor photos so grainy?",
        "Should I rent a camera before buying one?",
        "How do I edit a flat photo in Lightroom?",
    ]),
    "budget": (8, 17, [
        "Help me build a monthly budget spreadsheet",
        "How much should I keep in an emergency fund?",
        "What size should my emergency savings be?",
        "Compare a fixed rate and a variable rate mortgage",
        "Should I pay off my loan early or save?",
        "Why did my credit score drop?",
        "Explain compound interest with an example",
        "Which expenses should I cut first?",
    ]),
}
FOLLOW_UPS = [
    "continue", "yes please", "can you explain that more simply?", "are you sure?",
    "make it shorter", "no em dashes please", "shorter", "thanks, what next?", "why?", "ok", "give me another example",
]
NOTES = [
    "I finally finished it and it went well",
    "I keep making the same mistake here",
    "I wish I had started this earlier",
    "I always forget this step",
    "I managed to get it working today",
]


def demo(seed=11, size=260):
    rng = random.Random(seed)
    out = []
    for number in range(size):
        month = rng.randrange(18)
        topic = rng.choice([t for t, (a, b, _) in TOPICS.items() if a <= month <= b])
        prompts = rng.sample(TOPICS[topic][2], rng.choice([1, 2, 2, 3, 3, 4]))
        turns = []
        for prompt in prompts:
            turns.append(prompt)
            if rng.random() < 0.3:
                turns.append(rng.choice(FOLLOW_UPS))
        if rng.random() < 0.12:
            turns.append(rng.choice(NOTES))
        start = datetime(
            2024 + month // 12, month % 12 + 1, rng.randint(1, 28), 12, tzinfo=timezone.utc
        ).timestamp()
        mapping, parent = {}, None
        for turn in turns:
            for role, text in [
                ("user", turn),
                ("assistant", "This is a placeholder reply in a fictional conversation."),
            ]:
                key = str(len(mapping))
                mapping[key] = dict(
                    parent=parent,
                    message=dict(
                        author=dict(role=role),
                        content=dict(parts=[text]),
                        create_time=start + 60 * len(mapping),
                    ),
                )
                parent = key
        out.append(dict(
            id=f"{topic}-{number}",
            title=prompts[0].rstrip("?")[:60],
            mapping=mapping,
            current_node=parent,
        ))
    return out


if __name__ == "__main__":
    Path(__file__).with_name("demo.json").write_text(json.dumps(demo()), encoding="utf-8")

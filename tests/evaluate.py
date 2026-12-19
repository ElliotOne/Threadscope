"""Score clustering on the fictional demo archive, whose topics are known.

Run: python tests/evaluate.py [--semantic]
Agreement is the adjusted Rand index: 1 is a perfect match and 0 is chance.
Purity is homogeneity: 1 means no theme mixes two real topics.
"""

import sys
from collections import Counter
from pathlib import Path

from sklearn.metrics import adjusted_rand_score, homogeneity_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.demo import TOPICS, demo  # noqa: E402
from threadscope.mining import analyse  # noqa: E402

if __name__ == "__main__":
    semantic = "--semantic" in sys.argv
    truth = [c["id"].split("-")[0] for c in demo()]
    for name, options in [
        ("default", {}),
        (f"topics={len(TOPICS)}", dict(topics=len(TOPICS))),
        ("density=8", dict(density=8)),
    ]:
        r = analyse(ROOT / "examples" / "demo.json", semantic=semantic, **options)
        real = [truth[row["thread"]] for row in r["rows"]]
        found = [row["topic"] for row in r["rows"]]
        sizes = Counter(found)
        loose = sizes.pop("Unassigned", 0)
        pure = sum(
            len({truth[r["rows"][i]["thread"]] for i in g["hits"]}) == 1
            for g in r["questions"]
        )
        print(
            f"{name:10} themes {len(sizes):3}"
            f"  agreement {adjusted_rand_score(real, found):.2f}"
            f"  purity {homogeneity_score(real, found):.2f}"
            f"  largest {max(sizes.values(), default=0) / len(found):.0%}"
            f"  unassigned {loose / len(found):.0%}"
            f"  question groups {len(r['questions'])} ({pure} single-topic)"
        )

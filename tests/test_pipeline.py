import json
import socket
import tempfile
import unittest
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from examples.demo import demo
from examples.synthetic import sample
from threadscope.__main__ import app_for, check_port, saved_report
from threadscope.ingest import branch, clean, load
from threadscope.mining import (
    CORRECTIONS,
    analyse,
    corrections,
    intent,
    reflections,
    repeated,
    sequences,
    unlinked,
)


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name) / "data.json"
        self.data = sample()
        self.p.write_text(json.dumps(self.data))

    def test_roles(self):
        threads, rows, _ = load(self.p)
        self.assertEqual(len(rows), 54)
        self.assertEqual(len(threads[0]["messages"]), 6)
        self.assertFalse(any("Synthetic" in r["text"] for r in rows))

    def test_branch(self):
        c = self.data[0]
        c["current_node"] = "1"
        self.assertEqual(len(branch(c)), 2)
        c["mapping"]["0"]["parent"] = "1"
        self.assertEqual(branch(c), [])

    def test_zip(self):
        with zipfile.ZipFile(self.p, "w") as z:
            for i in range(2):
                z.writestr(f"data/conversations-{i}.json", json.dumps(self.data))
            z.writestr("../irrelevant.json", "bad")
        self.assertEqual(load(self.p)[2]["duplicate"], 18)

    def test_filter(self):
        self.data[0]["mapping"]["0"]["message"]["content"]["parts"] = ["x" * 1300]
        self.p.write_text(json.dumps(self.data))
        self.assertEqual(len(load(self.p)[1]), 53)
        self.assertEqual(len(load(self.p, True)[1]), 54)

    def test_no_crossing(self):
        self.assertFalse(
            sequences(
                [
                    dict(thread=t, turn=n, intent="Compare", day="unknown")
                    for t in range(3)
                    for n in [1, 3]
                ]
            )
        )

    def test_pipeline(self):
        r = analyse(self.p, topics=5)
        self.assertEqual(len(r["months"]), 6)
        self.assertIn(
            "Compare → Decide → Verify",
            [g["label"] for g in r["sequences"] if g["threads"] == 12],
        )
        self.assertEqual(r["questions"][0]["threads"], 6)
        self.assertEqual(sum(len(g["hits"]) for g in r["topics"]), 54)

    def test_auth(self):
        c = TestClient(app_for({"ok": 1}, "secret"))
        self.assertEqual(c.get("/api/report").status_code, 403)
        self.assertEqual(
            c.get("/api/report", headers={"Authorization": "Bearer secret"}).json(),
            {"ok": 1},
        )
        self.assertEqual(
            c.get("/", headers={"host": "untrusted.test"}).status_code, 400
        )

    def test_single(self):
        self.data[0]["current_node"] = "0"
        self.p.write_text(json.dumps(self.data[:1]))
        self.assertEqual(analyse(self.p)["questions"], [])

    def test_reflection(self):
        self.assertEqual(
            reflections([dict(text="I finally finished it", thread=1, day="unknown")])[
                0
            ]["hits"],
            [0],
        )

    def test_density(self):
        r = analyse(self.p, density=3)
        self.assertGreater(len(r["topics"]), 1)
        self.assertNotIn("Unassigned", str([g["label"] for g in r["paths"]]))

    def test_folder(self):
        folder = self.p.parent / "export"
        folder.mkdir()
        (folder / "conversations-000.json").write_text(json.dumps(self.data[:9]))
        (folder / "conversations-001.json").write_text(json.dumps(self.data[9:]))
        (folder / "shared_conversations.json").write_text("[{}]")
        self.assertEqual(len(load(folder)[1]), 54)

    def test_saved_report(self):
        report = analyse(self.p, topics=3)
        path = self.p.with_name("report.json")
        path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        self.assertEqual(saved_report(path), report)
        self.assertIsNone(saved_report(self.p))

    def test_port_in_use(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            with self.assertRaises(ValueError):
                check_port(s.getsockname()[1])

    def test_intent_matches_whole_words(self):
        self.assertEqual(intent("Tomato plants on planet Mars"), "Other")
        self.assertEqual(intent("Plan my week"), "Plan")

    def test_theme_shifts_change_theme(self):
        for g in analyse(self.p, topics=3)["paths"]:
            steps = g["label"].split(" → ")
            self.assertFalse(any(a == b for a, b in zip(steps, steps[1:])))

    def test_generic_follow_ups(self):
        rows = [dict(text="Are you sure?", thread=t, day="unknown") for t in range(3)]
        self.assertEqual(repeated(rows, None, 0.65), [])

    def test_follow_up_joins_previous_theme(self):
        self.p.write_text(json.dumps(demo()))
        rows = analyse(self.p, topics=14)["rows"]
        pairs = [
            (a["topic"], b["topic"])
            for a, b in zip(rows, rows[1:])
            if b["text"] == "continue" and a["thread"] == b["thread"]
        ]
        self.assertGreater(len(pairs), 5)
        self.assertGreater(sum(a == b for a, b in pairs) / len(pairs), 0.9)

    def test_links_are_not_words(self):
        self.assertEqual(unlinked("Seen www.example.com/a?b=1?"), "Seen  ?")
        self.assertEqual(unlinked("No links here"), "No links here")
        link = "https://example.com/fix-error?id="
        data = demo()
        for n, c in enumerate(data):
            for node in c["mapping"].values():
                m = node.get("message") or {}
                if (m.get("author") or {}).get("role") == "user":
                    m["content"]["parts"].append(link + str(n))
        self.p.write_text(json.dumps(data))
        linked = analyse(self.p, topics=9)
        self.p.write_text(json.dumps(demo()))
        plain = analyse(self.p, topics=9)
        self.assertIn(link, linked["rows"][0]["text"])
        for field in ("topics", "sequences", "reflections"):
            self.assertEqual(linked[field], plain[field])
        self.assertEqual(
            [g["hits"] for g in linked["questions"]],
            [g["hits"] for g in plain["questions"]],
        )

    def test_bare_link(self):
        parts = self.data[0]["mapping"]["0"]["message"]["content"]["parts"]
        parts[0] = "https://example.com/a?b=1"
        self.p.write_text(json.dumps(self.data))
        row = analyse(self.p, topics=5)["rows"][0]
        self.assertEqual((row["topic"], row["intent"]), ("Unassigned", "Other"))

    def test_chatgpt_markup(self):
        def tag(*fields):
            return "\ue200" + "\ue202".join(fields) + "\ue201"

        for raw, shown in [
            ("Fact." + tag("cite", "turn0search1", "turn0search2"), "Fact."),
            ("Try " + tag("entity", '["company","Acme","a maker"]') + ".", "Try Acme."),
            (tag("url", "Docs", "https://example.com"), "Docs https://example.com"),
            (tag("writing", '{"title":"A","content":"Line\ntwo"}'), "Line\ntwo"),
            (tag("memcite") + "Hi", "Hi"),
            ("Cut off \ue200cite\ue202turn0", "Cut off "),
            ("\uf0b7 bullet", "\uf0b7 bullet"),
        ]:
            self.assertEqual(clean(raw), shown)

    def test_corrections(self):
        def found(*texts):
            rows = [dict(text=s, thread=t, day="unknown") for s in texts for t in (1, 2)]
            return [g["label"] for g in corrections(rows)]

        long = "A pasted post about many things. " * 10
        for text, name in [
            ("no em dash", "No em dashes"),
            ("Please remove the em-dashes", "No em dashes"),
            (long + "Write a post, no em dashes", "No em dashes"),
            ("a bit shorter", "Make it shorter"),
            ("This is too long", "Make it shorter"),
            ("better, more human written", "Sound human"),
            ("Don\u2019t change my wording", "Keep my own words"),
            ("no emojies", "No emojis"),
            ("are you sure?", "Check your facts"),
            ("That's not what I asked", "Do what I asked"),
        ]:
            self.assertEqual(found(text), [name], text)
        for text in [
            "What is an em dash?",
            "A few emojis are fine",
            "I stayed too long at that job",
            "To be honest, I liked it",
            "How do I write a book?",
            long + "This makes your code shorter",
        ]:
            self.assertEqual(found(text), [], text)
        self.assertEqual(len({c[0] for c in CORRECTIONS}), len(CORRECTIONS))

    def test_corrections_need_two_conversations(self):
        rows = [dict(text="shorter", thread=1, day="unknown")] * 3
        self.assertEqual(corrections(rows), [])
        rows.append(dict(text="shorter", thread=2, day="unknown"))
        group = corrections(rows)[0]
        self.assertEqual((len(group["hits"]), group["threads"]), (4, 2))
        self.assertTrue(group["fix"])

    def test_no_catch_all_theme(self):
        self.p.write_text(json.dumps(demo()))
        r = analyse(self.p, topics=20)
        self.assertLess(max(len(g["hits"]) for g in r["topics"]), len(r["rows"]) / 3)

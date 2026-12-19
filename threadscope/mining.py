import os
import re
from collections import Counter, defaultdict

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .ingest import load

MODEL = "BAAI/bge-small-en-v1.5"

# First match wins, so specific requests come before general question words.
RULES = [
    ("Verify", r"are you sure|double.check|verify|is (?:that|this) (?:right|correct|true)|100%"),
    ("Fix", r"fix|error|bug|debug|broken|(?:not|isn.t|doesn.t|won.t) work(?:ing)?|fails?"),
    ("Revise", r"rewrite|reword|rephrase|grammar|proofread|shorten|shorter|improve|edit|correct (?:my|this)"),
    ("Compare", r"which|better|best|compare|versus|vs|difference between|cheaper"),
    ("Decide", r"should i|should we|worth|decide"),
    ("Explain", r"why|explain|understand|how does|what (?:is|are|does)|meaning"),
    ("Plan", r"how (?:can|do|to|should)|steps|plan|itinerary|schedule|roadmap"),
    ("Create", r"write|draft|create|generate|build|make (?:me|a|an)|give me|translate"),
]

# Requests people repeat to ChatGPT, each with an instruction that covers it for good.
# Patterns look for the request, not the topic, so "what is an em dash?" does not count.
# Long messages are often pasted text that only mentions these words. They are searched
# for the explicit "no ..." rules alone.
SHORT = 200
NOT = (
    r"\b(?:no|not|don.?t|never|without|remove|removing|avoid|stop|drop|delete|get rid of"
    r"|replace|fewer|less)\b[^.,!?\n]{0,40}?"
)
CORRECTIONS = [
    (
        "No em dashes",
        NOT + r"\b(?:em|en|long)[\s-]?dash",
        "Never use em dashes. Use commas, full stops or brackets instead.",
    ),
    (
        "Make it shorter",
        r"\bshorter\b|\bshorten (?:it|this|that|a bit|the (?:text|message|post|reply|answer))\b"
        r"|\btoo (?:long|wordy)\b(?=\W*(?:$|make|cut|write|shorten))"
        r"|\b(?:more|be|keep it|make it) (?:concise|brief)\b",
        "Keep answers short. Start with the answer and add background only if I ask.",
    ),
    (
        "Use simpler language",
        r"\b(?:simpler|more simply|simplify)\b|\b(?:plain|simple|easy) (?:english|words|language)\b|\btoo (?:complicated|complex|technical)\b|\beli5\b",
        "Use plain, everyday words and short sentences. Explain any technical term you need.",
    ),
    (
        "Sound human",
        r"\b(?:more|sound|sounds|be) (?:human|natural)\b|\bhumani[sz]e\b|\b(?:sounds?|looks?|feels?|reads?) (?:too )?(?:like )?(?:an? )?(?:ai|robot|robotic|chatgpt)\b",
        "Write the way a person talks. Avoid stock phrases, hype and neat summary lines.",
    ),
    (
        "Keep my own words",
        r"\b(?:don.?t|do not|without) chang(?:e|ing)\b[^.!?\n]{0,30}\b(?:meaning|words?|wording|tone|voice|style|anything)\b"
        r"|\bkeep (?:it in )?my (?:own )?(?:words?|wording|tone|voice|style)\b",
        "When you edit my writing, keep my wording, tone and meaning. Change only what is wrong.",
    ),
    (
        "Give me only the result",
        r"\b(?:just|only) (?:give|return|show) (?:me )?(?:the|a|one)\b|\b(?:no|without|skip the) (?:explanations?|explaining|intro|commentary)\b",
        "When I ask for a text or a result, give me only that, with no introduction or commentary.",
    ),
    (
        "No bullet points or heavy formatting",
        NOT + r"\b(?:bullets?|bullet points?|markdown|headings|headers|bold)\b",
        "Write in plain paragraphs. Use lists, headings and bold only when I ask.",
    ),
    (
        "No emojis",
        NOT + r"\bemoj\w*",
        "Do not use emojis.",
    ),
    (
        "Check your facts",
        r"\bare you (?:sure|certain)\b|\b(?:double|fact)[\s-]?check\b|\bthat.?s (?:wrong|not (?:right|true|correct))\b|\byou(?:.re| are) wrong\b|\bmade (?:that|it|this) up\b",
        "Check facts before you state them, and say clearly when you are not sure.",
    ),
    (
        "Do what I asked",
        r"\bi (?:already )?(?:told|asked) you (?:to|not|already|don.?t)\b|\bnot what i (?:asked|said|meant|wanted)\b|\byou (?:ignored|didn.?t (?:do|follow|listen|read|answer))\b",
        "Read my whole message and check your answer against every request in it before replying.",
    ),
    (
        "Be honest with me",
        r"(?<!to )(?<!let.s )(?<!lets )\bbe (?:brutally |completely )?honest\b|\bbrutally honest\b|\bsugar[\s-]?coat|\bstop (?:agreeing|flattering)\b|\bdon.?t (?:just )?agree with me\b",
        "Be direct. Tell me when I am wrong and do not flatter me.",
    ),
]

# Conversational words that say nothing about a topic. Used for labels only.
FILLER = set(
    """actually add also answer ask based better best bit can cant change check come
    could create did didn didnt do does doesn doesnt doing don done dont example explain
    feel find first fix full generate get getting give go going good got great hello help
    hey hi im isn isnt it its ive just keep know let like list long look lot make making
    maybe mean means meant more much my need new next no not now ok okay one only please put
    question really right say see shall short should show simple simpler simply something sure take tell text
    thank thanks that thats thing things think this time try two use used using very want
    wasn way we well what why will won work working would write yeah yes you your""".split()
)
WORD = r"(?u)\b[^\W\d_][^\W_]+\b"
# Leave closing punctuation behind, so "Seen www.example.com?" is still a question.
LINK = re.compile(r"(?:https?://|\bwww\.)[^\s<>\"]*[^\s<>\".,;:!?؟)\]}]", re.I)


def unlinked(text):
    """Remove web addresses. Their fragments are not words the person chose."""
    return LINK.sub(" ", text).strip()


def intent(s):
    return next(
        (name for name, pat in RULES if re.search(r"\b(?:" + pat + r")(?!\w)", s, re.I)),
        "Other",
    )


def summary(label, indices, rows):
    counts = Counter(rows[i]["day"][:7] for i in indices)
    return dict(
        label=label,
        hits=indices,
        threads=len({rows[i]["thread"] for i in indices}),
        months=dict(sorted(counts.items())),
    )


def ranked(groups, rows, minimum=1):
    out = [summary(name, ids, rows) for name, ids in groups.items()]
    return sorted(
        [g for g in out if g["threads"] >= minimum],
        key=lambda g: (-g["threads"], -len(g["hits"])),
    )


def sequences(rows, field="intent"):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        for length in (2, 3):
            window = rows[max(0, i - length + 1) : i + 1]
            if (
                len(window) != length
                or window[0]["thread"] != r["thread"]
                or r["turn"] - window[0]["turn"] != length - 1
            ):
                continue
            labels = [x[field] for x in window]
            # Staying on one theme is the normal case, so only a change is a shift.
            if field == "topic" and any(a == b for a, b in zip(labels, labels[1:])):
                continue
            if "Other" not in labels and "Unassigned" not in labels:
                groups[" → ".join(labels)].append(i)
    return ranked(groups, rows, 2)


def content(text):
    """Count the words that could say something about a topic."""
    return sum(
        w not in ENGLISH_STOP_WORDS and w not in FILLER
        for w in re.findall(WORD, text.lower())
    )


def repeated(rows, X, threshold):
    # Compare to fixed representatives. Avoid chaining loosely related prompts.
    exact = defaultdict(list)
    for i, r in enumerate(rows):
        s = unlinked(r["text"])
        if re.search(
            r"[?؟]|^(how|why|should|can|what|is|are|where|which|would|does|do|when|who)\b",
            s,
            re.I,
        ):
            key = " ".join(re.findall(r"\w+", s.casefold()))
            # "Are you sure?" recurs everywhere and means something different each time.
            if key and content(s):
                exact[key].append(i)
    ids = sorted(exact.values(), key=lambda v: -len(v))
    if not ids:
        return []
    reps = [v[0] for v in ids]
    Y = X[reps]
    used = set()
    groups = {}
    for start in range(0, len(ids), 128):
        scores = Y[start : start + 128] @ Y.T
        if hasattr(scores, "toarray"):
            scores = scores.toarray()
        for j, line in enumerate(scores, start):
            if j in used:
                continue
            hits = ids[j].copy()
            for k in np.flatnonzero(line >= threshold):
                if k > j and k not in used:
                    used.add(int(k))
                    hits.extend(ids[k])
            if len(hits) > 1:
                groups[rows[reps[j]]["text"]] = hits
    return ranked(groups, rows, 2)


def features(texts):
    for stop in ("english", None):
        try:
            vec = TfidfVectorizer(
                stop_words=stop,
                ngram_range=(1, 2),
                token_pattern=r"(?u)\b\w+\b",
                max_features=30000,
                sublinear_tf=True,
                dtype=np.float32,
            )
            return vec.fit_transform(texts), vec.get_feature_names_out()
        except ValueError:
            pass
    raise ValueError("No words to analyse")


def reflections(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        s = unlinked(r["text"])
        for name, pattern in [
            (
                "Reported regret",
                r"\bi (?:regret|shouldn.t have|wish i had|made a mistake|messed up)\b",
            ),
            (
                "Reported recurrence",
                r"\bi (?:keep|always|did it again|still haven.t)\b",
            ),
            (
                "Reported progress",
                r"\bi (?:finally|managed to|finished|completed|stopped|achieved)\b",
            ),
        ]:
            if re.search(pattern, s, re.I):
                groups[name].append(i)
    return ranked(groups, rows)


def corrections(rows):
    """Find requests made in several conversations, with an instruction to settle each."""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        s = unlinked(r["text"])
        for name, pattern, _ in CORRECTIONS:
            if len(s) > SHORT and not pattern.startswith(NOT):
                continue
            if re.search(pattern, s, re.I):
                groups[name].append(i)
    fixes = {name: fix for name, _, fix in CORRECTIONS}
    return [dict(g, fix=fixes[g["label"]]) for g in ranked(groups, rows, 2)]


def embed(texts, progress=None):
    from fastembed import TextEmbedding

    unique = list(dict.fromkeys(texts))
    model = TextEmbedding(MODEL, threads=min(12, os.cpu_count() or 2))
    vectors = []
    step = max(1, len(unique) // 20)
    for vector in model.embed(unique):
        vectors.append(vector)
        if progress and (len(vectors) % step == 0 or len(vectors) == len(unique)):
            progress(f"Reading meaning: {len(vectors)} of {len(unique)} messages")
    at = {text: i for i, text in enumerate(unique)}
    return normalize(np.stack(vectors)[[at[text] for text in texts]])


def reduce(X, dims):
    """Project onto the main directions so clustering is not swamped by rare words."""
    dims = min(dims, min(X.shape) - 1)
    if dims < 2:
        return X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    if not hasattr(X, "toarray"):
        X = X - X.mean(axis=0)
    return normalize(TruncatedSVD(dims, random_state=7).fit_transform(X))


def with_context(X, rows, words):
    """Blend in the preceding user turn. "Yes, continue" belongs to whatever came before."""
    out = np.array(X, dtype=np.float64)
    for i, r in enumerate(rows):
        last = rows[i - 1] if i else None
        if last and last["thread"] == r["thread"] and last["turn"] == r["turn"] - 1:
            mixed = out[i] + (0.25 if words[i] > 2 else 2.0) * out[i - 1]
            size = np.linalg.norm(mixed)
            if size > 0:
                out[i] = mixed / size
    return out


def centroids(X, labels):
    return {
        int(c): normalize(X[labels == c].mean(axis=0, keepdims=True))[0]
        for c in np.unique(labels)
        if c >= 0
    }


def adopt(X, labels):
    """Attach density noise that sits as close to a theme as its own outer members do."""
    centres = centroids(X, labels)
    noise = np.flatnonzero(labels < 0)
    if not centres or not len(noise):
        return labels
    keys = list(centres)
    C = np.stack([centres[c] for c in keys])
    edge = np.array([np.quantile(X[labels == c] @ centres[c], 0.1) for c in keys])
    scores = X[noise] @ C.T
    near = scores.argmax(axis=1)
    ok = scores[np.arange(len(noise)), near] >= edge[near]
    labels = labels.copy()
    labels[noise[ok]] = np.array(keys)[near[ok]]
    return labels


def name_topics(texts, labels):
    """Name each cluster by words common inside it and unusual elsewhere."""
    ids = [int(c) for c in np.unique(labels) if c >= 0]
    names = {-1: "Unassigned"}
    try:
        vec = CountVectorizer(
            stop_words=list(ENGLISH_STOP_WORDS | FILLER), token_pattern=WORD, binary=True
        )
        M = vec.fit_transform(texts)
        vocab = vec.get_feature_names_out()
    except ValueError:
        M, vocab = None, []
    used = Counter()
    for c in ids:
        words = []
        if M is not None:
            inside = labels == c
            here = np.asarray(M[inside].sum(axis=0)).ravel() / inside.sum()
            away = np.asarray(M[~inside].sum(axis=0)).ravel() / max(1, (~inside).sum())
            score = here * np.log((here + 0.01) / (away + 0.01))
            for j in score.argsort()[::-1]:
                if score[j] <= 0 or len(words) == 3:
                    break
                # Skip tomato when tomatoes is already there.
                if not any(vocab[j][:5] == w[:5] for w in words):
                    words.append(vocab[j])
        name = ", ".join(words) or "Unlabelled"
        used[name] += 1
        names[c] = name if used[name] == 1 else f"{name} ({used[name]})"
    return names


@threadpool_limits.wrap(limits=1)
def analyse(
    source,
    semantic=False,
    topics=None,
    threshold=None,
    include_long=False,
    density=None,
    progress=None,
    vectors=None,
):
    say = progress or (lambda message: None)
    limit = threshold if threshold is not None else (0.87 if semantic else 0.65)
    if not 0 < limit <= 1:
        raise ValueError("Threshold must be in (0,1]")
    say("Loading conversations")
    threads, rows, stats = load(source, include_long)
    if density is not None and not 2 <= density <= len(rows):
        raise ValueError("Density must be between 2 and the message count")
    texts = [unlinked(r["text"]) for r in rows]
    for r, text in zip(rows, texts):
        r["intent"] = intent(text)
    say(f"Found {len(rows)} messages in {len(threads)} conversations")
    terms, _ = features(texts)
    X = terms
    if semantic:
        X = vectors if vectors is not None else embed(texts, progress)
    say("Grouping themes")
    words = [content(t) for t in texts]
    # Density search needs few dimensions. Sparse keyword vectors lose too much below 32.
    dims = 64 if density is None else 10 if semantic else 32
    Z = reduce(X, dims)
    # A bare link has no words of its own. It follows the previous message or stays loose.
    Z[[not t for t in texts]] = 0
    Z = with_context(Z, rows, words)
    if density is not None:
        labels = HDBSCAN(min_cluster_size=density, copy=True).fit_predict(Z)
        labels = adopt(Z, labels)
    else:
        k = min(len(rows), topics or min(30, max(3, round(len(rows) ** 0.5 / 2))))
        labels = KMeans(n_clusters=k, random_state=7, n_init=5).fit_predict(Z)
    labels = np.where(np.linalg.norm(Z, axis=1) > 0, labels, -1)
    names = name_topics(texts, labels)
    centres = centroids(Z, labels)
    groups = defaultdict(list)
    typical = {}
    for label in np.unique(labels):
        name = names[int(label)]
        groups[name] = np.flatnonzero(labels == label).tolist()
        for i in groups[name]:
            rows[i]["topic"] = name
        if label >= 0:
            # Closest to the centre first, skipping repeats and bare follow-ups.
            order = sorted(groups[name], key=lambda i: -(Z[i] @ centres[int(label)]))
            picks = {}
            for i in order:
                if words[i] > 1:
                    picks.setdefault(texts[i].casefold(), i)
            typical[name] = list(picks.values())[:3]
    found = ranked(groups, rows)
    for g in found:
        g["typical"] = typical.get(g["label"], [])
    found.sort(key=lambda g: g["label"] == "Unassigned")
    say("Matching repeated questions")
    return dict(
        stats=stats,
        threads=threads,
        rows=rows,
        mode="Semantic" if semantic else "Keyword",
        threshold=limit,
        corrections=corrections(rows),
        reflections=reflections(rows),
        months=summary("", list(range(len(rows))), rows)["months"],
        topics=found,
        questions=repeated(rows, X, limit),
        sequences=sequences(rows),
        paths=sequences(rows, "topic"),
    )

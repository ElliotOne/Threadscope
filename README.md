# Threadscope

**How many times have you told ChatGPT to make it shorter?** Threadscope counts the corrections you keep repeating and gives you the instruction to paste into ChatGPT, so you can ask once.

It reads your ChatGPT data export on your own computer. It also finds the themes you return to, the questions you repeat and what you tend to ask next, and links every result back to the conversation behind it.

It is a small Python pipeline (text vectors, dimensionality reduction, clustering and sequence counting) with a single-page dashboard served from localhost. There is no database, no front-end build and no hosted service.

![Threadscope showing repeated corrections in a fictional archive](preview.png)

*All screenshots and sample data in this repository are fictional.*

**Contents:** [Quick start](#quick-start) · [Usage](#usage) · [Architecture](#architecture) · [Algorithms](#algorithms) · [Report format](#report-format) · [Security and privacy](#security-and-privacy) · [Evaluation](#evaluation) · [Limits](#limits) · [Development](#development) · [Licence](#licence) · [Contributing](#contributing)

## Quick start

You need Python 3.11 or newer. Run these commands from the folder that contains `pyproject.toml`.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[semantic]"
.venv\Scripts\python.exe -m threadscope serve examples/demo.json --semantic --open
```

**macOS and Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[semantic]"
.venv/bin/python -m threadscope serve examples/demo.json --semantic --open
```

Your browser opens the dashboard with the demo archive. If it doesn't, open the full address printed in the terminal, including everything after the `#`, which is a private key. Press Ctrl+C to stop.

For a smaller install without the language model, use `pip install -e .` and leave out `--semantic`.

## Usage

In the commands below, `python` means the one inside `.venv`.

In ChatGPT, request a data export from the settings and download the ZIP. Keep it outside this folder so you never commit it by accident.

```sh
python -m threadscope serve "/path/to/export.zip" --semantic --open
```

The source can be the ZIP, the unzipped folder, a single `conversations.json`, or a saved report.

| Mode | How it groups messages | Time for about 10,000 messages on a 20-core PC |
|---|---|---|
| Keyword (default) | Shared words | About 10 seconds |
| `--semantic` | Meaning, using a small English language model on your computer | About 5 minutes |

Semantic mode gives clearly better themes. Save the result once and reopen it without repeating the analysis:

```sh
python -m threadscope analyse "/path/to/export.zip" --semantic --output ../my-report.json
python -m threadscope serve ../my-report.json --open
```

A saved report keeps the results of the version that made it. Generate it again after updating Threadscope.

### Options

| Option | What it does |
|---|---|
| `--semantic` | Uses language model embeddings instead of shared words. |
| `--topics 20` | Sets the number of themes. The default grows with your archive, up to 30. |
| `--density 12` | Finds only tight themes, seeded by groups of at least 12 messages. Expect many messages to be left without a theme. Cannot be combined with `--topics`. |
| `--threshold 0.9` | Makes repeated questions match more strictly. The default is 0.65, or 0.87 with `--semantic`. |
| `--include-long` | Also analyses long or pasted messages. |
| `--output FILE` | Saves the report as JSON. Never overwrites an existing file. |
| `--port 8766` | Uses another port. The default is 8765. |
| `--open` | Opens the dashboard in your browser. |

### Dashboard

- **Corrections** are things you keep asking ChatGPT to do differently, such as "no em dashes". Each comes with an instruction to copy into ChatGPT's custom instructions. Analyse a later export to see whether you still have to ask.
- **Themes** group messages about similar things. The name lists words that are common in the group and rarer elsewhere. Read the typical messages before trusting a name.
- **Repeated questions** came up in more than one conversation.
- **Question patterns** show which kind of request follows which, such as Compare → Decide → Verify.
- **Theme shifts** show where a conversation moved from one theme to another.
- **Self-reports** find phrases such as "I finally" or "I keep".

Select a bar in the chart to see one month. Select any message to read the whole conversation.

## Architecture

```mermaid
flowchart TD
    A["Export: ZIP, folder or JSON"] --> B["ingest.py<br/>selected branch, markup cleaning, filters"]
    B --> T["threads: full conversations"]
    B --> R["rows: eligible user messages"]
    R --> L["Remove web addresses"]
    L --> V["Vectors: TF-IDF or BGE"]
    V --> S["Truncated SVD, then context blending"]
    S --> C["K-means or HDBSCAN"]
    C --> N["Theme names and typical messages"]
    V --> Q["Repeated questions"]
    L --> I["Message types and self-reports"]
    L --> K["Corrections"]
    I --> P["Question patterns"]
    C --> H["Theme shifts"]
    T --> J["Report"]
    N --> J
    Q --> J
    K --> J
    I --> J
    P --> J
    H --> J
    J --> F["Saved JSON (optional)"]
    J --> W["FastAPI on 127.0.0.1"]
    W --> D["dashboard.html"]
```

| File | Responsibility |
|---|---|
| [`threadscope/ingest.py`](threadscope/ingest.py) | Reads exports, follows the selected branch, cleans ChatGPT markup and selects the messages to analyse. |
| [`threadscope/mining.py`](threadscope/mining.py) | All analysis. `analyse()` runs the pipeline and returns the report. |
| [`threadscope/__main__.py`](threadscope/__main__.py) | Command line, saved reports and the local web server. |
| [`threadscope/dashboard.html`](threadscope/dashboard.html) | The whole interface: HTML, CSS and plain JavaScript in one file. |

Three design choices shape the code:

- **The report is the only interface between analysis and display.** It is one JSON-compatible dictionary, so serving a fresh analysis and reopening a saved one use the same path.
- **Evidence is stored as indices.** A group holds positions in `rows`, and each row points to its conversation. Every number on screen can be traced back to messages.
- **Everything is held in memory.** The server sends the full report once. Search, sorting and filtering then happen in the browser.

## Algorithms

### 1. Ingestion

An export stores each conversation as a tree, because editing a message or regenerating a reply creates a branch. Threadscope walks from `current_node` through the parents to the root, which gives the branch you last had open. A conversation with a cycle or a missing parent is skipped. So is one with no `current_node` and several possible endings.

- Hidden messages, attachments and repeated conversation IDs are dropped.
- ChatGPT's internal markup is cleaned. Citations and widgets are removed, while the names, links and text a reader would see are kept.
- User messages are left out of the analysis if they exceed 1,200 characters or contain a line starting with `>`, a code fence or a `From:` header. They stay readable in the dashboard. `--include-long` turns this filter off.

Web addresses are removed before any text is analysed, because their fragments are not words you chose. The original message is still shown. A message that is only a link has no vector of its own, so it follows the previous message or stays without a theme.

### 2. Vectors

| | Keyword | Semantic |
|---|---|---|
| Method | TF-IDF over one- and two-word terms | [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), run on the CPU by FastEmbed |
| Size | Up to 30,000 sparse dimensions | 384 dense dimensions |
| Details | Sublinear term frequency, English stop words removed | Identical messages are embedded once |

All vectors have unit length, so a dot product is a cosine similarity.

### 3. Reduction and context

Truncated SVD projects the vectors onto their main directions, and the result is scaled back to unit length. Semantic vectors are centred first. K-means uses 64 dimensions. HDBSCAN uses 10 in semantic mode and 32 in keyword mode, because density is hard to estimate in many dimensions.

Short replies such as "yes, continue" mean little alone, so each message is blended with your previous one:

```text
zᵢ ← normalise(zᵢ + w · zᵢ₋₁)

w = 0.25  if the message has more than 2 content words
w = 2.0   otherwise
```

Content words are those left after removing stop words and conversational filler. Messages are processed in order, so context carries through a run of short follow-ups. Blending only happens between consecutive user turns in the same conversation, and never across a message that was filtered out.

### 4. Clustering

**K-means (default)** puts every message with a usable vector in a theme. Unless `--topics` is set, the number of themes for *n* messages is:

```text
k = min(30, max(3, round(√n / 2)))
```

It runs five initialisations and keeps the best.

**HDBSCAN (`--density m`)** finds dense regions and leaves the rest as noise. It is strict, so a second pass recovers some noise. Each noise message is compared with its nearest theme centre, and joins if it is at least as close as that theme's 10th-percentile member. Anything left appears as "Not in a theme".

Choose K-means for coverage and HDBSCAN when you prefer tight themes and accept many unassigned messages.

### 5. Theme names

A theme is named after up to three words that score highest on:

```text
score(w) = p_in · log((p_in + 0.01) / (p_out + 0.01))
```

Here `p_in` is the share of the theme's messages containing the word, and `p_out` is the share elsewhere. The first factor favours common words and the second favours distinctive ones. A word is skipped if it shares its first five letters with one already chosen, which avoids names like "tomato, tomatoes".

Typical messages are the three closest to the theme's centre, ignoring duplicates and messages with fewer than two content words.

### 6. Repeated questions

1. Keep messages that contain a question mark or start with a question word, and have at least one content word. This drops generic follow-ups such as "are you sure?".
2. Merge questions with identical wording, ignoring case and punctuation.
3. Starting with the most frequent wording, gather every unclaimed question whose cosine similarity to it reaches the threshold.
4. Keep groups that span at least two conversations.

Each question is compared with the group's fixed representative, not with other members. This prevents chaining, where A matches B and B matches C although A and C are unrelated. The comparison uses the original vectors, without reduction or context.

The cost grows with the square of the number of distinct questions. Similarities are computed in blocks of 128 to limit memory use.

### 7. Message types, patterns and shifts

Each message gets the first matching type from an ordered list of keyword rules: Verify, Fix, Revise, Compare, Decide, Explain, Plan, Create, or else Other. Specific requests come before general question words.

**Question patterns** count pairs and triples of types over consecutive user turns. **Theme shifts** do the same with themes, but only where each step changes theme. Both skip windows containing Other or unassigned messages, and keep patterns found in at least two conversations.

**Self-reports** are simple phrase matches for regret, recurrence and progress.

### 8. Corrections

Corrections come from a fixed list of English phrase rules in `CORRECTIONS`, not from clustering. Each rule has a name, a pattern and a ready-made instruction. Nothing is generated by a language model.

- Patterns look for the request, so "no em dashes" counts and "what is an em dash?" does not.
- Long messages are often pasted text that only mentions these words. Messages over 200 characters are therefore checked only against the explicit "no ..." rules for em dashes, emojis and formatting.
- A correction must appear in at least two conversations.

A message can count towards several corrections. The total at the top of the dashboard counts each message once.

### Reproducibility

K-means and SVD use a fixed random seed, and numerical libraries are limited to one thread during analysis. The same input, options and package versions should therefore give the same report. The embedding model uses up to 12 threads.

## Report format

`analyse()` returns this structure, and `--output` saves it as JSON:

| Key | Content |
|---|---|
| `stats` | Counts of conversations read, skipped and duplicated, and messages excluded |
| `threads` | `{title, messages: [{role, text, day}]}` for each conversation |
| `rows` | `{thread, pos, turn, day, text, intent, topic}` for each analysed message |
| `mode`, `threshold` | Settings used |
| `months` | Analysed messages per month |
| `corrections`, `topics`, `questions`, `sequences`, `paths`, `reflections` | Lists of groups, one for each dashboard tab |

A group is `{label, hits, threads, months}`. `hits` are indices into `rows`, and `threads` is the number of distinct conversations. Themes also have `typical`, and corrections have `fix`, the suggested instruction. For a pattern, each hit is the last message of the sequence.

```python
from threadscope.mining import analyse

report = analyse("examples/demo.json", topics=9)
theme = report["topics"][0]
row = report["rows"][theme["hits"][0]]
message = report["threads"][row["thread"]]["messages"][row["pos"]]
```

Pass `semantic=True` for embeddings. `vectors=` accepts embeddings you computed yourself, one per row, which must have unit length.

## Security and privacy

- Your conversations are not sent to a hosted service. There is no API key and no tracking.
- The internet is needed to install packages and to download the language model on first use. Keyword mode works offline after installation.
- Reports contain the full text of your conversations, unencrypted. Treat saved reports, terminal output and browser history as private.

The dashboard protects the report in several ways:

| Measure | Purpose |
|---|---|
| Server listens on `127.0.0.1` only | Other computers cannot connect. |
| Random key for each run, checked in constant time | Other local programs and websites cannot read the report without it. |
| Key kept after the `#` | Browsers do not include that part in page requests. The page sends it in an `Authorization` header. |
| Host header check | Blocks DNS rebinding attacks. |
| Content Security Policy | Blocks outside scripts, images and connections. |
| Chat text inserted as text, never as HTML | Content in a conversation cannot run as code. |
| `Cache-Control: no-store` | Asks the browser not to keep a copy on disk. |

Saved reports are created readable only by you on macOS and Linux. On Windows they follow the folder's permissions.

## Evaluation

`examples/demo.json` is a fictional archive of 260 conversations and 883 messages where the real topic of every conversation is known, so the grouping can be scored. *Agreement* is the adjusted Rand index: 1 is a perfect match and 0 is chance. *Purity* is homogeneity: 1 means no theme mixes two real topics.

| Settings | Keyword agreement | Keyword purity | Semantic agreement | Semantic purity | Semantic unassigned |
|---|---|---|---|---|---|
| Default (15 themes) | 0.33 | 0.63 | 0.72 | 0.97 | 0% |
| `--topics 9`, the real number | 0.24 | 0.46 | 0.97 | 0.97 | 0% |
| `--density 8` | 0.22 | 0.81 | 0.18 | 0.74 | 26% |

With `--density 8` the demo splits into about 40 small themes, which lowers agreement. In every setting, each repeated-question group stayed within one real topic.

The demo is small and tidy, so expect messier themes from real conversations. Reproduce the table with:

```sh
python tests/evaluate.py
python tests/evaluate.py --semantic
```

## Limits

- Corrections, message types, self-reports, stop words and the language model are built for English.
- Counts describe your archive. They are not statistical tests, and a phrase match says nothing certain about you.
- Similar wording can hide different circumstances. Open the conversation before drawing a conclusion.
- Correction counts are estimates. Unusual wording and misspellings are missed, and some matches are not really corrections. An instruction makes ChatGPT more likely to comply but does not guarantee it.
- Misspellings count as separate words and can appear in theme names.
- The whole archive and report must fit in memory.
- The export format is not a documented, stable interface, so a change by OpenAI may need a change in `ingest.py`.

## Development

```sh
python -m pip install -e ".[semantic,research,test]"
python -m unittest discover -s tests
python examples/demo.py
```

The last command rebuilds the demo archive. Tests run on Windows and Linux with Python 3.11 to 3.13 through GitHub Actions. `Explore.ipynb` is a notebook for going further with pandas.

Main dependencies: scikit-learn and NumPy for analysis, FastAPI and Uvicorn for the server, and FastEmbed for the optional language model.

## Licence

Released under the MIT licence. See [LICENSE](LICENSE) for the full text.

Threadscope is an independent community project, not affiliated with OpenAI.

## Contributing

Issues and pull requests are welcome. The most useful contributions make Threadscope work better on real archives: new correction rules, clearer themes and theme names, better matching of repeated questions, support for changes in the ChatGPT export format, message rules for other languages, and dashboard improvements.

For a code change, add a test with made-up data to `tests/`, then run `python -m unittest discover -s tests`. If it affects grouping, also run `python tests/evaluate.py` and include the scores from before and after.

Never submit personal exports, screenshots of them or notebook outputs. To report a problem with your own export, describe it or recreate it with made-up messages.

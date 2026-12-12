# ewaste_rag: safe disposal preparation guidance

A local service that takes one JSON request (the full photo, the annotated photo with masks, and a list of
detected objects) and returns, for each object, preparation advice for safe disposal. It says when to go to a
sanitization service, a device shop, an administrator or battery handling. **Code decides escalation.** A local
vision model (`qwen3-vl:8b-instruct` through Ollama) only maps unfamiliar labels to categories and explains
reviewed passages. Nothing leaves the machine, and images and question text are never stored or logged.

It gives guidance, not wipe steps. For the reset itself, the user follows the maker's official page.

## Run it

Python 3.11 or later. Dependencies: Pillow and PyYAML (everything else is the standard library). Run from this
folder, using the project venv (`../.venv.nosync/bin/python`):

```bash
python -m ewaste_rag build                         # data/ to ewaste.db
python -m ewaste_rag assess examples/request_phone.json --no-model
python -m ewaste_rag assess request.json           # uses Ollama on localhost only
python -m pytest -q                                # no Ollama needed
python -m pytest -m live                           # needs Ollama and qwen3-vl:8b-instruct
python tools/check_links.py                        # weekly, run by a person; --list to only print URLs
```

`assess` exits 0 when it produces results (including `needs_info`) and 2 when the whole request is invalid.
`assess(request, deps)` in `ewaste_rag/api.py` is the one function behind the command line.
Useful switches: `--no-model` (skip Ollama), `--no-explanation` (switch the generated text off).

A request may give `mask` (a polygon of 3 to 2000 `[x, y]` points in photo pixels) **or** `bbox_xyxy`
(`[x1, y1, x2, y2]`, used as a four-point rectangle). Send each answer inside its object under `state` and
`intent`; see the plan for allowed values. Fields that are left out take an assumed value, are listed in
`assumptions` and never cause escalation.

## Follow-up questions

Each entry in a result's `questions` has `outcomes`: for every allowed answer, whether it escalates (and where
to go and what to do), which checklist steps are added, removed or emphasized, and how the maker link and
notices change. Code computes them from the same rules as a real request, on top of the answers already sent,
with no model call. To act on one, send the request again with that answer. `still_to_check` lists the rules
that are still undecided, so an answer with `"escalates": false` is not an all clear while it is not empty.
The plan's "Follow-up outcomes" table lists the fields.

## Nothing shows until a person reviews it

Every checklist, synonym set, maker link, scenario and passage is a **record** in `data/`. A record is shown
only if all of these hold:

1. `author` and `review.reviewer` are filled and are different people.
2. `review.hash` matches the record's current content (an edited record is hidden again).
3. Today is within 90 days of `review.reviewed_on`.
4. It has what it needs: a checklist item with `basis: source` needs at least one `source_ids` entry; a maker
   link needs a `url`; a passage needs `text`.

Until then real requests show the nine escalation rules, referral notices and sources, with no checklist or
explanation, and labels are mapped only by the model (or left as `other`).

### Adding content

1. **Source.** Add it to `data/sources.yaml` first. Use `index` only for government pages whose text may be
   stored. Vendor pages are `link_only`. Never copy vendor text into the repository.
2. **Passage.** Copy `data/passages/_template.yaml` to `data/passages/<passage_id>.yaml`. Fill `text` (about
   150 to 300 words, in your own words), `source_id`, `categories` (`general` or category IDs), and `author`.
   The seven passages already there were drafted from the live pages by an assistant (listed as `author: Sowmyan14`)
   and have since been reviewed; any edit to one hides it again until it is re-approved.
3. **URLs.** Fill `url` in `data/maker_links.yaml` and in `sources.yaml` where it is `null`. Set
   `last_checked` to the date you read the page.
4. **Checklist items.** Edit `data/profiles/<category>.yaml`. Fill `source_ids` for each item and set `author`.
   Set `show_when_escalated: true` only for battery handling, keeping the item out of household trash and
   handing storage over intact.
5. **Review.** A second person reads the record against its source, then runs:

   ```bash
   python -m ewaste_rag review show RECORD_ID
   python -m ewaste_rag review approve RECORD_ID --reviewer "Their Name"
   python -m ewaste_rag build
   ```

   `approve` refuses a record with no author or with the same author and reviewer. **Only a person runs
   `approve`, and never on records they wrote.** Tests use their own fixture data.
6. **Rebuild.** `python -m ewaste_rag build` after any change. `audit` and `unmatched_labels` are kept. Review
   `unmatched_labels` now and then and add reviewed synonyms to `data/categories.yaml`.

### Optional embeddings

Retrieval is keyword search (SQLite FTS5, BM25) by default. To add vector search, pull `nomic-embed-text` and
build with `python -m ewaste_rag build --embed`, then assess with `--embed`. The embedder sits behind a small
interface (`model`, `embed(texts)`), so any local embedder works.

## Layout

| Path | Purpose |
| --- | --- |
| `ewaste_rag/api.py` | `assess()`: the order of steps and the response assembly |
| `schemas.py`, `screening.py`, `images.py` | Request validation, private-data screening, image checks and metadata removal |
| `rules.py` | The nine escalation rules and `next_steps` rows (no model, no data) |
| `mapping.py`, `ollama_client.py` | Label to category; Ollama chat and embed calls (loopback only) |
| `profiles.py`, `store.py` | Review gate, checklist selection, SQLite build, review commands, audit |
| `retrieve.py`, `generate.py`, `checks.py` | Search and rank fusion, the explanation call, the explanation checks |
| `data/` | Version-controlled source files (each record is hidden until a reviewer other than its author approves it) |
| `tests/` | Fixtures are clearly fake and are reviewed with code, never with `approve` |

## Safety, in one place

The explanation is generated text and is switchable. Its checks (listed in `checks.py`) are a coarse word
filter and cannot prove a sentence is correct, so a person should read demo answers. Advice reduces risk but
cannot guarantee that all personal information is removed.

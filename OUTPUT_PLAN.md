# OUTPUT_PLAN: one combined output for `app.py`

Status: **proposal, nothing implemented yet.** Written 2026-12-10 from a full read of the repo: all three
systems plus `app.py`, both test suites run, and an end-to-end test with stand-in models. Choose which
parts to do before starting.

---

## 1. Why

`app.py` (Streamlit, 493 lines) chains three systems:
**classifier → user confirms the device → RAG guidance + drop-off locator**.

Today the outputs of those systems pass through loose variables and dicts. Three device vocabularies are
connected by two exact-match lookup tables written by hand, and about half of `app.py` turns raw codes
into display text. The goal is to have **one typed `DisposalPlan` object** built outside the UI, which
`app.py` only displays and which can be exported as a single document.

---

## 2. The three systems (what `app.py` consumes)

### 2.1 Electronics classifier: `electronics_classifier/`
- **API:** `ElectronicsClassificationPipeline(config_path=None, presets=(), overrides=(), sets=(), **components)` (`src/electronics_classifier/pipeline.py:68`).
  - It raises `ConfigError` at build time, including when Ollama is unreachable.
- **Run:** `.run(image_rgb uint8 HxWx3) -> (annotated ndarray, ClassificationResult)` (`pipeline.py:178`).
  - There is also a two-step version: `.detect()` → `.release_detection_models()` → `.classify()`.
- **Helpers:**
  - `cli.load_image(path)` applies EXIF rotation and falls back to HEIC; it raises `InputError`.
  - `cli.FAKE_SETS` gives stand-in models, used when `EC_USE_FAKES=1`.
- **Output item** (`schemas.py:54-73`, `model_dump(by_alias=True)`):
  ```
  {id: "obj_N", bbox_xyxy: [int×4] (original pixels), detector_phrase: str,
   detector_confidence: 0..1,
   attributes: {"@context","@type":"Product", brand, model, category, color},  # "unknown" when unknown
   warnings: [code]}
  ```
  - `category` is open-vocabulary: an entry from the vocabulary, a new phrase of up to 4 words (`CATEGORY_NOVEL`), or `"electronic device"`.
  - Warning codes: `BRAND_UNKNOWN`, `MODEL_UNKNOWN`, `COLOR_UNKNOWN`, `LOW_DETECTOR_CONFIDENCE`, `CATEGORY_OUT_OF_VOCAB`, `VLM_PARSE_FAILED`, `SMALL_CROP`, `PARTIALLY_OCCLUDED_OR_OVERLAPPING`, `SEGMENTATION_FAILED`, `CATEGORY_NOVEL`, `CATEGORY_MISMATCH`, `MODEL_UNVERIFIED`, `NOT_ELECTRONIC`.
- **Pipeline:** RAM++ tags → Grounding DINO boxes → filters → SAM masks → crops → one Qwen3-VL-8B call per item (Ollama, `/v1`) → post-processing.
- **Cost:**
  - Weights: RAM++ 3.0 GB, plus Grounding DINO and SAM, plus about 5.7 GB for the vision model in Ollama.
  - Build takes about 14 s. Each photo takes about 2.5 s plus the vision-model calls.
  - **Swaps on the 16 GB Mac when every model is loaded at once.**
- **Tests:** 499 passed, 1 failed. `test_shipped_template_file_matches_the_builtin_template` fails because `config/prompts/vlm_system_prompt.txt` was edited on 2026-11-25. The default setup doesn't use that file.
- **Fragile:** `_ram_compat.py`. If it breaks, the detector quietly falls back to the vocabulary list, so you see missing tags, not a crash.

### 2.2 Disposal RAG: `e-waste_disposal_rag/` (package `ewaste_rag`)
- **API:** `assess(request, Deps(model, db_path, today, embedder=None, explanation_enabled=True)) -> dict` (`ewaste_rag/api.py:27`).
  - `OllamaClient(url)` (local addresses only) or `NullClient()`.
  - `store.build(data_dir, db_path, today)`.
  - `profiles.ASSUMPTIONS` holds the optional questions as `(field, assumed, prompt, allowed)`.
- **Request** (`schemas.py:45-49`):
  ```
  {request_id, image:{full, annotated} (base64, same size),
   objects:[{object_id, bbox_xyxy|mask, classification:{label, confidence},
             details?:{brand}, category_choice?, state?{...}, intent?{...}}]}
  ```
- **Result per object:**
  ```
  {status: guidance|escalate|needs_info, errors, device{label, category{value, mapping_method, confirmation}, brand{value, origin}},
   assumptions[{field, value, correct_it}], questions[...], checklist_source,
   checklist[{id, text, source_urls, basis, emphasize}], maker_link,
   next_steps[rule rows | scenario rows], escalation{destination, reasons, what_to_do, links}|None,
   explanation[{text, passage_ids}], notices[str], sources[{title, url, license, checked_on}]}
  ```
  - Top level of the response: `{request_id, errors, next_steps, disclaimer, versions, results}`.
- **Pipeline:**
  1. Review gate: author ≠ reviewer, hash matches, review at most 90 days old.
  2. Map the label to a category: the user's choice, then a synonym, then the vision model, then `other`.
  3. 9 escalation rules.
  4. Checklist: `_common` + the category's profile, otherwise `_general`.
  5. Maker link.
  6. Passages (FTS5) and one explanation from the vision model, only when status is `guidance`.
  7. Audit row in `ewaste.db`.
- **Tests:** 200 passed, 1 failed. `test_approve_on_real_seed_style_file_edits_only_review_line` fails because it expects `router.yaml` to be unreviewed; it is out of date.
- **Content state (2026-12-10):** 61/75 records visible.
  - **Hidden because edited after review:** `link.apple.phone_tablet`, `scenario.01`, `profile.computer`, `profile.appliance`, `profile.bare_storage`, `profile.cooling_appliance`, `profile.ereader`, `passage.epa_recyclers.certified`, `passage.ncsc_second_hand.limits`, `passage.ncsc_smart.reset`.
  - **Hidden because never reviewed:** `link.google.computer`.
  - Reviews expire around early March 2027.

### 2.3 Drop-off locator: `ewaste_locator/`
- **API:** `find_recyclers(zip_code, device=None, include_refused=False, radius_miles=5) -> list[dict]` (`find_recyclers.py:249`).
  - Helpers: `normalize_zip`, `normalize_device`, `DEVICES`, `RADIUS_MILES=5`, `LocatorError`.
- **`DEVICES`:** Phone, Laptop, Tablet, Television, Router, Hard Drive, Smartwatch, Modem, Smart Speaker, Remote Control, Game Console, Monitor, Webcam, Camera. These are the column names in `acceptance.csv`.
- **Site:**
  ```
  {facility_id, name, address, phone, email, url, latitude, longitude, distance_mi,
   accepted[DEVICES], notes[str], policy_url, policy_checked, device_status: yes|unknown|no}
  ```
- **Data:** `data/nyc_dropoffs.csv` (92 sites, NYC Open Data `wshr-5vic`) plus `data/acceptance.csv`. Covers NYC only; a ZIP outside NYC returns an empty list.
- **Tests:** none.
- **Leftovers:**
  - `data/epa_facilities.csv` is unused.
  - `dropoff_verification.csv` holds results for an older data source.
  - The README cites `9wzr-uhik`, but the code uses `wshr-5vic`.

---

## 3. Problems found in `app.py`

### Bugs (fix regardless)
1. **A corrupt upload crashes the page with `TypeError`.**
   - In its error handler, `cli.load_image` calls `Path(path).suffix` on a `BytesIO` (`cli.py:93`).
   - `app.py:390` and `:406` don't catch `TypeError`.
   - Fix this in `load_image` (accept file-like objects) and add a catch-all in the app.
2. **The drop-off footer (`app.py:489`) credits "Esri ArcGIS".** The data actually comes from NYC Open Data, plus OpenStreetMap and the sites' own websites for contact details.
3. **The RAG sets `device.brand.origin` to `"user"`** even when the brand came from the classifier.
4. **Two tests are out of date** (see 2.1 and 2.2).

### Structural issues
- The classifier output (`annotated`, `items`, `item`) and the guidance and drop-off results live in separate variables; no single object holds them all.
- About half the file turns raw codes into display text: `WARNING_TEXT`, `DESTINATION_TEXT`, `ANSWER_TEXT`, `STATUS_BADGE`, and the rendering field by field.
- `category_choice` is always sent, so the RAG never returns `needs_info`, and its `questions` are ignored. The app builds its own questions from `ASSUMPTIONS`.
- Ignored RAG fields: `device`, `checklist_source`, rule rows in `next_steps`, `versions`, `passage_ids`.
- Only one object is sent to the RAG, even when several devices were detected.
- `request_id` is always `"navewaste"`, so audit rows can't be told apart.
- The RAG database is rebuilt in the repo folder each time the server starts.
- Qwen3-VL-8B is reached through two clients (classifier `/v1`, RAG `/api/chat`), and the detection models stay loaded next to it. That's the case that makes the 16 GB Mac swap. The two-step API isn't used.
- The sidebar holds only a fixed caption. `st.header(f"Next Steps")` is an f-string with nothing to fill in.

### Device-name mismatches
| # | Mismatch |
|---|---|
| 1 | Classifier categories power strip, charger, usb hub, cable, "electronic device", and **every new open-vocabulary category** (e.g. "phone", "printer", "desktop computer", "smartwatch"), have no locator device. The lookup is an exact string match. |
| 2 | Locator devices Hard Drive, Smartwatch and Camera are never picked automatically. |
| 3 | RAG categories `home_printer`, `ereader`, `copier`, `appliance`, `cooling_appliance` and `not_electronic` can't be reached from the app, so the copier rule and the appliance handling never fire. |
| 4 | Remote Control, Monitor, Webcam and Camera all become RAG `other`; Modem becomes `router`; Smart Speaker becomes `tv_streaming` (a questionable fit). |
| 5 | The RAG has no synonym for modem, power strip, charger, remote control, monitor, webcam, usb hub, cable or electronic device. |
| 6 | The brand is passed only when the category is one of the 11 mapped ones, so smartwatches never get the Apple, Google or Samsung watch links. |
| 7 | The same device has a different name in each system: "smartphone" / "Phone" / `phone_tablet`, "laptop" / "Laptop" / `computer`. |

### Settings each system defines separately
- **Three device lists:** classifier `config/pipeline.yaml:5`, locator `DEVICES`, RAG `CATEGORY_IDS` plus `categories.yaml`.
- **Three Ollama settings:** `pipeline.yaml:62`, `ewaste_rag/config.py:13-15`, `verify_dropoff.py:40-41`.
- **Three "unknown" conventions:** the classifier uses the string `"unknown"`; the RAG treats `"unknown"` as "not sent"; the locator uses a blank field.
- **Separate thresholds:**
  - classifier: score 0.25, `LOW_DETECTOR_CONFIDENCE` below 0.40;
  - RAG: `CONFIRM_BELOW` 0.25, bypassed because the app always sends the user's choice.

---

## 4. Proposals

Proposed layout: a glue package at the repo root, `navewaste/` (not created yet).

### P1. A single `DisposalPlan` object (core)
A pydantic model, since the classifier already uses pydantic:
```
DisposalPlan
├── request_id: str                  # unique per click (uuid), passed to the RAG for the audit row
├── photo:      {width, height, annotated_png}
├── detection:  {items: [Detected], chosen_id, warnings: [UserMessage]}
├── device:     {name, rag_category, locator_device | None, brand | None, how_chosen: auto | user}
├── guidance:   {status, escalation | None, checklist[], maker_link, explanation[],
│                warnings[], notices[], assumptions[], sources[], disclaimer}
├── dropoffs:   {area, sites: [Site], confirmed_count, error | None, attribution}
└── problems:   [UserMessage]        # every error from every system, in one list
```
- `navewaste/plan.py::make_plan(photo_bytes, device, zip_code, answers, item_id=None) -> DisposalPlan` replaces `run_pipeline`, `get_guidance` and `build_rag_request` in `app.py`. Move `build_rag_request` and `encode_jpeg` without changing what they do.
- Keep caching in `app.py`: `st.cache_resource` for the models, `st.cache_data` for classification by photo, and the photo hash in widget keys.

### P2. One device table
`navewaste/devices.yaml` (or a Python table) replaces `CATEGORY_TO_DEVICE` and `DEVICE_TO_CATEGORY`:
```yaml
- name: Phone
  match: [smartphone, phone, mobile phone, cell phone]
  locator: Phone
  rag: phone_tablet
- name: Printer
  match: [printer, inkjet printer, laser printer]
  locator: null          # no acceptance.csv column, so the drop-off badge shows "call ahead"
  rag: home_printer
```
- Match loosely: clean the label with the RAG's `clean_label`, then check `match`, then fall back to the reviewed synonyms in `categories.yaml`.
- Add rows that are missing today: desktop computer, printer, e-reader, appliance, cooling appliance, hard drive, smartwatch, camera.
- Pass the brand whenever the chosen device came from the detected item, not only for the 11 categories.
- Add a test that every `locator` value is in `DEVICES` and every `rag` value is in `CATEGORY_IDS`.

### P3. Display text built in one place
`navewaste/present.py` holds all the user-facing text: `WARNING_TEXT` (covering all 13 codes, or a deliberate subset), `DESTINATION_TEXT`, `ANSWER_TEXT` and `STATUS_BADGE`.
- `make_plan` fills in finished strings, so `show_guidance` and `show_dropoff` become short loops.
- `to_markdown(plan) -> str` produces one document for the whole plan, offered through `st.download_button`. This is the single output a user can keep.

### P4. Results laid out as one page (UI decision; do after P1–P3)
Replace the two tabs with one ordered page:
1. A header card: device, brand, confidence and warnings.
2. **"Stop: get help first"**, only when the plan escalates.
3. **"Before you let it go"**: the checklist, with the maker-link button inline.
4. **"Where to take it"**: the 3 nearest sites that take the device, with "show all" for the rest.
5. One footer combining sources, the disclaimer and the data credit.

The sidebar becomes settings: stand-in models, whether to use the vision model, search radius, and the "download plan" button.

### P5. Memory and speed (optional)
- In `make_plan`, call `detect()` → `release_detection_models()` → `classify()` so the vision model never shares memory with the detection models.
- Put the Ollama URL and model in one shared setting (`navewaste/config.py`) and pass it to both systems.
- Send every detected item to the RAG in one request (it accepts up to 10 objects) if a plan for several devices is wanted later.

---

## 5. Recommended order
1. **Bug fixes** (section 3).
2. **P2, the device table**: fixes most of the mismatches by itself.
3. **P1, `DisposalPlan` + `make_plan`**: moves the glue logic out of `app.py`.
4. **P3, display text + `to_markdown`**: shrinks the rendering code and adds the download.
5. **P4 and P5**: once the above are done and someone has decided on the layout.

Expected result: `app.py` roughly halves in size, every RAG category can be reached from the app, and
there is one object that can be tested and exported.

## 6. Verification
- **Unit tests for `navewaste/`, no Streamlit:**
  - `make_plan` with `EC_USE_FAKES=1` and a no-model RAG (`NullClient`) returns a complete `DisposalPlan`.
  - The device table covers every vocabulary entry.
  - `to_markdown` snapshot test.
- **End-to-end:** reuse the stand-in-model handoff script (classifier stand-ins → `assess` → live `find_recyclers`, e.g. ZIP 11220 + Laptop gives 17 sites).
- **Existing suites:** classifier `pytest` and `ewaste_rag` `pytest` stay green, after updating the 2 out-of-date tests.
- **Manual:** `EC_USE_FAKES=1 streamlit run app.py`, then upload a photo, a corrupt file and a HEIC; try a ZIP outside NYC; try a device with no locator column.

## 7. Open decisions
- Which proposals to do (P1–P5).
- Should the device table be YAML (a person can edit it) or Python (type-checked)?
- Single page (P4) or keep the tabs?
- Should the RAG's own `questions` and `needs_info` flow be used, rather than always sending `category_choice`?
- Should the RAG database be built outside the repo folder, and should the audit table be kept for the app?
- Separately, the 11 hidden RAG records need a reviewer (other than the author) to approve them again.

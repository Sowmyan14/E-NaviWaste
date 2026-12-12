import base64
import hashlib
import io
import logging
import os
import sys
import threading
from datetime import date
from pathlib import Path

import pillow_heif
import streamlit as st
from PIL import Image

# iCloud can hide the .pth file of an editable install, and Python skips hidden .pth files.
# Adding the source folders here makes the app work either way.
ROOT = Path(__file__).resolve().parent
CLASSIFIER_SRC = str(ROOT / "electronics_classifier" / "src")
RAG_DIR = ROOT / "e-waste_disposal_rag"  # the folder name has a dash, so it cannot be imported as a package
for src in (CLASSIFIER_SRC, str(RAG_DIR)):
    if src not in sys.path:
        sys.path.insert(0, src)

from electronics_classifier import ElectronicsClassificationPipeline
from electronics_classifier.cli import FAKE_SETS, InputError, load_image
from electronics_classifier.config import ConfigError
from ewaste_locator.find_recyclers import (
    DEVICES,
    RADIUS_MILES,
    LocatorError,
    find_recyclers,
    normalize_zip,
)
from ewaste_rag import config as rag_config
from ewaste_rag import rules as rag_rules
from ewaste_rag import store as rag_store
from ewaste_rag.api import Deps, assess
from ewaste_rag.ollama_client import NullClient, OllamaClient, UnsafeHostError
from ewaste_rag.profiles import ASSUMPTIONS

pillow_heif.register_heif_opener()  # lets Pillow (and so load_image) read iPhone HEIC photos

st.set_page_config(page_title="NavE-Waste", layout="wide")

# The same list as the columns of acceptance.csv, so a chosen device can always be looked up.
DEVICE_TYPES = list(DEVICES)

# Classifier category -> DEVICE_TYPES entry. Categories that are not listed here (charger, cable,
# "electronic device", ...) have no match, so the user picks the device.
CATEGORY_TO_DEVICE = {
    "smartphone": "Phone",
    "laptop": "Laptop",
    "tablet": "Tablet",
    "television": "Television",
    "router": "Router",
    "modem": "Modem",
    "smart speaker": "Smart Speaker",
    "remote control": "Remote Control",
    "game console": "Game Console",
    "monitor": "Monitor",
    "webcam": "Webcam",
}

WARNING_TEXT = {
    "CATEGORY_MISMATCH": "The two models disagree about this device. Please check the type.",
    "LOW_DETECTOR_CONFIDENCE": "Low confidence. Please check the type.",
    "VLM_PARSE_FAILED": "The device details could not be read.",
    "MODEL_UNVERIFIED": "A model name was suggested but could not be confirmed in the photo.",
    "SMALL_CROP": "The device is small in the photo. A closer photo may work better.",
}

USE_FAKES = os.environ.get("EC_USE_FAKES") == "1"
RAM_CHECKPOINT = Path(CLASSIFIER_SRC).parent / "checkpoints" / "ram_plus_swin_large_14m.pth"

# DEVICE_TYPES entry -> disposal RAG category (ewaste_rag.config.CATEGORY_IDS).
DEVICE_TO_CATEGORY = {
    "Phone": "phone_tablet",
    "Tablet": "phone_tablet",
    "Laptop": "computer",
    "Television": "tv_streaming",
    "Smart Speaker": "tv_streaming",
    "Router": "router",
    "Modem": "router",
    "Hard Drive": "bare_storage",
    "Smartwatch": "smartwatch",
    "Game Console": "game_console",
    "Remote Control": "other",
    "Monitor": "other",
    "Webcam": "other",
    "Camera": "other",
}

# EWASTE_RAG_NO_MODEL=1 skips Ollama: the rules and reviewed content still work without it.
RAG_NO_MODEL = USE_FAKES or os.environ.get("EWASTE_RAG_NO_MODEL") == "1"
RAG_DB = RAG_DIR / rag_config.DEFAULT_DB

# Friendlier text for the answer values the RAG accepts. Keyed by (field, value), then by value.
ANSWER_TEXT = {
    "unknown": "Not sure",
    "ok": "No, it looks fine",
    "swollen_or_damaged": "Yes, swollen or damaged",
    "personal": "Personal",
    "work_school": "Work or school",
    "trade_in": "Trade it in",
    "not_tried": "Not tried yet",
    "not_done": "Not yet",
    "not_needed": "Nothing to keep",
    "high": "Yes, highly sensitive",
    ("intent.data_sensitivity", "personal"): "No, just personal data",
    ("intent.erase_result", "done"): "Yes, it worked",
    ("intent.erase_result", "failed"): "Yes, it failed",
}

DESTINATION_TEXT = {
    rag_rules.BATTERY: "battery handling",
    rag_rules.ADMIN: "your IT administrator",
    rag_rules.SHOP: "a device repair shop",
    rag_rules.SANITIZE: "a data sanitization service",
}


@st.cache_resource(show_spinner=False)
def get_classifier():
    """Load the models once and share them. The lock keeps it to one photo at a time."""
    # No preset: the built-in config is the Grounded-SAM + RAM++ pipeline. The old
    # vocabulary-prompted Grounding DINO pipeline is still available as presets=["baseline"].
    if USE_FAKES:
        sets = list(FAKE_SETS)
    else:
        # The config's checkpoint path is relative to the working directory, and Streamlit is
        # started from the repo root, so point at the file absolutely.
        sets = [f"pipeline.detector.params.ram_checkpoint={RAM_CHECKPOINT}"]
    return ElectronicsClassificationPipeline(sets=sets), threading.Lock()


# Keyed on the photo, so a rerun during a slow classification waits for it instead of repeating it.
@st.cache_data(show_spinner=False, max_entries=8)
def classify(photo: bytes):
    """Return the annotated image and the detected items, most confident first."""
    image = load_image(io.BytesIO(photo))
    pipeline, lock = get_classifier()
    with lock:
        annotated, result = pipeline.run(image)
    items = [item.model_dump(by_alias=True) for item in result.items]
    items.sort(key=lambda item: item["detector_confidence"], reverse=True)
    return annotated, items


def describe(item: dict) -> str:
    attrs = item["attributes"]
    known = [attrs[k] for k in ("color", "brand", "model") if attrs[k] != "unknown"]
    return " ".join([*known, attrs["category"]])


@st.cache_resource(show_spinner=False)
def get_rag():
    """Build the RAG database from its data/ folder once per server, and pick the model client.

    Returns (db_path, model, problem). Without a database the RAG still applies its escalation
    rules; it only loses the reviewed checklists and passages.
    """
    problem = None
    try:
        rag_store.build(RAG_DIR / rag_config.DEFAULT_DATA_DIR, RAG_DB, date.today())
        db_path = RAG_DB
    except (rag_store.BuildError, OSError) as exc:
        db_path, problem = None, f"The disposal guidance data could not be loaded: {exc}"
    try:
        model = NullClient() if RAG_NO_MODEL else OllamaClient(
            os.environ.get("OLLAMA_URL", rag_config.OLLAMA_URL))
    except UnsafeHostError as exc:
        model, problem = NullClient(), str(exc)
    return db_path, model, problem


def encode_jpeg(image, size: tuple[int, int]) -> str:
    """An RGB array as a base64 JPEG of the given size (what the RAG request expects)."""
    out = io.BytesIO()
    Image.fromarray(image).convert("RGB").resize(size, Image.Resampling.LANCZOS).save(
        out, format="JPEG", quality=90)
    return base64.b64encode(out.getvalue()).decode("ascii")


def build_rag_request(device: str, image, annotated, item: dict | None, answers: dict) -> dict:
    """The one-object request for ewaste_rag.api.assess, from the photo and the user's answers."""
    height, width = image.shape[:2]
    # The RAG shrinks images to MODEL_IMAGE_SIDE anyway; doing it here keeps the request small
    # and well under its size limits.
    scale = min(1.0, rag_config.MODEL_IMAGE_SIDE / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if annotated is None or annotated.shape[:2] != image.shape[:2]:
        annotated = image  # the two images must be the same size

    if item:
        x1, y1, x2, y2 = (v * scale for v in item["bbox_xyxy"])
        x1, x2 = max(0.0, min(x1, size[0] - 1)), min(float(size[0]), max(x2, x1 + 1))
        y1, y2 = max(0.0, min(y1, size[1] - 1)), min(float(size[1]), max(y2, y1 + 1))
        bbox = [x1, y1, x2, y2]
        category = item["attributes"]["category"]
        label = category if category != "unknown" else device.lower()
        confidence = float(item["detector_confidence"])
    else:
        bbox = [0, 0, size[0], size[1]]  # no detection: the device is the whole photo
        label, confidence = device.lower(), 1.0

    obj = {
        "object_id": "device",
        "bbox_xyxy": bbox,
        "classification": {"label": label[: rag_config.MAX_LABEL], "confidence": confidence},
        # The user confirmed the device, so the RAG skips label mapping.
        "category_choice": DEVICE_TO_CATEGORY.get(device, "other"),
        "state": {},
        "intent": {},
    }
    # Only pass the brand when the detection is the device the user chose.
    brand = item["attributes"]["brand"] if item else "unknown"
    if brand != "unknown" and CATEGORY_TO_DEVICE.get(item["attributes"]["category"]) == device:
        obj["details"] = {"brand": brand[: rag_config.MAX_BRAND], "brand_origin": "classifier"}
    for field, value in answers.items():
        block, key = field.split(".")
        if value != "unknown":
            obj[block][key] = value

    return {
        "request_id": "navewaste",
        "image": {"full": encode_jpeg(image, size), "annotated": encode_jpeg(annotated, size)},
        "objects": [obj],
    }


def get_guidance(device: str, image, annotated, item: dict | None, answers: dict) -> dict:
    """Run the disposal RAG. Returns {"result": ..., "disclaimer": ..., "error": ...}."""
    db_path, model, problem = get_rag()
    request = build_rag_request(device, image, annotated, item, answers)
    response = assess(request, Deps(model=model, db_path=db_path, today=date.today()))
    if response["errors"] or not response["results"]:
        messages = "; ".join(e["message"] for e in response["errors"]) or "No result."
        return {"result": None, "disclaimer": response["disclaimer"],
                "error": f"Disposal guidance is unavailable: {messages}", "problem": problem}
    return {"result": response["results"][0], "disclaimer": response["disclaimer"],
            "error": None, "problem": problem}


def run_pipeline(device: str, zip_code: str, image, annotated, item: dict | None,
                 answers: dict) -> dict:
    # A failed search only affects the drop-off tab; the rest of the plan is still shown.
    dropoffs, dropoff_error = [], None
    try:
        # Sites that do not take the device are listed too, marked with a badge.
        dropoffs = find_recyclers(zip_code, device, include_refused=True)
    except LocatorError as exc:
        dropoff_error = str(exc)
    return {
        "device": device,
        "zip_code": zip_code,
        "guidance": get_guidance(device, image, annotated, item, answers),
        "dropoffs": dropoffs,
        "dropoff_error": dropoff_error,
    }


def answer_text(field: str, value: str) -> str:
    return ANSWER_TEXT.get((field, value)) or ANSWER_TEXT.get(value) or value.replace("_", " ").capitalize()


def ask_situation(device: str | None, photo_id: str) -> dict:
    """The RAG's optional questions. Unanswered ones take the RAG's assumed value."""
    answers = {}
    category = DEVICE_TO_CATEGORY.get(device) if device else None
    with st.expander("About your device (optional, makes the advice safer)"):
        for field, _assumed, prompt, allowed in ASSUMPTIONS:
            if field == "state.disk_encryption" and category != "computer":
                continue
            answers[field] = st.selectbox(
                prompt, ["unknown", *allowed],
                format_func=lambda value, field=field: answer_text(field, value),
                key=f"{field}-{photo_id}",
            )
    return answers


def show_guidance(guidance: dict):
    """The RAG result: escalation first, then the reviewed checklist, notices and sources."""
    if guidance["problem"]:
        st.caption(guidance["problem"])
    if guidance["error"]:
        st.error(guidance["error"])
        return
    r = guidance["result"]
    if r["status"] == "needs_info":
        st.warning("Some details could not be used: "
                   + "; ".join(e["message"] for e in r["errors"]) if r["errors"]
                   else "More information is needed. Answer the questions above and try again.")

    escalation = r["escalation"]
    if escalation:
        where = DESTINATION_TEXT.get(escalation["destination"], escalation["destination"])
        st.error(f"**Get help from {where}.** {escalation['what_to_do']}.", icon=":material/warning:")
        if len(escalation["reasons"]) > 1:
            st.markdown("Why:")
            for reason in escalation["reasons"]:
                go_to = DESTINATION_TEXT.get(reason["go_to"], reason["go_to"])
                st.markdown(f"- {reason['condition']} → {go_to}: {reason['what_to_do']}")
        for link in escalation["links"]:
            st.markdown(f"[{link['title']}]({link['url']})")

    if r["checklist"]:
        st.markdown("**Before you let it go**")
        for i, entry in enumerate(r["checklist"], 1):
            text = f"**{entry['text']}**" if entry["emphasize"] else entry["text"]
            links = " ".join(f"[source]({url})" for url in entry["source_urls"])
            st.markdown(f"{i}. {text} {links}".rstrip())

    if r["maker_link"]:
        st.link_button("Open the maker's official reset guide", r["maker_link"])

    for sentence in r["explanation"]:
        st.markdown(sentence["text"])

    # Scenario rows handled by a rule duplicate the escalation; only show the standalone warnings.
    for row in r["next_steps"]:
        if row["kind"] == "scenario" and row["handled_by"] == "warning":
            st.warning(f"**{row['condition']}:** {row['go_to_text']}")

    for notice in r["notices"]:
        st.info(notice)

    if r["assumptions"]:
        assumed = [f"{a['correct_it']} *{answer_text(a['field'], a['value'])}*" for a in r["assumptions"]
                   if a["value"] != "unknown"]
        if assumed:
            st.caption("We assumed the following. Answer the questions above to change them:")
            for line in assumed:
                st.caption(f"- {line}")

    if r["sources"]:
        st.caption("Sources: " + " · ".join(
            f"[{s['title']}]({s['url']})" if s["url"] else s["title"] for s in r["sources"]))
    st.caption(guidance["disclaimer"])


STATUS_BADGE = {
    "yes": ":green-badge[:material/check: Takes a {device}]",
    "unknown": ":orange-badge[:material/call: Call ahead to confirm]",
    "no": ":red-badge[:material/block: Does not take a {device}]",
}


def show_dropoff(d: dict, device: str):
    """One site's card, with a badge that says whether the site takes the device."""
    with st.container(border=True):
        st.markdown(f"**{d['name']}**")
        st.markdown(STATUS_BADGE[d["device_status"]].format(device=device))
        st.write(f"{d['address']} · {d['distance_mi']} mi")
        contact = [d["phone"], d["email"], f"[Website]({d['url']})" if d["url"] else ""]
        contact = [c for c in contact if c]
        if contact:
            st.markdown(" · ".join(contact))
        if d["accepted"]:
            st.caption(f"Confirmed to take: {', '.join(d['accepted'])}")
        for note in d["notes"]:
            st.markdown(f"- {note}")
        if d["policy_url"]:
            checked = f" · checked {d['policy_checked']}" if d["policy_checked"] else ""
            st.caption(f"[What they accept]({d['policy_url']}){checked}")

st.title("NavE-Waste")
st.caption("Upload an image of your old device to get safe wipe steps and nearby drop-off sites")

with st.sidebar:
    st.title("ADDITIONAL INFO")
    st.divider()
    st.caption("General guidance only. Confirm steps with the manufacturer.")

left, right = st.columns([1, 1], gap="large")
 
with left:
    st.subheader("1. Add a photo")
    source = st.radio("Input", ["Upload", "Camera"], horizontal=True, label_visibility="collapsed")
    if source == "Upload":
        file = st.file_uploader("Device photo", type=["jpg", "jpeg", "png", "heic"])
    else:
        file = st.camera_input("Take a photo")
 
    photo = file.getvalue() if file else None
    image = None
    if photo:
        try:
            image = load_image(io.BytesIO(photo))
            st.image(image, width="stretch")
        except Exception as exc:  # whatever a damaged file raises, the page must stay up
            if not isinstance(exc, InputError):
                logging.exception("Unexpected error while reading the photo")
            st.error("This photo could not be read. Please use a JPG, PNG or HEIC.")
 
with right:
    st.subheader("2. Confirm the device")
    if image is None:
        st.info("Add a photo to get started.")
    else:
        if st.session_state.get("photo") != photo:
            st.session_state.photo = photo
            st.session_state.pop("result", None)  # the old plan was for another photo

        # Widget keys include the photo, so a choice never carries over to the next photo.
        photo_id = hashlib.sha256(photo).hexdigest()[:12]
        try:
            with st.spinner("Identifying device... this can take several minutes."):
                annotated, items = classify(photo)
        except (ConfigError, ImportError, OSError) as exc:
            st.error(f"The classifier could not start: {exc}")
            annotated, items = None, []
        except Exception:  # a model can fail mid-run; the device can still be picked by hand
            logging.exception("Classification failed")
            st.error("The device could not be identified. Pick it below.")
            annotated, items = None, []
        else:
            if not items:
                st.warning("No device was found. Try a closer photo, or pick the device below.")

        if USE_FAKES:
            st.warning("EC_USE_FAKES is on: these results are fake.")

        item = None
        if items:
            item = items[0]
            if len(items) > 1:
                number = st.selectbox(
                    f"{len(items)} possible devices found. Which one is it?",
                    range(len(items)),
                    format_func=lambda i: f"{items[i]['id']}: {describe(items[i])}",
                    key=f"item-{photo_id}",
                )
                item = items[number]
            st.image(annotated, width="stretch")
            st.write(f"Detected: **{describe(item)}** "
                     f"({item['detector_confidence']:.0%} detection confidence)")
            for code in item["warnings"]:
                if code in WARNING_TEXT:
                    st.caption(WARNING_TEXT[code])

        detected = CATEGORY_TO_DEVICE.get(item["attributes"]["category"]) if item else None
        device = st.selectbox(
            "Not right? Pick the correct device:" if detected else "Pick your device:",
            DEVICE_TYPES,
            index=DEVICE_TYPES.index(detected) if detected else None,
            placeholder="Choose a device",
            key=f"device-{photo_id}-{item['id'] if item else 'none'}",
        )

        answers = ask_situation(device, photo_id)

        st.header("Your location")
        zip_code = st.text_input("ZIP code", max_chars=5, placeholder="12345")

        if st.button("Get disposal plan", type="primary", disabled=not (zip_code and device)):
            st.session_state.pop("result", None)  # do not keep showing the plan for another ZIP
            try:
                zip_code = normalize_zip(zip_code)
            except LocatorError as exc:
                st.error(str(exc))
            else:
                with st.spinner("Preparing your disposal plan..."):
                    st.session_state.result = run_pipeline(device, zip_code, image, annotated,
                                                           item, answers)
        if not zip_code:
            st.caption("Enter a ZIP code to continue.")
 
result = st.session_state.get("result")
if result and image is not None:
    st.divider()
    st.header(f"Next Steps")

    tab_wipe, tab_drop = st.tabs(["Prepare your device", "Where to drop it off"])

    with tab_wipe:
        show_guidance(result["guidance"])

    with tab_drop:
        dropoffs = result["dropoffs"]
        device = result["device"].lower()
        area = f"within {RADIUS_MILES} miles of {result['zip_code']}"
        confirmed = sum(d["device_status"] == "yes" for d in dropoffs)
        if result["dropoff_error"]:
            st.error(result["dropoff_error"])
        elif not dropoffs:
            st.info(f"No NYC electronics drop-off sites were found {area}.")
        else:
            noun = "site" if len(dropoffs) == 1 else "sites"
            st.write(f"{len(dropoffs)} {noun} {area}, nearest first. "
                     f"{confirmed} {'is' if confirmed == 1 else 'are'} confirmed to take a {device}.")
        # Every nearby site is listed; the badge on each card says whether it takes the device.
        for d in dropoffs:
            show_dropoff(d, device)
        if dropoffs:
            st.caption("Drop-off site locations are from NYC Open Data. Contact details also come from "
                       "OpenStreetMap (© OpenStreetMap contributors) and the sites' own websites. "
                       "Accepted items are from each organization's own website and can change. "\
                       "Distances are straight-line miles from the center of "
                       "the ZIP code. Verify hours before visiting.")

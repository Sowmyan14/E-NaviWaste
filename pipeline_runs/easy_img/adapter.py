"""Classifier output -> disposal RAG request.

Follows app.py's build_rag_request (images at 1280 px JPEG q90; label = VLM category;
confidence = detector confidence; brand when known), with three differences for a first pass:
every detected object is sent, the SAM mask is sent as a polygon (the classifier's JSON has
no masks, so they come from masks.npz), and no category_choice/state/intent is sent.
"""
import base64, io, json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
result = json.loads((OUT / "classifier_output.json").read_text())
masks = np.load(OUT / "masks.npz")
width, height = result["image_width"], result["image_height"]
scale = min(1.0, 1280 / max(width, height))
size = (round(width * scale), round(height * scale))


def jpeg(name):
    out = io.BytesIO()
    Image.open(OUT / name).convert("RGB").resize(size, Image.Resampling.LANCZOS).save(out, "JPEG", quality=90)
    return base64.b64encode(out.getvalue()).decode("ascii")


objects = []
for item in result["items"]:
    attrs = item["attributes"]
    label = attrs["category"] if attrs["category"] != "unknown" else item["detector_phrase"]
    obj = {"object_id": item["id"],
           "classification": {"label": label, "confidence": item["detector_confidence"]}}
    polygon = []
    if item["id"] in masks:
        # The RAG takes one polygon per object, so use the largest outline of the mask.
        found, _ = cv2.findContours(masks[item["id"]].astype(np.uint8), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
        if found:
            largest = max(found, key=cv2.contourArea)
            total = sum(cv2.contourArea(c) for c in found)
            simple = cv2.approxPolyDP(largest, 2.0, True)[:, 0, :]
            polygon = [[round(float(np.clip(x * size[0] / width, 0, size[0])), 1),
                        round(float(np.clip(y * size[1] / height, 0, size[1])), 1)] for x, y in simple]
            print(f"{item['id']}: {len(found)} mask region(s), largest holds "
                  f"{cv2.contourArea(largest) / total:.2%} of the area, {len(polygon)} polygon points")
    if len(polygon) >= 3:
        obj["mask"] = polygon
    else:
        obj["bbox_xyxy"] = [round(v * scale, 1) for v in item["bbox_xyxy"]]
    if attrs["brand"] != "unknown":
        obj["details"] = {"brand": attrs["brand"]}
    objects.append(obj)

request = {"request_id": "easy_img", "image": {"full": jpeg("input.jpg"), "annotated": jpeg("annotated.png")},
           "objects": objects}
(OUT / "rag_request.json").write_text(json.dumps(request, indent=2))
print(json.dumps({**request, "image": {k: f"<{len(v)} base64 chars, {size[0]}x{size[1]}>" for k, v in request["image"].items()},
                  "objects": [{**o, "mask": f"<{len(o['mask'])} points>"} if "mask" in o else o for o in objects]}))

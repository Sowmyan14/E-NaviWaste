"""Run the classifier exactly as app.py configures it, and keep the masks and trace.

detect() + classify() is what pipeline.run() does; the only extra step is releasing the
detection models in between to free memory on this 16 GB machine.
"""
import json, logging, sys, time
from pathlib import Path

import numpy as np
import pillow_heif
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "electronics_classifier" / "src"))
logging.basicConfig(level=logging.INFO, filename=OUT / "classifier.log", filemode="w",
                    format="%(levelname)s %(name)s: %(message)s")
logging.captureWarnings(True)

from electronics_classifier import ElectronicsClassificationPipeline
from electronics_classifier.cli import load_image
from electronics_classifier.trace import PipelineTrace

pillow_heif.register_heif_opener()
checkpoint = ROOT / "electronics_classifier" / "checkpoints" / "ram_plus_swin_large_14m.pth"
times = {}
t = time.time()
image = load_image(OUT / "input_easy_img-1.HEIC")
times["load_image"] = time.time() - t
t = time.time()
pipeline = ElectronicsClassificationPipeline(sets=[f"pipeline.detector.params.ram_checkpoint={checkpoint}"])
times["build_pipeline"] = time.time() - t

# Observe (not change) what RAM++ returned and the phrases sent to Grounding DINO.
seen = {}
tag, phrases = pipeline.detector._tag_image, pipeline.detector.prompt_phrases
pipeline.detector._tag_image = lambda im: seen.setdefault("ram_tags_raw", tag(im))
pipeline.detector.prompt_phrases = lambda im: seen.setdefault("prompt_phrases", phrases(im))

trace = PipelineTrace()
t = time.time()
detected = pipeline.detect(image, trace)
times["detect_and_segment"] = time.time() - t
pipeline.release_detection_models()
import gc, torch
gc.collect()
if torch.backends.mps.is_available():
    torch.mps.empty_cache()
t = time.time()
annotated, result = pipeline.classify(detected, trace)
times["vlm_postprocess_render"] = time.time() - t

Image.fromarray(image).save(OUT / "input.jpg", quality=92)
Image.fromarray(annotated).save(OUT / "annotated.png")
(OUT / "classifier_output.json").write_text(json.dumps(result.model_dump(by_alias=True, mode="json"), indent=2))
np.savez_compressed(OUT / "masks.npz", **{i.detection.detection_id: i.mask for i in detected.items if i.mask is not None})
dump = lambda dets: [d.model_dump(mode="json") for d in dets]
(OUT / "classifier_trace.json").write_text(json.dumps({
    **seen,
    "raw_detections": dump(trace.raw_detections),
    "mapped_detections": dump(trace.mapped_detections),
    "filter_steps": {name: dump(d) for name, d in trace.filter_steps},
    "detections": dump(trace.detections),
    "vlm_replies": trace.vlm_replies,
    "attributes_before": trace.attributes_before,
    "dropped_not_electronic": trace.dropped_not_electronic,
    "segmentation_failed": detected.segmentation_failed,
    "seconds": times,
}, indent=2, default=str))
print(json.dumps(times))

"""V cases at module level (the end-to-end run is in test_api.py)."""
from ewaste_rag.schemas import parse_request

from helpers import base_request, make_image_b64, obj_with, second_object

EMAIL = "someone@example.com"


def codes(errors):
    return [e["code"] for e in errors]


def test_v01_base_request_valid():
    parsed = parse_request(base_request())
    assert parsed.errors == [] and len(parsed.objects) == 1 and parsed.objects[0].valid
    assert parsed.objects[0].brand == "Apple"


def test_v02_unknown_top_level_field():
    req = base_request()
    req["surprise"] = 1
    assert "unknown_field" in codes(parse_request(req).errors)


def test_v03_annotated_other_size():
    req = base_request()
    req["image"]["annotated"] = make_image_b64(size=(300, 150))
    assert "image_size_mismatch" in codes(parse_request(req).errors)


def test_v04_not_jpeg_or_png():
    req = base_request()
    req["image"]["full"] = make_image_b64(fmt="GIF")
    assert "image_unreadable" in codes(parse_request(req).errors)
    req["image"]["full"] = "data:image/png;base64," + make_image_b64(fmt="PNG")
    assert "image_unreadable" in codes(parse_request(req).errors)


def test_v05_one_bad_mask_does_not_fail_the_other_object():
    req = second_object(base_request())
    req["objects"][0]["mask"] = [[20, 10], [140, 10], [9999, 120]]
    parsed = parse_request(req)
    assert parsed.errors == []
    assert codes(parsed.objects[0].errors) == ["invalid_mask"]
    assert parsed.objects[1].valid


def test_v06_confidence_out_of_range():
    parsed = parse_request(obj_with(base_request(), classification={"label": "smartphone", "confidence": 1.2}))
    assert codes(parsed.objects[0].errors) == ["invalid_field"]


def test_v07_duplicate_object_id():
    req = second_object(base_request(), object_id="obj-1")
    assert "duplicate_object_id" in codes(parse_request(req).errors)


def test_v08_eleven_objects():
    req = base_request()
    req["objects"] = [dict(req["objects"][0], object_id=f"o{i}") for i in range(11)]
    assert "too_many_objects" in codes(parse_request(req).errors)


def test_v09_email_in_question_never_echoed():
    parsed = parse_request(obj_with(base_request(), question=f"mail me at {EMAIL}"))
    obj = parsed.objects[0]
    assert codes(obj.errors) == ["forbidden_data"]
    assert EMAIL not in repr(obj.errors) and obj.question is None


def test_v10_fifteen_digits_in_label():
    digits = "123456789012345"
    parsed = parse_request(obj_with(base_request(), classification={"label": f"phone {digits}", "confidence": 0.9}))
    assert codes(parsed.objects[0].errors) == ["forbidden_data"]
    assert digits not in repr(parsed.objects[0].errors)
    spaced = "1234 5678-9012 345"
    parsed = parse_request(obj_with(base_request(), question=spaced))
    assert codes(parsed.objects[0].errors) == ["forbidden_data"]


def test_v12_password_field_rejected():
    parsed = parse_request(obj_with(base_request(), state={"password": "hunter2"}))
    obj = parsed.objects[0]
    assert codes(obj.errors) == ["unknown_field"] and "hunter2" not in repr(obj.errors)


def test_unknown_key_with_private_text_is_not_echoed():
    req = base_request()
    req["objects"][0][EMAIL] = 1
    assert EMAIL not in repr(parse_request(req).objects[0].errors)


def test_bbox_fallback_becomes_four_point_polygon():
    req = base_request()
    del req["objects"][0]["mask"]
    req["objects"][0]["bbox_xyxy"] = [10, 10, 100, 100]
    obj = parse_request(req).objects[0]
    assert obj.valid and len(obj.polygon) == 4


def test_missing_mask_and_both_masks():
    req = base_request()
    del req["objects"][0]["mask"]
    assert codes(parse_request(req).objects[0].errors) == ["invalid_mask"]
    req = base_request()
    req["objects"][0]["bbox_xyxy"] = [1, 1, 5, 5]
    assert codes(parse_request(req).objects[0].errors) == ["invalid_field"]


def test_unknown_answer_value_is_treated_as_not_sent():
    obj = parse_request(obj_with(base_request(), state={"battery": "unknown"})).objects[0]
    assert obj.valid and "battery" not in obj.state


def test_invalid_object_id_reported_by_position():
    req = obj_with(base_request(), object_id="bad id!")
    obj = parse_request(req).objects[0]
    assert obj.display_id == "#1" and codes(obj.errors) == ["invalid_field"]


def test_brand_unknown_text_kept_raw_for_later_cleaning():
    obj = parse_request(obj_with(base_request(), details={"brand": "  "})).objects[0]
    assert obj.valid and obj.brand is None


def test_images_metadata_stripped():
    import io
    from PIL import Image
    exif = Image.Exif()
    exif[0x010F] = "SecretMaker"
    req = base_request()
    req["image"]["full"] = make_image_b64(exif=exif.tobytes())
    parsed = parse_request(req)
    assert parsed.errors == []
    reread = Image.open(io.BytesIO(parsed.full.model_bytes))
    assert not reread.getexif() and b"SecretMaker" not in parsed.full.model_bytes

"""One table of devices: what the classifier, the disposal RAG and the locator each call them."""
from __future__ import annotations

from dataclasses import dataclass

from ewaste_rag.mapping import clean_label


@dataclass(frozen=True)
class Device:
    name: str  # shown in the dropdown
    rag: str  # disposal guidance category (ewaste_rag.config.CATEGORY_IDS)
    locator: str | None  # column in acceptance.csv, or None if the drop-off data does not cover it
    match: tuple[str, ...]  # labels that mean this device, written as clean_label() returns them


def _row(name: str, rag: str, locator: str | None, match: str) -> Device:
    return Device(name, rag, locator, tuple(word.strip() for word in match.split(",")))


DEVICE_TABLE = (
    _row("Phone", "phone_tablet", "Phone",
         "phone, smartphone, mobile, mobile phone, cell phone, android phone, flip phone, iphone"),
    _row("Laptop", "computer", "Laptop", "laptop, notebook computer, macbook, chromebook, ultrabook"),
    _row("Tablet", "phone_tablet", "Tablet", "tablet, ipad"),
    _row("Television", "tv_streaming", "Television", "television, tv, smart tv, led tv"),
    _row("Router", "router", "Router", "router, wifi router, wi fi router, wireless router, internet router"),
    _row("Hard Drive", "bare_storage", "Hard Drive",
         "hard drive, external hard drive, external disk, ssd, solid state drive"),
    _row("Smartwatch", "smartwatch", "Smartwatch",
         "smartwatch, smart watch, apple watch, fitness tracker, fitness band"),
    _row("Modem", "router", "Modem", "modem, cable modem"),
    _row("Smart Speaker", "tv_streaming", "Smart Speaker", "smart speaker, amazon echo"),
    _row("Remote Control", "other", "Remote Control", "remote control, tv remote"),
    _row("Game Console", "game_console", "Game Console",
         "game console, gaming console, handheld console, playstation, xbox, nintendo switch"),
    _row("Monitor", "other", "Monitor", "monitor, computer monitor, computer screen"),
    _row("Webcam", "other", "Webcam", "webcam, web camera"),
    _row("Camera", "other", "Camera", "camera, digital camera, dslr"),
    # The devices below have no column in acceptance.csv, so their drop-off sites say "call ahead".
    _row("Desktop Computer", "computer", None, "desktop computer, computer, pc, tower pc, imac"),
    _row("Streaming Device", "tv_streaming", None, "streaming device, streaming stick"),
    _row("Flash Storage", "bare_storage", None, "usb stick, usb flash drive, flash drive, thumb drive, memory card, sd card"),
    _row("Printer", "home_printer", None, "printer, inkjet printer, laser printer, all in one printer"),
    _row("Copier", "copier", None, "copier, photocopier, office copier"),
    _row("E-reader", "ereader", None, "e reader, ereader, ebook reader, kindle"),
    _row("Appliance", "appliance", None,
         "washing machine, washer, dryer, oven, microwave, microwave oven, robot vacuum"),
    _row("Cooling Appliance", "cooling_appliance", None,
         "refrigerator, fridge, mini fridge, freezer, window air conditioner, dehumidifier"),
    _row("Charger", "other", None, "charger, phone charger, laptop charger, power adapter"),
    _row("Cable", "other", None, "cable, charging cable, hdmi cable"),
    _row("Power Strip", "other", None, "power strip, extension cord"),
    _row("USB Hub", "other", None, "usb hub, usb adapter hub"),
)

BY_NAME = {device.name: device for device in DEVICE_TABLE}
_BY_LABEL = {word: device for device in DEVICE_TABLE for word in device.match}


def match_device(label: str) -> Device | None:
    """The device a label names, or None. Whole labels only: "phone case" is not a phone."""
    return _BY_LABEL.get(clean_label(label))

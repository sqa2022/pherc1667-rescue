"""Put a bounded, reversible CT volume into a standalone local page."""

import base64
import json
import zlib
from pathlib import Path


def write_view(path, data, labels, origin, scan):
    def encode(a):
        return base64.b64encode(zlib.compress(a.tobytes(), 3)).decode("ascii")

    info = {
        "shape": data.shape,
        "origin": list(origin),
        "pitch": scan.microns,
        "ct": encode(data),
        "labels": encode(labels),
    }
    page = Path(__file__).with_name("sections.html").read_text(encoding="utf8")
    with Path(path).open("x", encoding="utf8") as out:
        out.write(page.replace("/*DATA*/null", json.dumps(info, separators=(",", ":"))))

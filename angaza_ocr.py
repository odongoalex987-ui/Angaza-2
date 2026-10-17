"""ANGAZA photo register: printable attendance sheets and a reader for phone photos of them.

How it works (optical mark recognition, not handwriting reading):
  1. make_sheet_pdf() prints a register with four ArUco corner markers, a QR code naming the class,
     page and learner numbers, and two boxes per learner: Present and Absent.
  2. The teacher ticks ONE box per learner and photographs the sheet.
  3. read_register() finds the corner markers, straightens the sheet, measures how much ink is in each
     box, and returns present/absent with a confidence score. Rows it is unsure about are flagged for
     the teacher to check. Nothing is saved without the teacher's confirmation.

Works with OpenCV >= 4.7 (cv2.aruco.ArucoDetector), numpy, pandas, Pillow.
"""
from __future__ import annotations

import io
import zlib

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# ---------------- Sheet geometry (A4 at 150 dpi) ----------------
W, H = 1240, 1754
MK = 90                      # marker size (px)
MK_POS = {0: (50, 50), 1: (W - 50 - MK, 50), 2: (W - 50 - MK, H - 50 - MK), 3: (50, H - 50 - MK)}  # TL, TR, BR, BL
QR_BOX = (1010, 170, 150)    # x, y, size of the QR code (below the top-right marker)
ROW0, ROW_H, ROWS_PER_PAGE = 330, 38, 34
BOX = 32                     # tick box size (px)
X_PRESENT, X_ABSENT = 760, 920
INSET = 7                    # ignore the printed box border when measuring ink

MARK_T = 0.07                # ink fraction above which a box counts as marked
CHECK_BELOW = 0.6            # rows with confidence below this go to the teacher

_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def _font(size):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _qr_image(text, size):
    enc = cv2.QRCodeEncoder.create()
    q = enc.encode(text)
    return cv2.resize(q, (size, size), interpolation=cv2.INTER_NEAREST)


def _crc(ids):
    return format(zlib.crc32(",".join(ids).encode()), "08x")


def row_top(i):
    return ROW0 + i * ROW_H


def box_rect(i, which):
    x = X_PRESENT if which == "present" else X_ABSENT
    y = row_top(i) + (ROW_H - BOX) // 2
    return x, y, BOX, BOX


# ---------------- Printable sheets ----------------
def make_sheet_images(learner_ids, class_label="Class", school_label=""):
    """Return a list of PIL images, one per page (34 learners per page)."""
    ids = [str(x) for x in learner_ids]
    pages = [ids[i:i + ROWS_PER_PAGE] for i in range(0, len(ids), ROWS_PER_PAGE)] or [[]]
    out = []
    f_title, f_text, f_small = _font(34), _font(22), _font(18)
    for p, chunk in enumerate(pages, start=1):
        img = Image.new("L", (W, H), 255)
        d = ImageDraw.Draw(img)
        for mid, (x, y) in MK_POS.items():
            img.paste(Image.fromarray(cv2.aruco.generateImageMarker(_DICT, mid, MK)), (x, y))
        qx, qy, qs = QR_BOX
        payload = f"ANGAZA1|{class_label}|{p}/{len(pages)}|{len(chunk)}|{_crc(chunk)}"
        img.paste(Image.fromarray(_qr_image(payload, qs)), (qx, qy))
        d.text((170, 60), "ANGAZA attendance register", font=f_title, fill=0)
        d.text((170, 110), f"{school_label}  {class_label}".strip(), font=f_text, fill=0)
        d.text((170, 145), f"Page {p} of {len(pages)}", font=f_text, fill=0)
        d.text((170, 190), "Date: ____ / ____ / ______", font=f_text, fill=0)
        d.text((80, 240), "Tick ONE box for each learner. Keep the four black corners in the photo.",
               font=f_small, fill=0)
        d.text((X_PRESENT - 22, ROW0 - 40), "Present", font=f_text, fill=0)
        d.text((X_ABSENT - 18, ROW0 - 40), "Absent", font=f_text, fill=0)
        for i, lid in enumerate(chunk):
            y = row_top(i)
            if i % 2 == 0:
                d.rectangle([150, y, 1100, y + ROW_H], fill=242)
            d.text((165, y + 7), f"{(p - 1) * ROWS_PER_PAGE + i + 1:>3}.", font=f_text, fill=90)
            d.text((235, y + 7), f"Learner {lid}", font=f_text, fill=0)
            for which in ("present", "absent"):
                x, by, w, h = box_rect(i, which)
                d.rectangle([x, by, x + w, by + h], fill=255, outline=0, width=2)
        out.append(img)
    return out


def make_sheet_pdf(learner_ids, class_label="Class", school_label=""):
    """Printable PDF (bytes) of the register for these learners."""
    pages = [im.convert("RGB") for im in make_sheet_images(learner_ids, class_label, school_label)]
    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:], resolution=150)
    return buf.getvalue()


# ---------------- Reading a photo ----------------
def _to_bgr(img):
    if isinstance(img, np.ndarray):
        return img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if isinstance(img, Image.Image):
        return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    if hasattr(img, "getvalue"):
        data = img.getvalue()
    elif hasattr(img, "read"):
        data = img.read()
    elif isinstance(img, (bytes, bytearray)):
        data = bytes(img)
    else:  # a file path
        with open(img, "rb") as fh:
            data = fh.read()
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError("Could not open the image.")
    return arr


def _find_markers(gray):
    det = cv2.aruco.ArucoDetector(_DICT, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    found = {}
    if ids is not None:
        for c, i in zip(corners, ids.flatten()):
            if int(i) in MK_POS:
                found[int(i)] = c.reshape(4, 2)
    return found


def straighten(img):
    """Find the corner markers and return the sheet warped to the printed layout (W x H, BGR)."""
    bgr = _to_bgr(img)
    scale = 2000.0 / max(bgr.shape[:2])
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    s = scale if scale < 1 else 1.0
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    found = _find_markers(gray)
    if len(found) < 4:
        found2 = _find_markers(cv2.equalizeHist(gray))   # second try for dim photos
        if len(found2) > len(found):
            found = found2
    if len(found) < 3:
        raise ValueError(f"Found {len(found)} of 4 corner markers. Retake the photo with all four black "
                         "corners visible, the sheet flat, and no shadow over the corners.")
    src, dst = [], []
    for mid, c in found.items():
        x, y = MK_POS[mid]
        src.extend(c / s)
        dst.extend([(x, y), (x + MK, y), (x + MK, y + MK), (x, y + MK)])
    Hm, _ = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 4.0)
    return cv2.warpPerspective(bgr, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))


def _read_qr(sheet):
    qx, qy, qs = QR_BOX
    crop = cv2.cvtColor(sheet[max(qy - 30, 0):qy + qs + 30, max(qx - 30, 0):qx + qs + 30], cv2.COLOR_BGR2GRAY)
    big = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    otsu = cv2.threshold(cv2.GaussianBlur(big, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    text = ""
    for candidate in (crop, big, otsu):                  # a few tries: plain, enlarged, black-and-white
        try:
            text, _, _ = cv2.QRCodeDetector().detectAndDecode(candidate)
        except cv2.error:
            text = ""
        if text:
            break
    if text and text.startswith("ANGAZA1|"):
        _, label, page, count, crc = text.split("|")
        p, n = (int(v) for v in page.split("/"))
        return {"class": label, "page": p, "pages": n, "count": int(count), "crc": crc}
    return None


def _ink(gray, i, which):
    x, y, w, h = box_rect(i, which)
    inner = gray[y + INSET:y + h - INSET, x + INSET:x + w - INSET].astype(np.float32)
    ring = gray[y - 10:y + h + 10, x - 10:x + w + 10].astype(np.float32)
    paper = float(np.percentile(ring, 90))                # local paper brightness (handles shadows)
    return float((inner < 0.62 * paper).mean())


def read_register(img, learner_ids, page=None):
    """Read a photo of an ANGAZA register.

    Returns {"table": DataFrame[learner_id, present, confidence, check, note],
             "annotated": RGB numpy image, "page": int, "class": str or None, "needs_check": int}.
    learner_ids: the class list in the same order it was printed. The QR code on the sheet says which
    page this is and carries a checksum of that page's learners, so a changed class list is detected.
    If the QR code cannot be read, the page is taken as `page` (default 1) and a warning is returned.
    """
    sheet = straighten(img)
    gray = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY)
    info = _read_qr(sheet)
    all_ids = [str(x) for x in learner_ids]
    pg = info["page"] if info else (page or 1)
    label = info["class"] if info else None
    ids = all_ids[(pg - 1) * ROWS_PER_PAGE: pg * ROWS_PER_PAGE]
    warning = None
    if not info:
        warning = f"Could not read the code on the sheet; assumed page {pg}. Check the learner numbers."
    elif info["count"] != len(ids) or info["crc"] != _crc(ids):
        warning = ("This sheet was printed for a different class list. Print a new register, "
                   "or check every row carefully.")

    rows, ann = [], sheet.copy()
    for i, lid in enumerate(ids):
        p, a = _ink(gray, i, "present"), _ink(gray, i, "absent")
        hi, lo = max(p, a), min(p, a)
        pm, am = p >= MARK_T, a >= MARK_T
        if pm != am:                                     # exactly one box marked
            present = pm
            conf = min(1.0, (hi - lo) / 0.12) * min(1.0, hi / 0.12)
            note = ""
        elif pm and am:                                  # both marked
            present = p > a
            conf = 0.3 if hi / max(lo, 1e-6) > 2.5 else 0.1
            note = "Both boxes marked"
        else:                                            # nothing marked
            present = p >= a
            conf = 0.2 if hi > MARK_T / 2 else 0.0
            note = "Faint mark" if hi > MARK_T / 2 else "No mark"
        conf = round(float(conf), 2)
        check = conf < CHECK_BELOW
        if check and not note:
            note = "Faint mark"
        rows.append({"learner_id": lid, "present": bool(present), "confidence": conf,
                     "check": check, "note": note, "ink_present": round(p, 3), "ink_absent": round(a, 3)})
        colour = (0, 165, 255) if check else ((60, 140, 60) if present else (40, 40, 200))
        for which in ("present", "absent"):
            x, y, w, h = box_rect(i, which)
            thick = 3 if (which == "present") == present else 1
            cv2.rectangle(ann, (x - 3, y - 3), (x + w + 3, y + h + 3), colour, thick)
        if check:
            cv2.putText(ann, "CHECK", (X_ABSENT + 50, row_top(i) + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
    table = pd.DataFrame(rows, columns=["learner_id", "present", "confidence", "check", "note",
                                        "ink_present", "ink_absent"])
    return {"table": table[["learner_id", "present", "confidence", "check", "note"]],
            "raw": table,
            "annotated": cv2.cvtColor(ann, cv2.COLOR_BGR2RGB),
            "page": pg, "class": label, "needs_check": int(table.check.sum()), "warning": warning}

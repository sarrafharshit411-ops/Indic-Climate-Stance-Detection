"""Strict, in-memory evaluation CSV I/O shared by Streamlit, CLI and API."""
import csv
import io

LABEL_FORMATS = {
    "Indic archive": {"AGREE": "Favour", "DISAGREE": "Against", "NEUTRAL": "None"},
    "Submission": {"AGREE": "AGREES", "DISAGREE": "DISAGREES", "NEUTRAL": "NEUTRAL"},
    "Original": {"AGREE": "agrees", "DISAGREE": "disagrees", "NEUTRAL": "neutral"},
}
MAX_BYTES = 8 * 1024 * 1024


def input_rows(payload):
    if len(payload) > MAX_BYTES:
        raise ValueError("CSV exceeds 8 MiB.")
    reader = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != ["Id", "text"]:
        raise ValueError("Expected exactly Id,text.")
    rows = []
    seen = set()
    for number, row in enumerate(reader, 2):
        if len(row) != 2 or not all(value.strip() for value in row):
            raise ValueError(f"Missing ID or text, or invalid field count at record {number}.")
        key, text = row
        if key in seen or len(text) > 50000:
            raise ValueError(f"Duplicate ID or oversized text at record {number}.")
        seen.add(key)
        rows.append((key, text))
    if not rows:
        raise ValueError("CSV has no data rows.")
    return rows


def export(payload, predict_batch, style="Submission", progress=None):
    rows = input_rows(payload)
    mapping = LABEL_FORMATS[style]
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["Id", "label"])
    labels = predict_batch([text for _, text in rows], progress=progress)
    for (key, _), label in zip(rows, labels, strict=True):
        writer.writerow([key, mapping[label]])
    data = stream.getvalue()
    result = list(csv.reader(io.StringIO(data, newline="")))
    if (result[0] != ["Id", "label"] or [r[0] for r in result[1:]] != [r[0] for r in rows]
            or any(len(r) != 2 or r[1] not in mapping.values() for r in result[1:])):
        raise ValueError("Output validation failed.")
    return data.encode("utf-8")


def predictor(uid=None):
    from .registry import best_record
    from .runtime import runtime
    if uid is None:
        record = best_record()
        if not record:
            raise ValueError("No validated model is available.")
        uid = record["id"]
    return lambda texts, progress=None: runtime.classify_many(uid, texts, progress)

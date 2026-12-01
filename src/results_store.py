import csv
import io
import json
import logging
import os
import re
import struct

from datetime import datetime
from s_value_model import calculate_s_value


LOGGER = logging.getLogger("app")
HQ_OUTPUT_DIR = "/app/output_hq"
RESULT_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
RESULT_VIDEO_EXTENSIONS = (".mkv", ".mp4", ".avi", ".mov")
MANUAL_COUNTS_FILENAME = "manual_counts.json"


def extract_id_or_date(filename):
    pattern = r"^(?:(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})-[a-fA-F0-9]{32}|(.+))\.mkv$"
    match = re.match(pattern, filename)
    
    if match:
        return match.group(1) or match.group(2)
    return None


def _result_matches_date(timestamp_value, selected_date=None):
    if not timestamp_value:
        return selected_date is None

    result_date = datetime.fromtimestamp(timestamp_value).date()
    return selected_date is None or result_date == selected_date


def _get_video_duration_seconds(video_path):
    if os.path.splitext(video_path)[1].lower() != ".mkv":
        return None

    return _get_mkv_duration_seconds(video_path)


def _read_ebml_vint(data, offset, *, strip_marker):
    if offset >= len(data):
        return None, offset

    first = data[offset]
    mask = 0x80
    length = 1
    while length <= 8 and not (first & mask):
        mask >>= 1
        length += 1

    if length > 8 or offset + length > len(data):
        return None, offset

    value = first & (mask - 1) if strip_marker else first
    for byte in data[offset + 1:offset + length]:
        value = (value << 8) | byte

    return value, offset + length


def _parse_ebml_float(payload):
    if len(payload) == 4:
        return float(struct.unpack(">f", payload)[0])
    if len(payload) == 8:
        return float(struct.unpack(">d", payload)[0])
    return None


def _parse_ebml_uint(payload):
    value = 0
    for byte in payload:
        value = (value << 8) | byte
    return value


def _get_mkv_duration_seconds(video_path, *, max_header_bytes=2_000_000):
    try:
        with open(video_path, "rb") as video_input:
            data = video_input.read(max_header_bytes)
    except OSError:
        LOGGER.warning("Failed to read MKV header: %s", video_path, exc_info=True)
        return None

    duration_marker = bytes.fromhex("4489")
    duration_index = data.find(duration_marker)
    if duration_index < 0:
        return None

    duration_id, value_offset = _read_ebml_vint(data, duration_index, strip_marker=False)
    if duration_id != 0x4489:
        return None

    duration_size, payload_offset = _read_ebml_vint(data, value_offset, strip_marker=True)
    if duration_size is None or duration_size <= 0:
        return None

    duration_end = payload_offset + duration_size
    if duration_end > len(data):
        return None

    duration_value = _parse_ebml_float(data[payload_offset:duration_end])
    if duration_value is None or duration_value <= 0:
        return None

    timecode_scale = 1_000_000
    scale_marker = bytes.fromhex("2AD7B1")
    scale_index = data.rfind(scale_marker, 0, duration_index)
    if scale_index >= 0:
        scale_id, scale_value_offset = _read_ebml_vint(data, scale_index, strip_marker=False)
        if scale_id == 0x2AD7B1:
            scale_size, scale_payload_offset = _read_ebml_vint(data, scale_value_offset, strip_marker=True)
            scale_end = scale_payload_offset + scale_size if scale_size is not None else len(data) + 1
            if scale_size is not None and scale_size > 0 and scale_end <= len(data):
                parsed_scale = _parse_ebml_uint(data[scale_payload_offset:scale_end])
                if parsed_scale > 0:
                    timecode_scale = parsed_scale

    return duration_value * timecode_scale / 1_000_000_000


def _read_last_nonempty_line(path, *, chunk_size=8192):
    with open(path, "rb") as input_file:
        input_file.seek(0, os.SEEK_END)
        position = input_file.tell()
        buffer = b""

        while position > 0:
            read_size = min(chunk_size, position)
            position -= read_size
            input_file.seek(position)
            buffer = input_file.read(read_size) + buffer
            lines = buffer.splitlines()
            candidates = lines[1:] if position > 0 else lines

            for line in reversed(candidates):
                if line.strip():
                    return line.decode("utf-8")

    return None


def _read_last_csv_row_fast(csv_path):
    last_line = _read_last_nonempty_line(csv_path)
    if not last_line:
        return None

    with open(csv_path, "r", newline="", encoding="utf-8") as csv_input:
        header_line = csv_input.readline()
    if not header_line:
        return None

    reader = csv.DictReader(io.StringIO(header_line + last_line + "\n"))
    return next(reader, None)


def _format_duration(seconds):
    if seconds is None:
        return "-"

    total_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


def _read_result_csv_summary(csv_path):
    if not os.path.isfile(csv_path):
        return {
            "detected_objects_per_class": None,
            "s_value_per_class": None,
        }

    try:
        row = coerce_csv_row(_read_last_csv_row_fast(csv_path))
    except Exception:
        LOGGER.exception("Failed to read result CSV summary: %s", csv_path)
        return {
            "detected_objects_per_class": None,
            "s_value_per_class": None,
        }

    if not row:
        return {
            "detected_objects_per_class": None,
            "s_value_per_class": None,
        }

    return {
        "detected_objects_per_class": row.get("detected_objects_per_class"),
        "s_value_per_class": row.get("s_value_per_class"),
    }


def _read_manual_counts(run_path):
    manual_path = os.path.join(run_path, MANUAL_COUNTS_FILENAME)
    if not os.path.isfile(manual_path):
        return {}
    try:
        with open(manual_path, "r", encoding="utf-8") as manual_input:
            data = json.load(manual_input)
    except Exception as exc:
        LOGGER.warning("Failed to read manual counts %s: %s", manual_path, exc)
        return {}
    per_class = data.get("manual_spore_count_per_class")
    return per_class if isinstance(per_class, dict) else {}


def build_result_metadata(run_id):
    run_path = os.path.join(HQ_OUTPUT_DIR, run_id)
    if not os.path.isdir(run_path):
        return None

    files = []
    latest_mtime = 0
    longest_duration_seconds = None
    for filename in sorted(os.listdir(run_path)):
        full_path = os.path.join(run_path, filename)
        if not os.path.isfile(full_path):
            continue

        stat = os.stat(full_path)
        latest_mtime = max(latest_mtime, stat.st_mtime)
        size_mb = round(stat.st_size / (1024 * 1024), 2)
        files.append({
            "name": filename,
            "path": f"{run_id}/{filename}",
            "size": f"{size_mb} MB",
        })
        if os.path.splitext(filename)[1].lower() in RESULT_VIDEO_EXTENSIONS:
            duration_seconds = _get_video_duration_seconds(full_path)
            if duration_seconds is not None and (
                longest_duration_seconds is None
                or duration_seconds > longest_duration_seconds
            ):
                longest_duration_seconds = duration_seconds

    timestamp = datetime.fromtimestamp(latest_mtime).strftime('%Y-%m-%d %H:%M:%S') if latest_mtime else "-"
    csv_path = os.path.join(run_path, f"{run_id}.csv")
    video_path = os.path.join(run_path, f"{run_id}.mkv")
    csv_summary = _read_result_csv_summary(csv_path)

    return {
        "id": run_id,
        "run_path": run_path,
        "timestamp": timestamp,
        "duration": _format_duration(longest_duration_seconds),
        "duration_seconds": longest_duration_seconds,
        "detected_objects_per_class": csv_summary.get("detected_objects_per_class"),
        "s_value_per_class": csv_summary.get("s_value_per_class"),
        "manual_spore_count_per_class": _read_manual_counts(run_path),
        "files": files,
        "_mtime": latest_mtime,
        "csv_path": csv_path if os.path.isfile(csv_path) else None,
        "video_path": video_path if os.path.isfile(video_path) else None,
    }


def _legacy_result_metrics(detected_objects_per_class, s_value_per_class):
    counts = detected_objects_per_class or {}
    s_values = s_value_per_class or {}
    detected_objects = sum(counts.values()) if counts else None

    if detected_objects is not None:
        if len(counts) == 1 and len(s_values) == 1:
            s_value = next(iter(s_values.values()))
        else:
            s_value = calculate_s_value(detected_objects)
    elif len(s_values) == 1:
        s_value = next(iter(s_values.values()))
    else:
        s_value = None

    return detected_objects, s_value


def _legacy_detection(detection):
    if not isinstance(detection, dict):
        return detection
    legacy = {}
    for key in ("bbox", "class_id", "confidence"):
        if key in detection:
            legacy[key] = detection[key]
    return legacy


def to_legacy_result_metadata(item):
    video_path = item.get("video_path")
    size_mb = (
        round(os.path.getsize(video_path) / (1024 * 1024), 2)
        if video_path
        else None
    )
    return {
        "id": item.get("id"),
        "timestamp": item.get("timestamp"),
        "video_size": f"{size_mb} MB" if size_mb is not None else None,
    }


def to_legacy_csv_row(row):
    legacy = dict(row)
    detected_objects, s_value = _legacy_result_metrics(
        legacy.pop("detected_objects_per_class", None),
        legacy.pop("s_value_per_class", None),
    )
    legacy["s_value"] = s_value
    legacy["total_unique_objects"] = detected_objects
    legacy["detections"] = [
        _legacy_detection(detection)
        for detection in legacy.get("detections", [])
    ]
    return legacy


def resolve_result_video_path(run_id, requested_relative_path=""):
    run_dir = os.path.abspath(os.path.join(HQ_OUTPUT_DIR, run_id))
    if requested_relative_path:
        normalized_relative_path = str(requested_relative_path).replace("\\", "/").lstrip("/")
        if normalized_relative_path.split("/", 1)[0] != run_id:
            raise ValueError("Invalid result video path.")
        candidate_path = os.path.abspath(os.path.join(HQ_OUTPUT_DIR, normalized_relative_path))
        if candidate_path != run_dir and not candidate_path.startswith(run_dir + os.sep):
            raise ValueError("Invalid result video path.")
    else:
        candidate_path = os.path.abspath(os.path.join(run_dir, f"{run_id}.mkv"))

    if os.path.splitext(candidate_path)[1].lower() not in RESULT_VIDEO_EXTENSIONS:
        raise ValueError("Selected result file is not a video.")
    if not os.path.isfile(candidate_path):
        raise FileNotFoundError("Result video not found.")
    return candidate_path


def resolve_result_image_path(requested_relative_path):
    if not isinstance(requested_relative_path, str) or not requested_relative_path:
        raise ValueError("Invalid result image path.")

    normalized_path = requested_relative_path.replace("\\", "/")
    if normalized_path != requested_relative_path or normalized_path.startswith("/"):
        raise ValueError("Invalid result image path.")

    path_parts = normalized_path.split("/")
    if len(path_parts) != 2 or any(part in ("", ".", "..") for part in path_parts):
        raise ValueError("Invalid result image path.")

    run_id, filename = path_parts
    output_root = os.path.realpath(HQ_OUTPUT_DIR)
    run_path = os.path.realpath(os.path.join(output_root, run_id))
    image_path = os.path.realpath(os.path.join(run_path, filename))
    try:
        is_contained = os.path.commonpath([output_root, image_path]) == output_root
    except ValueError:
        is_contained = False

    if not is_contained or os.path.dirname(image_path) != run_path:
        raise ValueError("Invalid result image path.")
    if not is_result_image(filename):
        raise ValueError("Selected result file is not an image.")
    if not os.path.isfile(image_path):
        raise FileNotFoundError("Result image not found.")
    return image_path, normalized_path


def is_result_image(filename):
    return os.path.splitext(filename)[1].lower() in RESULT_IMAGE_EXTENSIONS


def collect_results_metadata(*, analysis_prefix="", selected_date=None, exact_analysis_match=False):
    if not os.path.exists(HQ_OUTPUT_DIR):
        return []

    results = []
    run_dirs = [
        name for name in os.listdir(HQ_OUTPUT_DIR)
        if os.path.isdir(os.path.join(HQ_OUTPUT_DIR, name))
    ]

    for run_id in run_dirs:
        if analysis_prefix:
            if exact_analysis_match:
                if run_id != analysis_prefix:
                    continue
            elif analysis_prefix not in run_id:
                continue

        metadata = build_result_metadata(run_id)
        if metadata is None:
            continue
        if not _result_matches_date(metadata["_mtime"], selected_date):
            continue

        results.append(metadata)

    results.sort(key=lambda item: item["_mtime"], reverse=True)
    return results


def read_last_csv_row(csv_path):
    last_row = None
    with open(csv_path, "r", newline="", encoding="utf-8") as csv_input:
        reader = csv.DictReader(csv_input)
        for row in reader:
            if not row:
                continue
            if not any((value or "").strip() for value in row.values()):
                continue
            last_row = row
    return last_row


def _parse_csv_detections(value):
    if not value or not value.strip():
        return []

    try:
        detections = json.loads(value)
    except json.JSONDecodeError:
        detections = []
        for chunk in value.split("|"):
            chunk = chunk.strip()
            if not chunk:
                continue

            parts = {}
            for item in chunk.split("_"):
                if "=" not in item:
                    continue
                key, raw_value = item.split("=", 1)
                parts[key] = raw_value

            try:
                detections.append({
                    "bbox": [
                        int(parts["x0"]),
                        int(parts["y0"]),
                        int(parts["x1"]),
                        int(parts["y1"]),
                    ],
                    "class_id": int(parts["class"]),
                    "confidence": float(parts["conf"]),
                })
            except (KeyError, TypeError, ValueError):
                LOGGER.warning("Skipping malformed CSV detection chunk: %s", chunk)
        return detections

    return detections if isinstance(detections, list) else []


def _parse_csv_detected_objects_per_class(value):
    if not value or not value.strip():
        return {}

    try:
        detected_objects_per_class = json.loads(value)
    except json.JSONDecodeError:
        LOGGER.warning("Skipping malformed CSV detected_objects_per_class JSON: %s", value)
        return {}

    if not isinstance(detected_objects_per_class, dict):
        return {}

    parsed = {}
    for class_name, count in detected_objects_per_class.items():
        try:
            parsed[str(class_name)] = int(count)
        except (TypeError, ValueError):
            continue
    return parsed


def _parse_csv_s_value_per_class(value):
    if not value or not isinstance(value, str) or not value.strip():
        return {}

    try:
        s_value_per_class = json.loads(value)
    except json.JSONDecodeError:
        LOGGER.warning("Skipping malformed CSV s_value_per_class JSON: %s", value)
        return {}

    if not isinstance(s_value_per_class, dict):
        return {}

    parsed = {}
    for class_name, metric_value in s_value_per_class.items():
        try:
            parsed[str(class_name)] = float(metric_value)
        except (TypeError, ValueError):
            continue
    return parsed


def _coerce_optional_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_optional_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_legacy_result_metrics(row, detected_objects_per_class, s_value_per_class):
    """
    Normalize CSV rows into the current REST shape.

    Old-style single-class runs wrote scalar CSV count columns such as
    `total_unique_objects` or `tilletia_objects` plus `s_value`. V2 REST does
    not expose those legacy field names. Those historical runs were
    Tilletia-only, so the CSV reader folds them into the per-class maps under
    `Tilletia`, making old rows return:
    `detected_objects_per_class: {"Tilletia": count}` and
    `s_value_per_class: {"Tilletia": s_value}`.
    """
    if detected_objects_per_class and not s_value_per_class:
        return (
            detected_objects_per_class,
            {
                class_name: calculate_s_value(count)
                for class_name, count in detected_objects_per_class.items()
            },
        )

    if detected_objects_per_class and s_value_per_class:
        return detected_objects_per_class, s_value_per_class

    object_count = _coerce_optional_int(
        row.get("total_unique_objects") or row.get("tilletia_objects")
    )
    if object_count is None:
        return detected_objects_per_class, s_value_per_class

    legacy_bucket = "Tilletia"
    if not detected_objects_per_class:
        detected_objects_per_class = {legacy_bucket: object_count}

    if not s_value_per_class:
        scalar_s_value = _coerce_optional_float(row.get("s_value"))
        s_value_per_class = {
            legacy_bucket: (
                scalar_s_value
                if scalar_s_value is not None
                else calculate_s_value(object_count)
            )
        }

    return detected_objects_per_class, s_value_per_class


def coerce_csv_row(row):
    if not row:
        return None

    coerced = dict(row)
    for key in ("frame",):
        value = coerced.get(key)
        try:
            coerced[key] = int(value)
        except (TypeError, ValueError):
            pass

    coerced["detections"] = _parse_csv_detections(coerced.get("detections"))
    detected_objects_per_class = _parse_csv_detected_objects_per_class(
        coerced.get("detected_objects_per_class") or coerced.get("class_counts")
    )
    s_value_per_class = _parse_csv_s_value_per_class(
        coerced.get("s_value_per_class") or coerced.get("s_values")
    )
    detected_objects_per_class, s_value_per_class = _normalize_legacy_result_metrics(
        coerced,
        detected_objects_per_class,
        s_value_per_class,
    )
    coerced["detected_objects_per_class"] = detected_objects_per_class
    coerced["s_value_per_class"] = s_value_per_class
    coerced.pop("class_counts", None)
    coerced.pop("s_values", None)
    coerced.pop("total_unique_objects", None)
    coerced.pop("tilletia_objects", None)
    coerced.pop("s_value", None)

    return coerced

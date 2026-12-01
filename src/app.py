import argparse
import auth
import cookies
import cv2
import dashboard_settings
import flask
import json
import logging
import math
import os
import ownership
import requests
import results_store
import socket
import storage
import threading
import time
import tokens
import uuid

from camera_manager import CameraManager
from datetime import datetime
from flasgger import Swagger
from inference_pipeline import StreamPipeline
from model_manager import (
    ModelConflictError,
    ModelManagerError,
    ModelNotFoundError,
    ModelValidationError,
)
from result_ids import generate_unique_result_run_id
from routes import accounts, pages
from routes import models as model_routes
from routes import results as result_routes
from routes import settings as settings_routes
from routes import stage as stage_routes
from routes.models import model_manager
from stream_readers import FileReader, V4L2StreamReader
from werkzeug.middleware.proxy_fix import ProxyFix

LOGGER = logging.getLogger("app")
CONFIG_FILEPATH = "/app/config.json"
UPLOAD_DIR = "/upload"

app = flask.Flask(__name__, template_folder=".")

# --- SWAGGER CONFIGURATION ---
app.config['SWAGGER'] = {
    'title': 'Desktop Inference Pipeline API',
    'uiversion': 3,
    'specs_route': '/api/docs/'  # The URL where Swagger UI will be available
}

# Caddy terminates TLS on :9443 and forwards X-Forwarded-Proto.
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1)

# Initialize Flasgger
swagger = Swagger(app, decorators=[auth.require_permission("swagger:view", html_redirect=True)])
storage.init_storage()

app.register_blueprint(accounts.bp)
app.register_blueprint(pages.bp)
app.register_blueprint(settings_routes.bp)
app.register_blueprint(model_routes.bp)
app.register_blueprint(result_routes.bp)
app.register_blueprint(stage_routes.bp)


@app.after_request
def apply_pending_auth_cookies(response):
    if getattr(flask.g, "_skip_auth_cookie_refresh", False):
        return response

    pending = getattr(flask.g, "_auth_cookie_refresh", None)
    if pending is None:
        return response

    return cookies.set_auth_cookies(
        response,
        pending["access_token"],
        pending["refresh_token"],
        access_max_age=tokens.ACCESS_TOKEN_TTL_SECONDS,
        refresh_max_age=tokens.REFRESH_TOKEN_TTL_SECONDS,
    )

# Global runtime state
pipeline = None  # type: StreamPipeline | None
current_config = {}
last_error = None  # type: str | None


def _resolve_video_input_path(video):
    if not video or os.path.isabs(video):
        return video

    return os.path.join(UPLOAD_DIR, os.path.basename(video))
pipeline_id = None  # type: str | None
pipeline_started_at = None  # type: float | None
pipeline_state_lock = threading.Lock()
last_stop_reason = None  # type: str | None
last_stopped_pipeline_id = None  # type: str | None
run_limit_watchdog_thread = None  # type: threading.Thread | None
RUN_LIMIT_CHECK_INTERVAL_SECONDS = 10
runtime_options = {
    "grid_count_enabled": False,
    "grid_debug_enabled": False,
    "grid_score": None,
    "grid_score_threshold": 0.30,
    "grid_auto_disabled": False,
}
runtime_options_lock = threading.Lock()


def _coerce_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _coerce_score(value):
    if value is None or value == "":
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return max(min(score, 1.0), 0.0)


def _coerce_threshold(value):
    if value is None or value == "":
        return 0.0
    try:
        threshold = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(min(threshold, 1.0), 0.0)


def get_grid_count_enabled():
    with runtime_options_lock:
        return bool(runtime_options.get("grid_count_enabled", False))


def get_grid_score():
    with runtime_options_lock:
        return runtime_options.get("grid_score")


def get_grid_debug_enabled():
    with runtime_options_lock:
        return bool(runtime_options.get("grid_debug_enabled", False))


def get_grid_score_threshold():
    with runtime_options_lock:
        return float(runtime_options.get("grid_score_threshold", 0.30))


def set_grid_count_enabled(enabled, *, auto: bool = False):
    coerced = _coerce_bool(enabled)
    with runtime_options_lock:
        runtime_options["grid_count_enabled"] = coerced
        runtime_options["grid_auto_disabled"] = bool(auto and not coerced)
        return runtime_options["grid_count_enabled"]


def set_grid_score(score):
    coerced = _coerce_score(score)
    with runtime_options_lock:
        runtime_options["grid_score"] = coerced
        return runtime_options["grid_score"]


def set_grid_debug_enabled(enabled):
    coerced = _coerce_bool(enabled)
    with runtime_options_lock:
        runtime_options["grid_debug_enabled"] = coerced
        return runtime_options["grid_debug_enabled"]


def set_grid_score_threshold(value):
    coerced = _coerce_threshold(value)
    with runtime_options_lock:
        runtime_options["grid_score_threshold"] = coerced
        return runtime_options["grid_score_threshold"]


def get_runtime_options():
    with runtime_options_lock:
        return {
            "grid_count_enabled": bool(runtime_options.get("grid_count_enabled", False)),
            "grid_debug_enabled": bool(runtime_options.get("grid_debug_enabled", False)),
            "grid_score": runtime_options.get("grid_score"),
            "grid_score_threshold": float(runtime_options.get("grid_score_threshold", 0.30)),
            "grid_auto_disabled": bool(runtime_options.get("grid_auto_disabled", False)),
        }


def get_grid_api_state():
    options = get_runtime_options()
    return {
        "enabled": options["grid_count_enabled"],
        "debug_enabled": options["grid_debug_enabled"],
        "score": options["grid_score"],
        "score_threshold": options["grid_score_threshold"],
        "auto_disabled": options["grid_auto_disabled"],
    }


def apply_grid_api_update(payload):
    if not isinstance(payload, dict):
        return False

    updated = False

    if "enabled" in payload:
        set_grid_count_enabled(payload.get("enabled"))
        updated = True

    if "debug_enabled" in payload:
        set_grid_debug_enabled(payload.get("debug_enabled"))
        updated = True

    if "score_threshold" in payload:
        set_grid_score_threshold(payload.get("score_threshold"))
        updated = True

    return updated


def is_pipeline_running():
    return any(alive for _, alive in pipeline_thread_states())


def pipeline_thread_states():
    """Return ordered pipeline thread labels and liveness."""
    global pipeline
    thread_specs = [
        ("capture", "capture_t"),
        ("inference", "inference_t"),
        ("grid", "grid_t"),
        ("output", "output_t"),
    ]
    if pipeline is None:
        return [(name, False) for name, _ in thread_specs]

    states: list[tuple[str, bool]] = []
    for name, attr in thread_specs:
        thread = getattr(pipeline, attr, None)
        if thread is not None:
            states.append((name, thread.is_alive()))
    if states:
        return states

    threads = getattr(pipeline, "_threads", None) or []
    fallback_names = [name for name, _ in thread_specs]
    states = []
    for idx, thread in enumerate(threads):
        label = fallback_names[idx] if idx < len(fallback_names) else f"thread_{idx}"
        states.append((label, thread.is_alive()))
    return states


def _stop_pipeline_locked(reason):
    """Tear down the current run and reset global state. Call under pipeline_state_lock."""
    global pipeline, pipeline_id, current_config, pipeline_started_at
    global last_stop_reason, last_stopped_pipeline_id

    stopped_id = pipeline_id
    if pipeline is not None:
        pipeline.__exit__(None, None, None)

    pipeline, pipeline_id, pipeline_started_at = None, None, None
    current_config = {}
    if stopped_id:
        last_stopped_pipeline_id, last_stop_reason = stopped_id, reason
    return stopped_id


def _run_limit_seconds():
    try:
        minutes = int(dashboard_settings.get_dashboard_settings().get("max_run_minutes") or 0)
    except Exception:
        minutes = 0
    if minutes <= 0:
        minutes = 30
    return minutes * 60


def _run_limit_watchdog_loop():
    while True:
        time.sleep(RUN_LIMIT_CHECK_INTERVAL_SECONDS)
        try:
            with pipeline_state_lock:
                if pipeline is None or pipeline_started_at is None:
                    continue
                if time.monotonic() - pipeline_started_at < _run_limit_seconds():
                    continue
                stopped_id = _stop_pipeline_locked("time_limit")
            LOGGER.warning("Auto-stopped run %s after reaching the time limit", stopped_id)
            dashboard_settings.update_dashboard_settings({"analysis_number": ""})
        except Exception:
            LOGGER.exception("Run limit watchdog failed")


def _ensure_run_limit_watchdog():
    global run_limit_watchdog_thread
    with pipeline_state_lock:
        if run_limit_watchdog_thread is not None and run_limit_watchdog_thread.is_alive():
            return
        run_limit_watchdog_thread = threading.Thread(
            target=_run_limit_watchdog_loop,
            name="run-limit-watchdog",
            daemon=True,
        )
        run_limit_watchdog_thread.start()


@app.route("/api/grid", methods=["GET"])
@auth.require_permission("dashboard:view")
def api_get_grid():
    """
    Get the current grid feature state.
    ---
    tags:
      - Grid
    responses:
      200:
        description: Current grid feature state
        schema:
          type: object
          properties:
            enabled:
              type: boolean
              description: True when grid detection and viewport-based counting are enabled.
            debug_enabled:
              type: boolean
              description: True when the rich grid debug overlay is rendered on the output stream.
            score:
              type: number
              description: Current EMA grid quality score in the 0..1 range, or null before the first processed frame.
            score_threshold:
              type: number
              description: EMA score threshold that auto-disables the grid feature. 0 disables auto-off.
            auto_disabled:
              type: boolean
              description: True when the feature was switched off automatically because the EMA score dropped below the threshold.
    """
    return flask.jsonify(get_grid_api_state())


@app.route("/api/grid", methods=["PUT"])
@auth.require_permission("dashboard:configure")
def api_put_grid():
    """
    Update grid feature settings.
    ---
    tags:
      - Grid
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          additionalProperties: false
          properties:
            enabled:
              type: boolean
              description: Enable grid detection, grid overlay, and viewport-based counting.
            debug_enabled:
              type: boolean
              description: Enable the rich grid debug overlay with raw, accumulated, rejected, predicted, and accepted lines.
            score_threshold:
              type: number
              minimum: 0
              maximum: 1
              description: EMA grid score threshold that auto-disables the grid feature. Use 0 to disable auto-off.
    responses:
      200:
        description: Updated grid feature state
        schema:
          type: object
          properties:
            enabled:
              type: boolean
            debug_enabled:
              type: boolean
            score:
              type: number
            score_threshold:
              type: number
            auto_disabled:
              type: boolean
      400:
        description: Missing grid settings in request body
    """
    payload = flask.request.get_json(silent=True) or {}
    if not apply_grid_api_update(payload):
        return flask.jsonify({"error": "Missing grid settings"}), 400

    update_payload = {}
    if "enabled" in payload:
        update_payload["grid_count_enabled"] = payload.get("enabled")
    if "debug_enabled" in payload:
        update_payload["grid_debug_enabled"] = payload.get("debug_enabled")
    if "score_threshold" in payload:
        update_payload["grid_score_threshold"] = payload.get("score_threshold")
    if update_payload:
        try:
            dashboard_settings.update_dashboard_settings(update_payload)
        except (TypeError, ValueError):
            pass

    return flask.jsonify(get_grid_api_state())


@app.route("/api/model-delete", methods=["POST"])
@auth.require_permission("models:manage")
def api_model_delete():
    """
    Delete all stored artifacts for a catalog model.
    ---
    tags:
      - Configuration
    consumes:
      - application/json
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          required:
            - type
            - name
          properties:
            type:
              type: string
              enum: ['ul', 'rf']
              description: Model family.
            name:
              type: string
              description: Catalog model base name.
    responses:
      200:
        description: Deleted artifact list
        schema:
          type: object
          properties:
            type:
              type: string
            name:
              type: string
            deleted:
              type: array
              items:
                type: string
      400:
        description: Invalid payload
      404:
        description: Model not found
      409:
        description: Model is currently running and cannot be deleted
    """
    payload = flask.request.get_json(silent=True) or {}

    try:
        return flask.jsonify(
            model_manager.delete_model(
                payload.get("type"),
                payload.get("name"),
                current_model_path=current_config.get("model_path"),
                pipeline_running=is_pipeline_running(),
            )
        )
    except ModelValidationError as exc:
        return flask.jsonify({"error": str(exc)}), 400
    except ModelNotFoundError as exc:
        return flask.jsonify({"error": str(exc)}), 404
    except ModelConflictError as exc:
        return flask.jsonify({"error": str(exc)}), 409
    except ModelManagerError as exc:
        return flask.jsonify({"error": str(exc)}), 500


@app.route("/api/cameras")
@auth.require_permission("cameras:view")
def api_cameras():
    """
    List attached cameras and their modes.
    ---
    tags:
      - Configuration
    responses:
      200:
        description: List of V4L2 devices and supported modes
        schema:
          type: object
          properties:
            cameras:
              type: array
              items:
                type: object
                properties:
                  device:
                    type: string
                  name:
                    type: string
                  modes:
                    type: array
                    items:
                      type: object
                      properties:
                        width:
                          type: integer
                        height:
                          type: integer
                        fps:
                          type: integer
                        format:
                          type: string
      500:
        description: Camera enumeration failed.
    """
    try:
        cams = CameraManager.get_available_cameras()
        return flask.jsonify({"cameras": cams})
    except Exception as e:
        LOGGER.error(f"Failed to list cameras: {e}")
        return flask.jsonify({"error": str(e)}), 500


def check_port(host, port, timeout=0.1):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except (OSError, ConnectionRefusedError):
        return False


@app.route("/api/status")
@auth.require_permission("status:view")
def api_status():
    """
    Get pipeline status.
    ---
    tags:
      - Control
    responses:
      200:
        description: Current state, threads, and MediaMTX status
        schema:
          type: object
          properties:
            state:
              type: string
              enum: ['idle', 'running']
            pipeline_id:
              type: string
            runtime:
              type: object
              properties:
                grid_count_enabled:
                  type: boolean
                  description: True when the grid feature is enabled.
                grid_score:
                  type: number
                  description: Current EMA grid quality score in the 0..1 range, or null before the first processed frame.
                grid_score_threshold:
                  type: number
                  description: EMA score threshold that auto-disables the grid feature. 0 disables auto-off.
                grid_auto_disabled:
                  type: boolean
                  description: True when the grid feature was auto-disabled by the score threshold.
            mediamtx:
              type: object
              properties:
                whep:
                  type: boolean
                rtsp:
                  type: boolean
            config:
              type: object
              properties:
                video_reference:
                  type: string
                model:
                  type: string
                model_task:
                  type: string
            threads:
              type: array
              items:
                type: string
            elapsed_seconds:
              type: integer
              description: Seconds since the current run started, or null when idle.
            time_limit_seconds:
              type: integer
              description: Run duration limit after which the run is stopped automatically.
            stopped_reason:
              type: string
              enum: ['manual', 'time_limit']
              description: Why the last run was stopped, or null when unknown.
            stopped_pipeline_id:
              type: string
              description: Pipeline id of the last stopped run.
            last_error:
              type: string
    """
    global pipeline_id
    thread_states = pipeline_thread_states()
    live_threads = [name for name, alive in thread_states if alive]
    state = "running" if any(alive for _, alive in thread_states) else "idle"
    
    video_desc = current_config.get("video_description", current_config.get("video", ""))
    pid_value = pipeline_id if pipeline and is_pipeline_running() else "-"
    current_model = current_config.get("model_path", "")

    mtx_whep = check_port("127.0.0.1", 8889)
    mtx_rtsp = check_port("127.0.0.1", 8554)

    started_at = pipeline_started_at
    elapsed_seconds = int(time.monotonic() - started_at) if (pipeline and started_at) else None

    return flask.jsonify({
        "state": state,
        "pipeline_id": pid_value,
        "last_error": last_error,
        "mediamtx": { "whep": mtx_whep, "rtsp": mtx_rtsp }, 
        "runtime": get_runtime_options(),
        "config": {
            "video_reference": video_desc,
            "model": os.path.basename(current_model) if current_model else "",
            "model_task": current_config.get("model_task"),
        },
        "threads": live_threads,
        "elapsed_seconds": elapsed_seconds,
        "time_limit_seconds": _run_limit_seconds(),
        "stopped_reason": last_stop_reason,
        "stopped_pipeline_id": last_stopped_pipeline_id,
    })


def snapshot_options_from_request():
    data = flask.request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return None

    crop = data.get("crop")
    zoom_level = data.get("zoom_level")
    if crop is None or zoom_level is None:
        return None
    if not isinstance(crop, dict):
        raise ValueError("Invalid snapshot crop.")

    try:
        zoom_level = float(zoom_level)
        x = float(crop["x"])
        y = float(crop["y"])
        width = float(crop["width"])
        height = float(crop["height"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("Invalid snapshot crop.")

    values = (zoom_level, x, y, width, height)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Invalid snapshot crop.")
    if zoom_level <= 1 or width <= 0 or height <= 0:
        return None

    return {
        "zoom_level": zoom_level,
        "crop": {"x": x, "y": y, "width": width, "height": height},
    }


@app.route("/api/snapshot", methods=["POST"])
@auth.require_permission("pipeline:snapshot")
def api_snapshot():
    """
    Capture a manual snapshot from the active pipeline.

    Optional JSON body for zoomed snapshots:
    - `zoom_level` controls whether the snapshot is saved as a zoom crop. Use a
      finite number greater than 1 to apply the crop. Values less than or equal
      to 1 save the full current frame. There is no API-enforced maximum.
    - `crop.x` and `crop.y` are the left and top edges of the visible region in
      source-frame pixels. Negative or out-of-frame values are accepted and
      clamped to the frame.
    - `crop.width` and `crop.height` are the crop size in source-frame pixels.
      They must be finite numbers greater than 0 to apply a zoom crop; otherwise
      the full current frame is saved. Oversized values are clamped to the frame.
    - Omit the body, send `{}`, or omit either `zoom_level` or `crop` to save the
      full current frame. If `crop` is present with `zoom_level`, all four crop
      fields are required. Fractional crop values are accepted and rounded when
      the JPEG is written.
    ---
    tags:
      - Control
    parameters:
      - name: body
        in: body
        required: false
        description: Optional zoom crop request. It controls only the saved snapshot image, not the running stream.
        schema:
          type: object
          properties:
            zoom_level:
              type: number
              description: Viewer zoom scale. Use a finite number greater than 1 to request a zoomed snapshot; values less than or equal to 1 save the full frame. The API does not enforce a maximum zoom.
            crop:
              type: object
              description: Source-frame rectangle to save when zoom_level is greater than 1. If crop is missing, the full frame is saved. If crop is present, x, y, width, and height must be finite numbers.
              required:
                - x
                - y
                - width
                - height
              properties:
                x:
                  type: number
                  description: Left edge of the crop in source-frame pixels. Values outside the frame are clamped.
                y:
                  type: number
                  description: Top edge of the crop in source-frame pixels. Values outside the frame are clamped.
                width:
                  type: number
                  description: Crop width in source-frame pixels. Must be greater than 0 to apply a zoom crop; otherwise the full frame is saved.
                height:
                  type: number
                  description: Crop height in source-frame pixels. Must be greater than 0 to apply a zoom crop; otherwise the full frame is saved.
    responses:
      200:
        description: Snapshot saved successfully.
        schema:
          type: object
          properties:
            success:
              type: boolean
            pipeline_id:
              type: string
            filename:
              type: string
              description: Saved snapshot filename. Zoomed snapshots include a -zoom-{level} suffix.
            path:
              type: string
      400:
        description: No pipeline is currently running or the zoom crop payload is invalid.
      504:
        description: Timed out waiting for the next frame.
      500:
        description: Snapshot capture failed.
    """
    global pipeline, pipeline_id

    if pipeline is None or not is_pipeline_running():
        return flask.jsonify({"error": "Pipeline is not running."}), 400

    try:
        snapshot_options = snapshot_options_from_request()
        snapshot = pipeline.request_snapshot(timeout=5.0, snapshot_options=snapshot_options)
        return flask.jsonify(
            {
                "success": True,
                "pipeline_id": pipeline_id,
                "filename": snapshot["filename"],
                "path": snapshot["path"],
            }
        )
    except ValueError as exc:
        return flask.jsonify({"error": str(exc)}), 400
    except TimeoutError as exc:
        return flask.jsonify({"error": str(exc)}), 504
    except Exception as exc:
        LOGGER.exception("Failed to capture manual snapshot: %s", exc)
        return flask.jsonify({"error": str(exc)}), 500


@app.route("/api/start", methods=["POST"])
@auth.require_permission("pipeline:start")
def api_start():
    """
    Start the inference pipeline.
    ---
    tags:
      - Control
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          properties:
            analysis_number:
              type: string
              description: Optional custom ID
            source_type:
              type: string
              enum: ['camera', 'file']
            device:
              type: string
              description: Device path (e.g., /dev/video0)
            width:
              type: integer
            height:
              type: integer
            fps:
              type: integer
            format:
              type: string
              description: Camera pixel format, for example `MJPG`.
            video:
              type: string
              description: Path to uploaded video file
            model_path:
              type: string
            model_task:
              type: string
              enum: ['segment', 'detect', 'auto']
              description: Optional Ultralytics task override. When omitted, the saved catalog setting is used and defaults to segment.
            vis_conf:
              type: number
            captions_enabled:
              type: boolean
              description: Render class, confidence, and tracker-ID captions on detection boxes. Defaults to false.
            vis_strategy:
              type: string
            grid_count_enabled:
              type: boolean
              description: Optional initial grid feature state. When enabled, grid detection runs and counting is limited to the detected viewport.
            grid_debug_enabled:
              type: boolean
              description: Optional initial grid debug overlay state.
            grid_score_threshold:
              type: number
              minimum: 0
              maximum: 1
              description: Optional EMA grid score threshold used to auto-disable the grid feature. Use 0 to disable auto-off.
    responses:
      200:
        description: Pipeline started successfully
        schema:
          type: object
          properties:
            success:
              type: boolean
            pipeline_id:
              type: string
      400:
        description: Already running or invalid input
      403:
        description: Authenticated user cannot override admin-controlled dashboard settings.
      500:
        description: Pipeline start failed.
    """
    global pipeline, last_error, current_config, pipeline_id, pipeline_started_at
    global last_stop_reason, last_stopped_pipeline_id

    if is_pipeline_running():
        return flask.jsonify({"error": "already running"}), 400

    if pipeline is not None and not is_pipeline_running():
        try:
            pipeline.__exit__(None, None, None)
        except Exception:
            LOGGER.exception("Error cleaning up stale pipeline")
        finally:
            pipeline = None
            pipeline_started_at = None

    last_error = None
    tmp_pipeline = None

    try:
        raw_data = flask.request.get_json(silent=True) or {}
        try:
            data = dashboard_settings.resolve_dashboard_start_payload(
                raw_data,
                can_configure=auth.user_has_permission(flask.g.current_user, "dashboard:configure"),
            )
        except PermissionError as exc:
            return flask.jsonify({"error": str(exc)}), 403
        
        source_type = data.get("source_type", "file")
        set_grid_score(None)
        set_grid_count_enabled(
            data.get("grid_count_enabled", get_grid_count_enabled())
        )
        set_grid_debug_enabled(
            data.get("grid_debug_enabled", get_grid_debug_enabled())
        )
        set_grid_score_threshold(
            data.get("grid_score_threshold", get_grid_score_threshold())
        )
        
        args_dict = dict()
        if os.path.exists(CONFIG_FILEPATH):
            with open(CONFIG_FILEPATH, 'r') as config_input:
                args_dict = json.load(config_input)

        analysis_num = data.get("analysis_number", "").strip()
        if analysis_num:
            pipeline_id = generate_unique_result_run_id(analysis_num, results_store.HQ_OUTPUT_DIR)
        else:
            start_time_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            pipeline_id = f"{start_time_str}-{uuid.uuid4().hex}"
        
        model_path = data.get("model_path", None)
        
        if not model_path:
            model_path = "/app/model/weights-fp16.engine"

        requested_model_task = model_manager.sanitize_ul_model_task(data.get("model_task"))
        resolved_model_task = requested_model_task or model_manager.resolve_model_task_for_path(model_path)
        runtime_model_settings = model_manager.resolve_model_runtime_settings_for_path(model_path)

        if "vis_conf" in raw_data:
            requested_conf = float(raw_data.get("vis_conf"))
        else:
            requested_conf = model_manager.resolve_model_default_confidence_threshold_for_path(
                model_path,
                fallback=data.get("vis_conf", model_manager.DEFAULT_MODEL_CONFIDENCE_THRESHOLD),
            )
        vis_strategy = data.get("vis_strategy", "tracker")
        
        args_dict.update(dict(
            print_every=60,
            stream_host="127.0.0.1",
            stream_port=8554,
            log_level="INFO",
            output_path="pub-output",
            model_conf=0.10,
            vis_conf=requested_conf,
            captions_enabled=bool(data.get("captions_enabled", True)),
            vis_strategy=vis_strategy,
            pipeline_id=pipeline_id,
            hq_output_dir=results_store.HQ_OUTPUT_DIR,
            output_stream='WebRTC',
            model_path=model_path,
            model_task=resolved_model_task,
            model_inference_width=runtime_model_settings.get("inference_width"),
            model_inference_height=runtime_model_settings.get("inference_height"),
            tilletia_filter_max_width_px=runtime_model_settings.get("tilletia_filter_max_width_px"),
            tilletia_filter_max_height_px=runtime_model_settings.get("tilletia_filter_max_height_px"),
            tilletia_filter_training_width=runtime_model_settings.get("tilletia_filter_training_width"),
            tilletia_filter_training_height=runtime_model_settings.get("tilletia_filter_training_height"),
        ))

        if source_type == "camera":
            device = data.get("device")
            width = int(data.get("width", 1280))
            height = int(data.get("height", 720))
            fps = int(data.get("fps", 30))
            pixel_format = data.get("format", "MJPG")
            
            if not device:
                default_camera, default_mode = CameraManager.get_default_camera_selection()
                if default_camera is None or default_mode is None:
                    raise ValueError("No device selected")
                device = default_camera["device"]
                width = int(default_mode["width"])
                height = int(default_mode["height"])
                fps = int(default_mode["fps"])
                pixel_format = default_mode["format"]

            args_dict["mode"] = "v4l2-gs"
            args_dict["device"] = device
            args_dict["width"] = width
            args_dict["height"] = height
            args_dict["fps"] = fps
            args_dict["pixel_format"] = pixel_format
            
            video_desc = f"{device} ({width}x{height} @ {fps}fps {pixel_format})"
            
            args = argparse.Namespace(**args_dict)
            reader = V4L2StreamReader(args.device, args.width, args.height, args.fps, pixel_format=pixel_format)

        else:
            video = data.get("video")
            if not video:
                raise ValueError("No file provided")

            video_path = _resolve_video_input_path(video)
            if not os.path.isfile(video_path):
                raise ValueError("File not found: %s (resolved: %s)" % (video, video_path))
                
            args_dict["mode"] = "file"
            video_desc = os.path.basename(video_path)
            args_dict["fps"] = 30 
            
            args = argparse.Namespace(**args_dict)
            reader = FileReader(video_path, args.fps)
            
            with reader:
                cap = reader.cap
                if cap is None or not cap.isOpened():
                    raise RuntimeError("Failed to open file")
                
                args.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                args.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                f_fps = cap.get(cv2.CAP_PROP_FPS)
                if f_fps > 0:
                    args.fps = int(f_fps)
                LOGGER.info(f"File probed: {args.width}x{args.height} @ {args.fps}")

        args.grid_count_enabled = get_grid_count_enabled()
        args.grid_count_enabled_getter = get_grid_count_enabled
        args.grid_count_enabled_setter = set_grid_count_enabled
        args.grid_debug_enabled = get_grid_debug_enabled()
        args.grid_debug_enabled_getter = get_grid_debug_enabled
        args.grid_score_setter = set_grid_score
        args.grid_score_threshold = get_grid_score_threshold()
        args.grid_score_threshold_getter = get_grid_score_threshold

        LOGGER.info(f"Starting pipeline: {args}")
        tmp_pipeline = StreamPipeline(reader, args)
        tmp_pipeline.__enter__()

        with pipeline_state_lock:
            pipeline = tmp_pipeline
            pipeline_started_at = time.monotonic()
            last_stop_reason, last_stopped_pipeline_id = None, None
            current_config = {
                "video_description": video_desc,
                "model_path": model_path,
                "model_task": resolved_model_task,
                "model_inference_width": runtime_model_settings.get("inference_width"),
                "model_inference_height": runtime_model_settings.get("inference_height"),
            }
        _ensure_run_limit_watchdog()
        ownership.store_result_owner(pipeline_id, flask.g.current_user["id"])

        if auth.user_has_permission(flask.g.current_user, "dashboard:configure"):
            dashboard_settings.update_dashboard_settings(
                {
                    "analysis_number": data.get("analysis_number", ""),
                    "source_type": source_type,
                    "camera_device": data.get("device", ""),
                    "camera_mode": {
                        "width": data.get("width", 1280),
                        "height": data.get("height", 720),
                        "fps": data.get("fps", 30),
                        "format": data.get("format", "MJPG"),
                    },
                    "uploaded_path": data.get("video", ""),
                    "model_path": model_path,
                    "vis_conf": requested_conf,
                    "captions_enabled": bool(data.get("captions_enabled", True)),
                    "grid_count_enabled": data.get("grid_count_enabled", get_grid_count_enabled()),
                    "grid_debug_enabled": data.get("grid_debug_enabled", get_grid_debug_enabled()),
                    "grid_score_threshold": data.get("grid_score_threshold", get_grid_score_threshold()),
                }
            )

        return flask.jsonify({"success": True, "pipeline_id": pipeline_id})

    except Exception as e:
        last_error = str(e)
        LOGGER.exception("Failed to start pipeline: %s", e)
        if tmp_pipeline is not None:
            try:
                tmp_pipeline.__exit__(type(e), e, e.__traceback__)
            except Exception:
                pass
        return flask.jsonify({"error": str(e)}), 500


@app.route("/api/stop", methods=["POST"])
@auth.require_permission("pipeline:stop")
def api_stop():
    """
    Stop the inference pipeline.
    ---
    tags:
      - Control
    responses:
      200:
        description: Pipeline stopped
        schema:
          type: object
          properties:
            success:
              type: boolean
      500:
        description: Pipeline stop failed.
    """
    global last_error, current_config

    if pipeline is None and not is_pipeline_running():
        current_config = {}
        return flask.jsonify({"success": True})

    try:
        with pipeline_state_lock:
            _stop_pipeline_locked("manual")

        return flask.jsonify({"success": True})
    except Exception as e:
        last_error = str(e)
        LOGGER.exception("Failed to stop pipeline: %s", e)
        return flask.jsonify({"error": str(e)}), 500


@app.route("/api/upload", methods=["POST"])
@auth.require_permission("upload:video")
def api_upload():
    """
    Upload a video file.
    ---
    tags:
      - Configuration
    consumes:
      - multipart/form-data
    parameters:
      - name: file
        in: formData
        type: file
        required: true
        description: The video file to upload
    responses:
      200:
        description: File uploaded successfully
        schema:
          type: object
          properties:
            video:
              type: string
              description: Server path to the uploaded file
      400:
        description: Missing file or invalid filename.
      500:
        description: Upload failed.
    """
    if "file" not in flask.request.files:
        return flask.jsonify({"error": "no file"}), 400

    file = flask.request.files["file"]
    if file.filename == "":
        return flask.jsonify({"error": "no filename"}), 400

    filename = os.path.basename(file.filename)
    if not filename:
        return flask.jsonify({"error": "invalid filename"}), 400

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    path = os.path.join(UPLOAD_DIR, filename)
    file.save(path)
    try:
        dashboard_settings.update_dashboard_settings({"uploaded_path": path})
    except (TypeError, ValueError):
        pass

    return flask.jsonify({"video": path})


@app.route("/<path:path>/whep", methods=["GET", "POST", "OPTIONS"])
@auth.require_permission("dashboard:view")
def proxy_whep(path):
    """
    Proxy WHEP signaling requests to the local MediaMTX instance.
    ---
    tags:
      - Streaming
    parameters:
      - name: path
        in: path
        type: string
        required: true
        description: Stream path forwarded to the upstream `/<path>/whep` endpoint.
    responses:
      200:
        description: Successful proxied WHEP response.
      201:
        description: Successful proxied WHEP response created by the upstream service.
      204:
        description: Successful proxied WHEP response without content.
      401:
        description: Missing or invalid access token.
      403:
        description: Authenticated user lacks permission to view the dashboard stream.
    """
    # Proxy WHEP requests to the local mediamtx server
    target_url = "http://127.0.0.1:8889/%s/whep" % path
    headers = {k: v for k, v in flask.request.headers.items() if k.lower() != "host"}

    if flask.request.method == "OPTIONS":
        resp = requests.options(target_url, headers=headers)
    elif flask.request.method == "POST":
        resp = requests.post(target_url, data=flask.request.data, headers=headers)
    else:
        resp = requests.get(target_url, headers=headers)

    excluded_headers = {"content-encoding", "content-length", "transfer-encoding", "connection"}
    response_headers = [(name, value) for (name, value) in resp.raw.headers.items() if name.lower() not in excluded_headers]
    return flask.Response(resp.content, resp.status_code, response_headers)


if __name__ == "__main__":
    logging.basicConfig(level="INFO", format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    app.run(host="0.0.0.0", port=8000, threaded=True)

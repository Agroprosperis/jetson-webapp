import logging
import threading
import time

import dashboard_settings

LOGGER = logging.getLogger("app")
RUN_LIMIT_CHECK_INTERVAL_SECONDS = 10
THREAD_SPECS = (
    ("capture", "capture_t"),
    ("inference", "inference_t"),
    ("grid", "grid_t"),
    ("output", "output_t"),
)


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


def run_limit_seconds():
    try:
        minutes = int(dashboard_settings.get_dashboard_settings().get("max_run_minutes") or 0)
    except Exception:
        minutes = 0
    if minutes <= 0:
        minutes = 30
    return minutes * 60


class PipelineRuntime:
    def __init__(self):
        self.pipeline = None
        self.current_config = {}
        self.last_error = None
        self.pipeline_id = None
        self.started_at = None
        self.last_stop_reason = None
        self.last_stopped_pipeline_id = None
        self.lock = threading.Lock()
        self._watchdog = None
        self._options = {
            "grid_count_enabled": False,
            "grid_debug_enabled": False,
            "grid_score": None,
            "grid_score_threshold": 0.30,
            "grid_auto_disabled": False,
        }
        self._options_lock = threading.Lock()

    def get_grid_count_enabled(self):
        with self._options_lock:
            return bool(self._options.get("grid_count_enabled", False))

    def get_grid_score(self):
        with self._options_lock:
            return self._options.get("grid_score")

    def get_grid_debug_enabled(self):
        with self._options_lock:
            return bool(self._options.get("grid_debug_enabled", False))

    def get_grid_score_threshold(self):
        with self._options_lock:
            return float(self._options.get("grid_score_threshold", 0.30))

    def set_grid_count_enabled(self, enabled, *, auto: bool = False):
        coerced = _coerce_bool(enabled)
        with self._options_lock:
            self._options["grid_count_enabled"] = coerced
            self._options["grid_auto_disabled"] = bool(auto and not coerced)
            return self._options["grid_count_enabled"]

    def set_grid_score(self, score):
        coerced = _coerce_score(score)
        with self._options_lock:
            self._options["grid_score"] = coerced
            return self._options["grid_score"]

    def set_grid_debug_enabled(self, enabled):
        coerced = _coerce_bool(enabled)
        with self._options_lock:
            self._options["grid_debug_enabled"] = coerced
            return self._options["grid_debug_enabled"]

    def set_grid_score_threshold(self, value):
        coerced = _coerce_threshold(value)
        with self._options_lock:
            self._options["grid_score_threshold"] = coerced
            return self._options["grid_score_threshold"]

    def get_runtime_options(self):
        with self._options_lock:
            return {
                "grid_count_enabled": bool(self._options.get("grid_count_enabled", False)),
                "grid_debug_enabled": bool(self._options.get("grid_debug_enabled", False)),
                "grid_score": self._options.get("grid_score"),
                "grid_score_threshold": float(self._options.get("grid_score_threshold", 0.30)),
                "grid_auto_disabled": bool(self._options.get("grid_auto_disabled", False)),
            }

    def get_grid_api_state(self):
        options = self.get_runtime_options()
        return {
            "enabled": options["grid_count_enabled"],
            "debug_enabled": options["grid_debug_enabled"],
            "score": options["grid_score"],
            "score_threshold": options["grid_score_threshold"],
            "auto_disabled": options["grid_auto_disabled"],
        }

    def apply_grid_api_update(self, payload):
        if not isinstance(payload, dict):
            return False

        updated = False

        if "enabled" in payload:
            self.set_grid_count_enabled(payload.get("enabled"))
            updated = True

        if "debug_enabled" in payload:
            self.set_grid_debug_enabled(payload.get("debug_enabled"))
            updated = True

        if "score_threshold" in payload:
            self.set_grid_score_threshold(payload.get("score_threshold"))
            updated = True

        return updated

    def is_running(self):
        return any(alive for _, alive in self.thread_states())

    def thread_states(self):
        """Return ordered pipeline thread labels and liveness."""
        pipeline = self.pipeline
        if pipeline is None:
            return [(name, False) for name, _ in THREAD_SPECS]

        states: list[tuple[str, bool]] = []
        for name, attr in THREAD_SPECS:
            thread = getattr(pipeline, attr, None)
            if thread is not None:
                states.append((name, thread.is_alive()))
        if states:
            return states

        threads = getattr(pipeline, "_threads", None) or []
        fallback_names = [name for name, _ in THREAD_SPECS]
        states = []
        for idx, thread in enumerate(threads):
            label = fallback_names[idx] if idx < len(fallback_names) else f"thread_{idx}"
            states.append((label, thread.is_alive()))
        return states

    def stop_locked(self, reason):
        """Tear down the current run and reset state. Call under self.lock."""
        stopped_id = self.pipeline_id
        if self.pipeline is not None:
            self.pipeline.__exit__(None, None, None)

        self.pipeline, self.pipeline_id, self.started_at = None, None, None
        self.current_config = {}
        if stopped_id:
            self.last_stopped_pipeline_id, self.last_stop_reason = stopped_id, reason
        return stopped_id

    def _run_limit_watchdog_loop(self):
        while True:
            time.sleep(RUN_LIMIT_CHECK_INTERVAL_SECONDS)
            try:
                with self.lock:
                    if self.pipeline is None or self.started_at is None:
                        continue
                    if time.monotonic() - self.started_at < run_limit_seconds():
                        continue
                    stopped_id = self.stop_locked("time_limit")
                LOGGER.warning("Auto-stopped run %s after reaching the time limit", stopped_id)
                dashboard_settings.update_dashboard_settings({"analysis_number": ""})
            except Exception:
                LOGGER.exception("Run limit watchdog failed")

    def ensure_run_limit_watchdog(self):
        with self.lock:
            if self._watchdog is not None and self._watchdog.is_alive():
                return
            self._watchdog = threading.Thread(
                target=self._run_limit_watchdog_loop,
                name="run-limit-watchdog",
                daemon=True,
            )
            self._watchdog.start()


runtime = PipelineRuntime()

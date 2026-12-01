import io
import json
import logging
import os
import shutil
import zipfile

import flask
import requests

import auth
import dashboard_settings
import mailer
import ownership
import results_store
import roboflow_settings
import secret_store
import smtp_settings

from datetime import datetime
from urllib.parse import quote


LOGGER = logging.getLogger("app")
ROBOFLOW_UPLOAD_URL = "https://api.roboflow.com/dataset/{project_name}/upload"
ROBOFLOW_UPLOAD_TIMEOUT = (10, 120)
MAX_ROBOFLOW_UPLOAD_IMAGES = 100
MAX_EMAIL_IMAGES = 20
MAX_EMAIL_RECIPIENTS = 10

bp = flask.Blueprint("results", __name__)


def _parse_iso_date(value, field_name):
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"Invalid {field_name}. Use YYYY-MM-DD.") from exc


def _parse_results_date_filter():
    return _parse_iso_date(flask.request.args.get("date", "").strip(), "date")


def _json_response(payload, *, deprecated=False):
    response = flask.jsonify(payload)
    if deprecated:
        response.headers["Deprecation"] = "true"
    return response


def _build_download_url(host_url, relative_path):
    return f"{host_url}/download/{quote(relative_path, safe='/')}"


def _upload_result_image_to_roboflow(image_path, settings):
    upload_url = ROBOFLOW_UPLOAD_URL.format(
        project_name=quote(settings["project_name"], safe=""),
    )
    with open(image_path, "rb") as image_input:
        try:
            response = requests.post(
                upload_url,
                params={"api_key": settings["api_token"]},
                data={"name": os.path.basename(image_path), "split": "train"},
                files={"file": (os.path.basename(image_path), image_input)},
                timeout=ROBOFLOW_UPLOAD_TIMEOUT,
            )
        except requests.RequestException:
            raise RuntimeError("Unable to reach Roboflow.") from None

    if not 200 <= response.status_code < 300:
        raise RuntimeError(f"Roboflow rejected the upload (HTTP {response.status_code}).")

    try:
        response_data = response.json()
    except ValueError:
        response_data = {}

    if isinstance(response_data, dict) and response_data.get("duplicate") is True:
        return "duplicate"
    if isinstance(response_data, dict) and response_data.get("success") is True:
        return "uploaded"
    raise RuntimeError("Roboflow returned an invalid upload response.")


def _format_per_class_counts(per_class):
    if not isinstance(per_class, dict) or not per_class:
        return "не вказано"
    return ", ".join(f"{name} {value}" for name, value in per_class.items())


def _build_result_email_content(metadata):
    analysis_id = metadata.get("id") or "-"
    timestamp = metadata.get("timestamp") or "-"
    plan = _format_per_class_counts(metadata.get("detected_objects_per_class"))
    fact = _format_per_class_counts(metadata.get("manual_spore_count_per_class"))

    subject = f"Аналіз {analysis_id} | {timestamp} | план: {plan} | факт: {fact}"
    body = (
        f"Номер аналізу: {analysis_id}\n"
        f"Дата: {timestamp}\n"
        f"Кількість спор (ШІ, план): {plan}\n"
        f"Кількість спор (факт): {fact}\n\n"
        "Вибрані знімки додані до листа як вкладення."
    )
    return subject, body


def _parse_email_recipients(raw):
    candidates = raw.split(",") if isinstance(raw, str) else raw
    if not isinstance(candidates, list):
        raise ValueError("Вкажіть коректну email-адресу.")

    recipients = []
    for candidate in candidates:
        recipient = str(candidate or "").strip()
        if not recipient:
            continue
        if not mailer.EMAIL_ADDRESS_RE.match(recipient):
            raise ValueError(f"Некоректна email-адреса: {recipient}")
        if recipient.lower() not in {existing.lower() for existing in recipients}:
            recipients.append(recipient)

    if not recipients:
        raise ValueError("Вкажіть коректну email-адресу.")
    if len(recipients) > MAX_EMAIL_RECIPIENTS:
        raise ValueError(f"Вкажіть не більше {MAX_EMAIL_RECIPIENTS} адрес за раз.")
    return recipients


def _send_result_images_email(recipients, subject, body, attachments):
    settings = smtp_settings.get_smtp_settings(include_password=True)
    mailer.send_email(settings, recipients, subject, body, attachments)


@bp.route("/api/results")
@auth.require_permission("results:view")
def api_list_results():
    """
    List all results using the deprecated March 22 v1 shape.
    ---
    tags:
      - Results
    deprecated: true
    description: >
      Deprecated compatibility endpoint matching the March 22 API. The result
      list only exposes id, timestamp, and video_size. Use /api/v2/results for
      duration, files, owner_username, and per-class metrics.
    parameters:
      - name: date
        in: query
        type: string
        required: false
        description: Optional exact date in YYYY-MM-DD format.
    responses:
      200:
        description: List of processed videos
        schema:
          type: object
          properties:
            results:
              type: array
              items:
                type: object
                properties:
                  id:
                    type: string
                  timestamp:
                    type: string
                  video_size:
                    type: string
      400:
        description: Invalid date filter.
      500:
        description: Result listing failed.
    """
    return _api_list_results(version=1)


@bp.route("/api/v2/results")
@auth.require_permission("results:view")
def api_v2_list_results():
    """
    List all results using the v2 per-class metric shape.
    ---
    tags:
      - Results
    description: >
      Result metrics are returned as per-class maps:
      detected_objects_per_class contains detected object counts and
      s_value_per_class contains S values, both keyed by the resolved model
      class name. Old-style single-class CSV rows with total_unique_objects and
      scalar s_value are Tilletia-only and are returned under the Tilletia key.
    parameters:
      - name: date
        in: query
        type: string
        required: false
        description: Optional exact date in YYYY-MM-DD format.
      - name: analysis_number
        in: query
        type: string
        required: false
        description: Optional include filter for the analysis number/result ID.
    responses:
      200:
        description: List of processed videos
        schema:
          type: object
          properties:
            results:
              type: array
              items:
                type: object
                properties:
                  id:
                    type: string
                  timestamp:
                    type: string
                  duration:
                    type: string
                  duration_seconds:
                    type: number
                  detected_objects_per_class:
                    type: object
                    description: Per-class detected object counts keyed by class name.
                  s_value_per_class:
                    type: object
                    description: Per-class S metrics keyed by class name.
                  manual_spore_count_per_class:
                    type: object
                    description: Manually counted actual spore numbers keyed by class name.
                  files:
                    type: array
                    items:
                      type: object
                      properties:
                        name:
                          type: string
                        path:
                          type: string
                        size:
                          type: string
                  owner_username:
                    type: string
      400:
        description: Invalid date filter.
      500:
        description: Result listing failed.
    """
    return _api_list_results(version=2)


def _api_list_results(*, version):
    try:
        selected_date = _parse_results_date_filter()
        analysis_number = ""
        if version == 2:
            analysis_number = flask.request.args.get("analysis_number", "").strip()
        results_list = ownership.filter_results_for_user(
            flask.g.current_user,
            results_store.HQ_OUTPUT_DIR,
            results_store.collect_results_metadata(
                analysis_prefix=analysis_number,
                selected_date=selected_date,
            ),
        )
        for index, item in enumerate(results_list):
            if version == 1:
                results_list[index] = results_store.to_legacy_result_metadata(item)
                continue

            item.pop("_mtime", None)
            item.pop("run_path", None)
            item.pop("csv_path", None)
            item.pop("video_path", None)
            if auth.can_view_all_results(flask.g.current_user):
                item["owner_username"] = ownership.get_result_owner_username(results_store.HQ_OUTPUT_DIR, item["id"])

        return _json_response({"results": results_list}, deprecated=version == 1)

    except ValueError as exc:
        return flask.jsonify({"error": str(exc)}), 400
    except Exception as e:
        LOGGER.error(f"Failed to list results: {e}")
        return flask.jsonify({"error": str(e)}), 500


@bp.route("/api/roboflow/upload", methods=["POST"])
@auth.require_permission("roboflow:manage")
def api_upload_results_to_roboflow():
    """
    Upload selected result images to the configured Roboflow project.
    ---
    tags:
      - Roboflow
    consumes:
      - application/json
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          required:
            - image_paths
          properties:
            image_paths:
              type: array
              maxItems: 100
              items:
                type: string
              description: Result-relative image paths returned by the v2 results API.
    responses:
      200:
        description: Every selected image was uploaded or already existed.
      400:
        description: Invalid paths, empty selection, or incomplete Roboflow configuration.
      401:
        description: Missing or invalid access token.
      403:
        description: Authenticated user is not an administrator.
      502:
        description: One or more uploads failed at Roboflow.
      503:
        description: The configured Roboflow token is not currently usable.
    """
    payload = flask.request.get_json(silent=True)
    if not isinstance(payload, dict):
        return flask.jsonify({"error": "A JSON request body is required."}), 400

    image_paths = payload.get("image_paths")
    if not isinstance(image_paths, list) or not image_paths:
        return flask.jsonify({"error": "Select at least one result image."}), 400

    if len(image_paths) > MAX_ROBOFLOW_UPLOAD_IMAGES:
        return flask.jsonify({
            "error": f"Select no more than {MAX_ROBOFLOW_UPLOAD_IMAGES} images at once.",
        }), 400

    resolved_images = []
    seen_paths = set()
    try:
        for requested_path in image_paths:
            image_path, normalized_path = results_store.resolve_result_image_path(requested_path)
            if normalized_path in seen_paths:
                continue
            seen_paths.add(normalized_path)
            resolved_images.append((image_path, normalized_path))
    except (FileNotFoundError, ValueError) as exc:
        return flask.jsonify({"error": str(exc)}), 400

    try:
        settings = roboflow_settings.get_roboflow_settings(include_api_token=True)
    except secret_store.SecretStorageError as exc:
        return flask.jsonify({"error": str(exc)}), 503
    except (OSError, ValueError):
        return flask.jsonify({"error": "Stored Roboflow settings are invalid."}), 500
    if not settings.get("api_token") or not settings.get("project_name"):
        return flask.jsonify({"error": "Configure the Roboflow API token and project first."}), 400

    upload_results = []
    for image_path, normalized_path in resolved_images:
        try:
            upload_status = _upload_result_image_to_roboflow(image_path, settings)
            upload_results.append({"path": normalized_path, "status": upload_status})
        except OSError:
            upload_results.append({
                "path": normalized_path,
                "status": "failed",
                "error": "The selected image could not be read.",
            })
        except RuntimeError as exc:
            upload_results.append({
                "path": normalized_path,
                "status": "failed",
                "error": str(exc),
            })

    uploaded_count = sum(item["status"] == "uploaded" for item in upload_results)
    duplicate_count = sum(item["status"] == "duplicate" for item in upload_results)
    failed_count = sum(item["status"] == "failed" for item in upload_results)
    response_data = {
        "success": failed_count == 0,
        "requested_count": len(resolved_images),
        "uploaded_count": uploaded_count,
        "duplicate_count": duplicate_count,
        "failed_count": failed_count,
        "results": upload_results,
    }
    if failed_count:
        response_data["error"] = (
            f"{failed_count} of {len(resolved_images)} images could not be uploaded."
        )
        return flask.jsonify(response_data), 502
    return flask.jsonify(response_data)


@bp.route("/api/results/email", methods=["POST"])
@auth.require_permission("results:inspect")
def api_email_result_images():
    """
    Email selected result images as attachments to a recipient.
    ---
    tags:
      - Results
    consumes:
      - application/json
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          required:
            - to
            - image_paths
          properties:
            to:
              type: string
              description: Recipient email addresses, either an array or a comma-separated string (up to 10).
            image_paths:
              type: array
              maxItems: 20
              items:
                type: string
              description: Result-relative image paths from a single analysis.
    responses:
      200:
        description: Email sent successfully.
      400:
        description: Invalid email, paths, or images from multiple analyses.
      403:
        description: Authenticated user cannot access this result.
      503:
        description: SMTP is not configured or unavailable.
    """
    if not smtp_settings.smtp_configured():
        return flask.jsonify({"error": "Надсилання пошти не налаштоване."}), 503

    payload = flask.request.get_json(silent=True)
    if not isinstance(payload, dict):
        return flask.jsonify({"error": "A JSON request body is required."}), 400

    try:
        recipients = _parse_email_recipients(payload.get("to"))
    except ValueError as exc:
        return flask.jsonify({"error": str(exc)}), 400

    image_paths = payload.get("image_paths")
    if not isinstance(image_paths, list) or not image_paths:
        return flask.jsonify({"error": "Оберіть хоча б один знімок."}), 400

    if len(image_paths) > MAX_EMAIL_IMAGES:
        return flask.jsonify({
            "error": f"Оберіть не більше {MAX_EMAIL_IMAGES} знімків за раз.",
        }), 400

    resolved_images = []
    seen_paths = set()
    run_ids = set()
    try:
        for requested_path in image_paths:
            image_path, normalized_path = results_store.resolve_result_image_path(requested_path)
            if normalized_path in seen_paths:
                continue
            seen_paths.add(normalized_path)
            run_ids.add(normalized_path.split("/")[0])
            resolved_images.append((image_path, normalized_path))
    except (FileNotFoundError, ValueError) as exc:
        return flask.jsonify({"error": str(exc)}), 400

    if len(run_ids) != 1:
        return flask.jsonify({"error": "Оберіть знімки з одного аналізу."}), 400

    run_id = next(iter(run_ids))
    if not ownership.user_can_access_result(flask.g.current_user, results_store.HQ_OUTPUT_DIR, run_id):
        return flask.jsonify({"error": "Forbidden"}), 403

    metadata = results_store.build_result_metadata(run_id)
    if metadata is None:
        return flask.jsonify({"error": "Аналіз не знайдено."}), 404

    attachments = []
    try:
        for image_path, normalized_path in resolved_images:
            with open(image_path, "rb") as image_input:
                attachments.append((os.path.basename(normalized_path), image_input.read()))
    except OSError:
        return flask.jsonify({"error": "Не вдалося прочитати вибрані знімки."}), 400

    subject, body = _build_result_email_content(metadata)
    try:
        _send_result_images_email(recipients, subject, body, attachments)
    except RuntimeError as exc:
        return flask.jsonify({"error": str(exc)}), 503

    return flask.jsonify({
        "success": True,
        "sent_count": len(attachments),
        "recipients": recipients,
    })


@bp.route("/api/results/search")
@auth.require_permission("results:view")
def api_search_results():
    """
    Search results by Analysis ID.
    ---
    tags:
      - Results
    parameters:
      - name: analysis_id
        in: query
        type: string
        required: false
        description: Exact Analysis ID (run id) to match
      - name: date
        in: query
        type: string
        required: false
        description: Optional exact date in YYYY-MM-DD format.
    responses:
      200:
        description: List of matching results with download links
        schema:
          type: object
          properties:
            results:
              type: array
              items:
                type: object
                properties:
                  analysis_id:
                    type: string
                  video_url:
                    type: string
                  csv_url:
                    type: string
                  images:
                    type: array
                    items:
                      type: object
                      properties:
                        name:
                          type: string
                        size:
                          type: string
                        url:
                          type: string
    """
    try:
        analysis_id = flask.request.args.get('analysis_id', '').strip()
        selected_date = _parse_results_date_filter()
        results_list = []
        host_url = flask.request.host_url.rstrip('/')

        visible_results = ownership.filter_results_for_user(
            flask.g.current_user,
            results_store.HQ_OUTPUT_DIR,
            results_store.collect_results_metadata(
                analysis_prefix=analysis_id,
                selected_date=selected_date,
                exact_analysis_match=True,
            ),
        )

        for item in visible_results:
            if not item.get("video_path") and not item.get("csv_path"):
                continue

            run_id = item["id"]
            video_filename = f"{run_id}.mkv"
            csv_filename = f"{run_id}.csv"
            video_url = (
                _build_download_url(host_url, f"{run_id}/{video_filename}")
                if item.get("video_path")
                else None
            )
            csv_url = (
                _build_download_url(host_url, f"{run_id}/{csv_filename}")
                if item.get("csv_path")
                else None
            )
            size_mb = (
                round(os.path.getsize(item["video_path"]) / (1024 * 1024), 2)
                if item.get("video_path")
                else None
            )
            images = [
                {
                    "name": file_info["name"],
                    "size": file_info.get("size"),
                    "url": _build_download_url(host_url, file_info["path"]),
                }
                for file_info in item.get("files", [])
                if results_store.is_result_image(file_info.get("name", ""))
            ]

            results_list.append({
                "analysis_id": run_id,
                "timestamp": item["timestamp"],
                "video_size": f"{size_mb} MB" if size_mb is not None else None,
                "video_url": video_url,
                "csv_url": csv_url,
                "images": images,
            })

        return flask.jsonify({"results": results_list})

    except ValueError as exc:
        return flask.jsonify({"error": str(exc)}), 400
    except Exception as e:
        LOGGER.error(f"Failed to search results: {e}")
        return flask.jsonify({"error": str(e)}), 500


@bp.route("/api/results/<pid>/last-row")
@auth.require_permission("results:inspect")
def api_result_last_csv_row(pid):
    """
    Return the last non-empty row from the result CSV using the deprecated v1 metric shape.
    ---
    tags:
      - Results
    deprecated: true
    description: >
      Deprecated compatibility endpoint. The CSV row is normalized into the old
      scalar fields: total_unique_objects and s_value. Current per-class CSV
      rows are collapsed by summing detected_objects_per_class and calculating
      the legacy all-object S value. Use /api/v2/results/{pid}/last-row for
      per-class metrics.
    parameters:
      - name: pid
        in: path
        type: string
        required: true
        description: The Analysis ID to inspect
    responses:
      200:
        description: Last CSV row
        schema:
          type: object
          properties:
            analysis_id:
              type: string
            row:
              type: object
              properties:
                frame:
                  type: integer
                analysis_number:
                  type: string
                s_value:
                  type: number
                total_unique_objects:
                  type: integer
                detections:
                  type: array
                  items:
                    type: object
                    properties:
                      bbox:
                        type: array
                        items:
                          type: integer
                      class_id:
                        type: integer
                      confidence:
                        type: number
      400:
        description: Invalid analysis ID
      403:
        description: Authenticated user cannot inspect this result.
      404:
        description: CSV file or row not found
      500:
        description: Failed to read the CSV row.
    """
    return _api_result_last_csv_row(pid, version=1)


@bp.route("/api/v2/results/<pid>/last-row")
@auth.require_permission("results:inspect")
def api_v2_result_last_csv_row(pid):
    """
    Return the last non-empty row from the result CSV using the v2 per-class metric shape.
    ---
    tags:
      - Results
    description: >
      The CSV row is normalized before it is returned. Current CSV rows expose
      detected_objects_per_class and s_value_per_class as per-class maps keyed
      by the resolved model class name. Old-style single-class CSV rows with
      total_unique_objects and scalar s_value are Tilletia-only and are returned
      under the Tilletia key.
    parameters:
      - name: pid
        in: path
        type: string
        required: true
        description: The Analysis ID to inspect
    responses:
      200:
        description: Last CSV row
        schema:
          type: object
          properties:
            analysis_id:
              type: string
            row:
              type: object
              properties:
                frame:
                  type: integer
                analysis_number:
                  type: string
                s_value_per_class:
                  type: object
                  description: Per-class S metrics keyed by class name.
                detected_objects_per_class:
                  type: object
                  description: Per-class detected object counts keyed by class name.
                detections:
                  type: array
                  items:
                    type: object
                    properties:
                      bbox:
                        type: array
                        items:
                          type: integer
                      class_id:
                        type: integer
                      class_name:
                        type: string
                      confidence:
                        type: number
      400:
        description: Invalid analysis ID
      403:
        description: Authenticated user cannot inspect this result.
      404:
        description: CSV file or row not found
      500:
        description: Failed to read the CSV row.
    """
    return _api_result_last_csv_row(pid, version=2)


def _api_result_last_csv_row(pid, *, version):
    try:
        if not pid or ".." in pid or "/" in pid:
            return flask.jsonify({"error": "Invalid ID"}), 400
        if not ownership.user_can_access_result(flask.g.current_user, results_store.HQ_OUTPUT_DIR, pid):
            return flask.jsonify({"error": "Forbidden"}), 403

        csv_path = os.path.join(results_store.HQ_OUTPUT_DIR, pid, f"{pid}.csv")
        if not os.path.isfile(csv_path):
            return flask.jsonify({"error": "CSV not found"}), 404

        row = results_store.read_last_csv_row(csv_path)
        if row is None:
            return flask.jsonify({"error": "CSV is empty"}), 404

        coerced_row = results_store.coerce_csv_row(row)
        return _json_response({
            "analysis_id": pid,
            "row": results_store.to_legacy_csv_row(coerced_row) if version == 1 else coerced_row,
        }, deprecated=version == 1)

    except Exception as exc:
        LOGGER.error("Failed to read last CSV row for %s: %s", pid, exc)
        return flask.jsonify({"error": str(exc)}), 500


@bp.route("/api/results/<pid>", methods=["DELETE"])
@auth.require_permission("results:delete")
def api_delete_result(pid):
    """
    Delete a result set.
    ---
    tags:
      - Results
    parameters:
      - name: pid
        in: path
        type: string
        required: true
        description: The Analysis ID to delete
    responses:
      200:
        description: Files deleted successfully
        schema:
          type: object
          properties:
            success:
              type: boolean
            deleted:
              type: array
              items:
                type: string
      400:
        description: Invalid analysis ID.
      500:
        description: Result deletion failed.
    """
    try:
        if not pid or ".." in pid or "/" in pid:
            return flask.jsonify({"error": "Invalid ID"}), 400

        run_dir = os.path.join(results_store.HQ_OUTPUT_DIR, pid)
        deleted_files = []

        if os.path.isdir(run_dir):
            for root, _, files in os.walk(run_dir):
                for name in files:
                    rel_path = os.path.relpath(os.path.join(root, name), results_store.HQ_OUTPUT_DIR)
                    deleted_files.append(rel_path)
            shutil.rmtree(run_dir)
        ownership.delete_result_owner(pid)

        LOGGER.info(f"Deleted results for ID {pid}: {deleted_files}")
        return flask.jsonify({"success": True, "deleted": deleted_files})

    except Exception as e:
        LOGGER.error(f"Failed to delete results for {pid}: {e}")
        return flask.jsonify({"error": str(e)}), 500


@bp.route("/api/results/<pid>/manual-count", methods=["PUT"])
@auth.require_permission("results:annotate")
def api_update_result_manual_count(pid):
    """
    Store the manually counted actual smut spore numbers for a result.
    ---
    tags:
      - Results
    parameters:
      - name: pid
        in: path
        type: string
        required: true
        description: The Analysis ID to update
    responses:
      200:
        description: Manual counts stored successfully
        schema:
          type: object
          properties:
            success:
              type: boolean
      400:
        description: Invalid analysis ID or payload.
      403:
        description: Authenticated user cannot access this result.
      404:
        description: Result not found.
      500:
        description: Failed to store manual counts.
    """
    try:
        if not pid or ".." in pid or "/" in pid:
            return flask.jsonify({"error": "Invalid ID"}), 400
        if not ownership.user_can_access_result(flask.g.current_user, results_store.HQ_OUTPUT_DIR, pid):
            return flask.jsonify({"error": "Forbidden"}), 403

        run_path = os.path.join(results_store.HQ_OUTPUT_DIR, pid)
        if not os.path.isdir(run_path):
            return flask.jsonify({"error": "Result not found"}), 404

        data = flask.request.get_json(silent=True) or {}
        raw_counts = data.get("manual_spore_count_per_class")
        if not isinstance(raw_counts, dict):
            return flask.jsonify({"error": "manual_spore_count_per_class must be an object"}), 400

        per_class = {}
        for class_name, value in raw_counts.items():
            try:
                count = int(value)
            except (TypeError, ValueError):
                return flask.jsonify({"error": f"Invalid count for '{class_name}'"}), 400
            if count < 0:
                return flask.jsonify({"error": f"Count for '{class_name}' must be >= 0"}), 400
            per_class[str(class_name)] = count

        payload = {"manual_spore_count_per_class": per_class}
        manual_path = os.path.join(run_path, results_store.MANUAL_COUNTS_FILENAME)
        tmp_path = f"{manual_path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as manual_output:
            json.dump(payload, manual_output, ensure_ascii=False, indent=2)
        os.replace(tmp_path, manual_path)

        return flask.jsonify({"success": True})

    except Exception as e:
        LOGGER.error(f"Failed to store manual counts for {pid}: {e}")
        return flask.jsonify({"error": str(e)}), 500


@bp.route("/api/results/<pid>/process-source", methods=["POST"])
@auth.require_permission("dashboard:configure")
def api_prepare_result_process_source(pid):
    """
    Reuse a processed result video as the current dashboard file source.
    ---
    tags:
      - Results
    responses:
      200:
        description: Result video prepared as the dashboard file source.
        schema:
          type: object
          properties:
            success:
              type: boolean
            video:
              type: string
            file_name:
              type: string
      403:
        description: Authenticated user cannot reuse this result.
      404:
        description: Result or result video not found.
      500:
        description: Failed to prepare the result video for processing.
    """
    try:
        if not ownership.user_can_access_result(flask.g.current_user, results_store.HQ_OUTPUT_DIR, pid):
            return flask.jsonify({"error": "Forbidden"}), 403

        if results_store.build_result_metadata(pid) is None:
            return flask.jsonify({"error": "Result not found."}), 404

        payload = flask.request.get_json(silent=True) or {}
        try:
            video_path = results_store.resolve_result_video_path(pid, payload.get("path", ""))
        except ValueError as exc:
            return flask.jsonify({"error": str(exc)}), 400
        except FileNotFoundError as exc:
            return flask.jsonify({"error": str(exc)}), 404

        dashboard_settings.update_dashboard_settings(
            {
                "source_type": "file",
                "uploaded_path": video_path,
            }
        )

        return flask.jsonify(
            {
                "success": True,
                "video": video_path,
                "file_name": os.path.basename(video_path),
            }
        )
    except Exception as e:
        LOGGER.error(f"Failed to prepare result video for processing {pid}: {e}")
        return flask.jsonify({"error": str(e)}), 500


@bp.route("/download/<path:filename>")
@auth.require_permission("results:download")
def download_file(filename):
    """
    Download a file from the HQ output directory.
    ---
    tags:
      - Results
    parameters:
      - name: filename
        in: path
        type: string
        required: true
        description: Relative file path within the results directory
    responses:
      200:
        description: File download
      403:
        description: Authenticated user cannot access this result file.
      404:
        description: Not found
    """
    try:
        run_id = (filename or "").split("/", 1)[0]
        if not run_id or not ownership.user_can_access_result(flask.g.current_user, results_store.HQ_OUTPUT_DIR, run_id):
            return flask.jsonify({"error": "Forbidden"}), 403
        return flask.send_from_directory(results_store.HQ_OUTPUT_DIR, filename, as_attachment=True)
    except Exception as e:
        return flask.jsonify({"error": str(e)}), 404


@bp.route("/api/results/<pid>/download")
@auth.require_permission("results:download")
def api_download_result(pid):
    """
    Download a result folder as a ZIP archive.
    ---
    tags:
      - Results
    parameters:
      - name: pid
        in: path
        type: string
        required: true
        description: The Analysis ID to download
    responses:
      200:
        description: ZIP archive of the result folder
      400:
        description: Invalid analysis ID.
      403:
        description: Authenticated user cannot access this result.
      404:
        description: Not found
    """
    try:
        if not pid or ".." in pid or "/" in pid:
            return flask.jsonify({"error": "Invalid ID"}), 400
        if not ownership.user_can_access_result(flask.g.current_user, results_store.HQ_OUTPUT_DIR, pid):
            return flask.jsonify({"error": "Forbidden"}), 403

        run_dir = os.path.join(results_store.HQ_OUTPUT_DIR, pid)
        if not os.path.isdir(run_dir):
            return flask.jsonify({"error": "Not found"}), 404

        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(run_dir):
                for name in files:
                    full_path = os.path.join(root, name)
                    rel_path = os.path.relpath(full_path, run_dir)
                    zf.write(full_path, rel_path)

        archive.seek(0)
        return flask.send_file(
            archive,
            mimetype="application/zip",
            as_attachment=True,
            download_name=f"{pid}.zip",
        )
    except Exception as e:
        LOGGER.error(f"Failed to create zip for {pid}: {e}")
        return flask.jsonify({"error": str(e)}), 500

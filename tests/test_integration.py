import json
import os
from pathlib import Path
import shutil
import unittest
import urllib.error
import urllib.request
import uuid


BASE_URL = "http://127.0.0.1:8000"
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = os.environ.get("TILLETIA_ADMIN_PASSWORD", "")
TEST_USER_PASSWORD = "TestUser_Str0ng!Pass_2026"
TEST_USER_NEW_PASSWORD = "TestUser_Str0ng!Pass_2026_Changed"
OUTPUT_HQ_DIR = Path(__file__).resolve().parents[1] / "data" / "output_hq"


def request(method: str, path: str, token: str | None = None, payload=None, extra_headers: dict | None = None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = dict(extra_headers or {})
    if payload is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(f"{BASE_URL}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=5) as response:
        return response.status, response.headers, response.read().decode("utf-8")


def login(username: str, password: str):
    status, _, body = request("POST", "/auth/login", payload={"username": username, "password": password})
    return status, json.loads(body)


def change_password(
    username: str,
    current_password: str,
    new_password: str,
    confirm_password: str | None = None,
):
    status, _, body = request(
        "POST",
        "/auth/change-password",
        payload={
            "username": username,
            "current_password": current_password,
            "new_password": new_password,
            "confirm_password": new_password if confirm_password is None else confirm_password,
        },
    )
    return status, json.loads(body)


def admin_tokens():
    status, data = login(ADMIN_USERNAME, ADMIN_PASSWORD)
    if status != 200:
        raise AssertionError("admin login with TILLETIA_ADMIN_PASSWORD must work for integration tests")
    return data


def create_user(role: str = "user", prefix: str = "test_user"):
    username = f"{prefix}_{uuid.uuid4().hex[:8]}"
    status, _, _ = request(
        "POST",
        "/users",
        payload={"username": username, "password": TEST_USER_PASSWORD, "roles": [role]},
        token=admin_tokens()["access_token"],
    )
    if status != 201:
        raise AssertionError("admin must be able to create users with roles")
    return username


def activate_user(username: str, initial_password: str = TEST_USER_PASSWORD, new_password: str = TEST_USER_NEW_PASSWORD):
    status, _ = change_password(username, initial_password, new_password)
    if status != 200:
        raise AssertionError("created user must be able to change the initial password")
    status, data = login(username, new_password)
    if status != 200:
        raise AssertionError("created user must be able to log in with the changed password")
    return data


def user_token(role: str = "user"):
    username = create_user(role=role)
    return activate_user(username)["access_token"]


class AuthIntegrationTests(unittest.TestCase):
    def test_login_success(self):
        status, data = login(ADMIN_USERNAME, ADMIN_PASSWORD)
        self.assertEqual(status, 200)
        self.assertIn("access_token", data)
        self.assertIn("refresh_token", data)

    def test_login_failure(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            login("admin", "wrong-password")
        self.assertEqual(ctx.exception.code, 401)

    def test_token_refresh(self):
        _, login_data = login(ADMIN_USERNAME, ADMIN_PASSWORD)
        status, _, body = request(
            "POST",
            "/auth/refresh",
            payload={"refresh_token": login_data["refresh_token"]},
        )
        self.assertEqual(status, 200)
        self.assertIn("access_token", json.loads(body))

    def test_cookie_auth_auto_refreshes_from_refresh_cookie(self):
        _, login_data = login(ADMIN_USERNAME, ADMIN_PASSWORD)
        status, _, body = request(
            "GET",
            "/auth/me",
            extra_headers={
                "Cookie": (
                    "tilletia_access_token=expired-token; "
                    f"tilletia_refresh_token={login_data['refresh_token']}"
                )
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["username"], "admin")

    def test_page_request_with_invalid_cookie_redirects_to_login(self):
        status, _, body = request(
            "GET",
            "/",
            extra_headers={"Cookie": "tilletia_access_token=expired-token"},
        )
        self.assertEqual(status, 200)
        self.assertIn('id="loginForm"', body)

    def test_admin_can_create_user_with_role(self):
        self.assertTrue(create_user().startswith("test_user_"))


class ForcedPasswordChangeTests(unittest.TestCase):
    def test_login_page_has_confirm_password_field(self):
        status, _, body = request("GET", "/login")
        self.assertEqual(status, 200)
        self.assertIn('id="confirmLoginPassword"', body)

    def test_admin_created_user_must_change_password_on_first_login(self):
        username = create_user()
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("POST", "/auth/login", payload={"username": username, "password": TEST_USER_PASSWORD})
        self.assertEqual(ctx.exception.code, 403)
        self.assertTrue(json.loads(ctx.exception.read().decode("utf-8"))["password_change_required"])

    def test_admin_created_user_can_change_initial_password(self):
        username = create_user()
        status, data = change_password(username, TEST_USER_PASSWORD, TEST_USER_NEW_PASSWORD)
        self.assertEqual(status, 200)
        self.assertTrue(data["success"])

    def test_admin_created_user_cannot_change_initial_password_with_mismatch(self):
        username = create_user()
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            change_password(username, TEST_USER_PASSWORD, TEST_USER_NEW_PASSWORD, "different-password")
        self.assertEqual(ctx.exception.code, 400)

    def test_user_can_log_in_after_initial_password_change(self):
        username = create_user()
        status, _ = change_password(username, TEST_USER_PASSWORD, TEST_USER_NEW_PASSWORD)
        self.assertEqual(status, 200)
        login_status, login_data = login(username, TEST_USER_NEW_PASSWORD)
        self.assertEqual(login_status, 200)
        self.assertIn("access_token", login_data)


class AdminCreatedAdminPermissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.username = create_user(role="admin", prefix="test_admin")
        cls.login_data = activate_user(cls.username)
        cls.login_status = 200

    def setUp(self):
        self.status, self.headers, self.body = request("GET", "/", token=self.login_data["access_token"])

    def test_admin_can_create_test_admin_user(self):
        self.assertTrue(self.username.startswith("test_admin_"))

    def test_created_admin_can_log_in(self):
        self.assertEqual(self.login_status, 200)
        self.assertIn("access_token", self.login_data)
        self.assertIn("refresh_token", self.login_data)

    def test_created_admin_can_create_users(self):
        status, _, _ = request(
            "POST",
            "/users",
            token=self.login_data["access_token"],
            payload={"username": f"test_user_{uuid.uuid4().hex[:8]}", "password": TEST_USER_PASSWORD, "roles": ["user"]},
        )
        self.assertEqual(status, 201)

    def test_created_admin_can_access_main_panel(self):
        self.assertEqual(self.status, 200)

    def test_created_admin_can_access_models_page(self):
        status, _, _ = request("GET", "/models", token=self.login_data["access_token"])
        self.assertEqual(status, 200)

    def test_created_admin_sees_models_page_tensorrt_info(self):
        status, _, body = request("GET", "/models", token=self.login_data["access_token"])
        self.assertEqual(status, 200)
        self.assertIn('id="tensorrtInfo"', body)

    def test_created_admin_sees_model_upload_type_selector(self):
        status, _, body = request("GET", "/models", token=self.login_data["access_token"])
        self.assertEqual(status, 200)
        self.assertIn('id="uploadModelType"', body)

    def test_created_admin_sees_model_upload_button(self):
        status, _, body = request("GET", "/models", token=self.login_data["access_token"])
        self.assertEqual(status, 200)
        self.assertIn('id="uploadModelBtn"', body)

    def test_created_admin_sees_model_upload_input(self):
        status, _, body = request("GET", "/models", token=self.login_data["access_token"])
        self.assertEqual(status, 200)
        self.assertIn('id="uploadModelInput"', body)

    def test_created_admin_sees_model_upload_status(self):
        status, _, body = request("GET", "/models", token=self.login_data["access_token"])
        self.assertEqual(status, 200)
        self.assertIn('id="uploadModelStatus"', body)

    def test_created_admin_sees_compile_logs_button(self):
        status, _, body = request("GET", "/models", token=self.login_data["access_token"])
        self.assertEqual(status, 200)
        self.assertIn('id="openCompileLogs"', body)

    def test_created_admin_sees_models_table(self):
        status, _, body = request("GET", "/models", token=self.login_data["access_token"])
        self.assertEqual(status, 200)
        self.assertIn('id="modelsTable"', body)

    def test_created_admin_sees_models_link(self):
        self.assertIn('href="/models"', self.body)

    def test_created_admin_sees_users_link(self):
        self.assertIn('href="/users"', self.body)

    def test_created_admin_sees_snapshot_button(self):
        self.assertIn("id='snapshotBtn'", self.body)

    def test_created_admin_sees_settings_link(self):
        self.assertIn('href="/settings"', self.body)

    def test_created_admin_sees_logout_button(self):
        self.assertIn('id="logoutBtn"', self.body)

    def test_created_admin_can_edit_analysis_number(self):
        self.assertNotRegex(self.body, r"id=['\"]analysisNum['\"][^>]*(disabled|hidden)")

    def test_created_admin_can_change_source_type(self):
        self.assertNotRegex(self.body, r"id=['\"]sourceType['\"][^>]*(disabled|hidden)")

    def test_created_admin_can_change_camera_device(self):
        self.assertNotRegex(self.body, r"id=['\"]camDevice['\"][^>]*(disabled|hidden)")

    def test_created_admin_can_change_camera_mode(self):
        self.assertNotRegex(self.body, r"id=['\"]camMode['\"][^>]*(disabled|hidden)")

    def test_created_admin_can_refresh_cameras(self):
        self.assertNotRegex(self.body, r"id=['\"]refreshCams['\"][^>]*(disabled|hidden)")

    def test_created_admin_can_change_model(self):
        self.assertNotRegex(self.body, r"id=['\"]modelSelect['\"][^>]*(disabled|hidden)")

    def test_created_admin_can_change_confidence(self):
        self.assertNotRegex(self.body, r"id=['\"]confThreshold['\"][^>]*(disabled|hidden)")

    def test_created_admin_can_change_grid_count(self):
        self.assertNotRegex(self.body, r"id=['\"]gridCountEnabled['\"][^>]*(disabled|hidden)")

    def test_created_admin_can_change_grid_debug(self):
        self.assertNotRegex(self.body, r"id=['\"]gridDebugEnabled['\"][^>]*(disabled|hidden)")

    def test_created_admin_can_change_grid_score_threshold(self):
        self.assertNotRegex(self.body, r"id=['\"]gridScoreThreshold['\"][^>]*(disabled|hidden)")

    def test_created_admin_can_refresh_cameras_via_http(self):
        status, _, _ = request("GET", "/api/cameras", token=self.login_data["access_token"])
        self.assertEqual(status, 200)

    def test_created_admin_can_list_models_via_http(self):
        status, _, body = request("GET", "/api/models", token=self.login_data["access_token"])
        self.assertEqual(status, 200)
        self.assertIn("models", json.loads(body))

    def test_created_admin_can_read_model_catalog_via_http(self):
        status, _, body = request("GET", "/api/model-catalog", token=self.login_data["access_token"])
        self.assertEqual(status, 200)
        self.assertIn("models", json.loads(body))

    def test_created_admin_can_read_model_compile_jobs_via_http(self):
        status, _, body = request("GET", "/api/model-compile-jobs", token=self.login_data["access_token"])
        self.assertEqual(status, 200)
        self.assertIn("jobs", json.loads(body))

class PermissionIntegrationTests(unittest.TestCase):
    def test_401_without_token(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("GET", "/api/status")
        self.assertEqual(ctx.exception.code, 401)

    def test_403_with_wrong_role(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("GET", "/models", token=user_token())
        self.assertEqual(ctx.exception.code, 403)

    def test_user_cannot_access_users_page(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("GET", "/users", token=user_token())
        self.assertEqual(ctx.exception.code, 403)

    def test_user_cannot_delete_results(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("DELETE", "/api/results/smoke-test-result", token=user_token())
        self.assertEqual(ctx.exception.code, 403)

    def test_snapshot_requires_auth(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("POST", "/api/snapshot")
        self.assertEqual(ctx.exception.code, 401)

    def test_user_can_reach_snapshot_api(self):
        req = urllib.request.Request(
            f"{BASE_URL}/api/snapshot",
            headers={"Authorization": f"Bearer {user_token()}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as response:
                status = response.status
        except urllib.error.HTTPError as exc:
            status = exc.code

        self.assertIn(status, (200, 400, 504))

    def test_user_can_access_rest(self):
        status, _, _ = request("GET", "/api/status", token=user_token())
        self.assertEqual(status, 200)

    def test_swagger_spec_requires_auth(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("GET", "/apispec_1.json")
        self.assertEqual(ctx.exception.code, 401)

    def test_user_cannot_access_swagger_spec(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("GET", "/apispec_1.json", token=user_token())
        self.assertEqual(ctx.exception.code, 403)

    def test_admin_can_access_swagger_spec(self):
        status, headers, body = request("GET", "/apispec_1.json", token=admin_tokens()["access_token"])
        self.assertEqual(status, 200)
        self.assertIn("application/json", headers.get("Content-Type", ""))
        self.assertIn("/api/config", json.loads(body)["paths"])

    def test_admin_can_access_swagger_ui(self):
        status, headers, body = request("GET", "/api/docs/", token=admin_tokens()["access_token"])
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        self.assertIn("swagger", body.lower())

    def test_admin_can_access_main_panel_html(self):
        status, headers, body = request("GET", "/", token=admin_tokens()["access_token"])
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        self.assertIn("<html", body.lower())


class UserMainPanelPermissionTests(unittest.TestCase):
    def setUp(self):
        self.status, self.headers, self.body = request("GET", "/", token=user_token())

    def test_user_can_open_main_panel(self):
        self.assertEqual(self.status, 200)

    def test_main_panel_returns_html(self):
        self.assertIn("text/html", self.headers.get("Content-Type", ""))

    def test_user_sees_run_button(self):
        self.assertIn("id='run'", self.body)

    def test_user_sees_stop_button(self):
        self.assertIn("id='stop'", self.body)

    def test_user_sees_snapshot_button(self):
        self.assertIn("id='snapshotBtn'", self.body)

    def test_user_sees_results_link(self):
        self.assertIn('href="/results"', self.body)

    def test_user_sees_settings_link(self):
        self.assertIn('href="/settings"', self.body)

    def test_user_sees_logout_button(self):
        self.assertIn('id="logoutBtn"', self.body)

    def test_user_does_not_see_models_link(self):
        self.assertNotIn('href="/models"', self.body)

    def test_user_does_not_see_users_link(self):
        self.assertNotIn('href="/users"', self.body)

    def test_user_cannot_edit_analysis_number(self):
        self.assertRegex(self.body, r"id=['\"]analysisNum['\"][^>]*placeholder=['\"]Auto['\"][^>]*(disabled[^>]*hidden|hidden[^>]*disabled)")

    def test_user_cannot_change_source_type(self):
        self.assertRegex(self.body, r"id=['\"]sourceType['\"][^>]*(disabled[^>]*hidden|hidden[^>]*disabled)")

    def test_user_cannot_change_camera_device(self):
        self.assertRegex(self.body, r"id=['\"]camDevice['\"][^>]*(disabled[^>]*hidden|hidden[^>]*disabled)")

    def test_user_cannot_change_camera_mode(self):
        self.assertRegex(self.body, r"id=['\"]camMode['\"][^>]*(disabled[^>]*hidden|hidden[^>]*disabled)")

    def test_user_cannot_refresh_cameras(self):
        self.assertRegex(self.body, r"id=['\"]refreshCams['\"][^>]*(disabled[^>]*hidden|hidden[^>]*disabled)")

    def test_user_cannot_change_model(self):
        self.assertRegex(self.body, r"id=['\"]modelSelect['\"][^>]*(disabled[^>]*hidden|hidden[^>]*disabled)")

    def test_user_sees_default_confidence_locked(self):
        self.assertRegex(self.body, r"id=['\"]confThreshold['\"][^>]*value=['\"]0\.75['\"][^>]*(disabled[^>]*hidden|hidden[^>]*disabled)")

    def test_user_sees_grid_count_enabled_locked(self):
        self.assertRegex(self.body, r"id=['\"]gridCountEnabled['\"][^>]*checked[^>]*(disabled[^>]*hidden|hidden[^>]*disabled)")

    def test_user_cannot_change_grid_debug(self):
        self.assertRegex(self.body, r"id=['\"]gridDebugEnabled['\"][^>]*(disabled[^>]*hidden|hidden[^>]*disabled)")

    def test_user_sees_default_grid_score_threshold_locked(self):
        self.assertRegex(self.body, r"id=['\"]gridScoreThreshold['\"][^>]*value=['\"]0\.30['\"][^>]*(disabled[^>]*hidden|hidden[^>]*disabled)")


class UserDirectModificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.token = user_token()

    def test_user_cannot_override_analysis_number_via_http(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("POST", "/api/start", token=self.token, payload={"analysis_number": "manual-id"})
        self.assertEqual(ctx.exception.code, 403)

    def test_user_cannot_override_source_type_via_http(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("POST", "/api/start", token=self.token, payload={"source_type": "file", "video": "/tmp/x.mp4"})
        self.assertEqual(ctx.exception.code, 403)

    def test_user_cannot_override_camera_device_via_http(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("POST", "/api/start", token=self.token, payload={"source_type": "camera", "device": "/dev/video9"})
        self.assertEqual(ctx.exception.code, 403)

    def test_user_cannot_override_camera_mode_via_http(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request(
                "POST",
                "/api/start",
                token=self.token,
                payload={"source_type": "camera", "width": 1920, "height": 1080, "fps": 15, "format": "YUYV"},
            )
        self.assertEqual(ctx.exception.code, 403)

    def test_user_cannot_refresh_cameras_via_http(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("GET", "/api/cameras", token=self.token)
        self.assertEqual(ctx.exception.code, 403)

    def test_user_cannot_upload_video_via_http(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("POST", "/api/upload", token=self.token, payload={})
        self.assertEqual(ctx.exception.code, 403)

    def test_user_cannot_override_model_via_http(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("POST", "/api/start", token=self.token, payload={"model_path": "/app/model/ul/custom.engine"})
        self.assertEqual(ctx.exception.code, 403)

    def test_user_cannot_override_confidence_via_http(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("POST", "/api/start", token=self.token, payload={"vis_conf": 0.25})
        self.assertEqual(ctx.exception.code, 403)

    def test_user_cannot_override_grid_count_via_http(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("PUT", "/api/grid", token=self.token, payload={"enabled": False})
        self.assertEqual(ctx.exception.code, 403)

    def test_user_cannot_override_grid_debug_via_http(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("PUT", "/api/grid", token=self.token, payload={"debug_enabled": True})
        self.assertEqual(ctx.exception.code, 403)

    def test_user_cannot_override_grid_score_threshold_via_http(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("PUT", "/api/grid", token=self.token, payload={"score_threshold": 0.10})
        self.assertEqual(ctx.exception.code, 403)

    def test_user_cannot_read_roboflow_settings(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("GET", "/api/roboflow/settings", token=self.token)
        self.assertEqual(ctx.exception.code, 403)

    def test_user_cannot_upload_results_to_roboflow(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("POST", "/api/roboflow/upload", token=self.token, payload={"image_paths": ["run/image.jpg"]})
        self.assertEqual(ctx.exception.code, 403)


class ZDashboardSettingsValueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.admin_token = admin_tokens()["access_token"]
        cls.user_token = user_token()

    def test_admin_selected_source_type_is_used_for_user(self):
        status, _, _ = request("PUT", "/api/dashboard-settings", token=self.admin_token, payload={"source_type": "file"})
        self.assertEqual(status, 200)
        status, _, body = request("GET", "/api/dashboard-settings", token=self.user_token)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["source_type"], "file")

    def test_admin_selected_camera_device_is_used_for_user(self):
        status, _, _ = request("PUT", "/api/dashboard-settings", token=self.admin_token, payload={"camera_device": "/dev/video7"})
        self.assertEqual(status, 200)
        status, _, body = request("GET", "/api/dashboard-settings", token=self.user_token)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["camera_device"], "/dev/video7")

    def test_admin_selected_camera_mode_is_used_for_user(self):
        status, _, _ = request(
            "PUT",
            "/api/dashboard-settings",
            token=self.admin_token,
            payload={"camera_mode": {"width": 1920, "height": 1080, "fps": 15, "format": "YUYV"}},
        )
        self.assertEqual(status, 200)
        status, _, body = request("GET", "/api/dashboard-settings", token=self.user_token)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["camera_mode"], {"width": 1920, "height": 1080, "fps": 15, "format": "YUYV"})

    def test_admin_selected_model_is_used_for_user(self):
        status, _, _ = request(
            "PUT",
            "/api/dashboard-settings",
            token=self.admin_token,
            payload={"model_path": "/app/model/ul/custom.engine"},
        )
        self.assertEqual(status, 200)
        status, _, body = request("GET", "/api/dashboard-settings", token=self.user_token)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["model_path"], "/app/model/ul/custom.engine")

    def test_admin_selected_confidence_is_used_for_user(self):
        status, _, _ = request("PUT", "/api/dashboard-settings", token=self.admin_token, payload={"vis_conf": 0.55})
        self.assertEqual(status, 200)
        status, _, body = request("GET", "/api/dashboard-settings", token=self.user_token)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["vis_conf"], 0.55)

    def test_caption_setting_is_additive_and_preserved_by_legacy_updates(self):
        status, _, _ = request(
            "PUT",
            "/api/dashboard-settings",
            token=self.admin_token,
            payload={"captions_enabled": True},
        )
        self.assertEqual(status, 200)

        status, _, _ = request(
            "PUT",
            "/api/dashboard-settings",
            token=self.admin_token,
            payload={"vis_conf": 0.55},
        )
        self.assertEqual(status, 200)
        status, _, body = request("GET", "/api/dashboard-settings", token=self.user_token)
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["captions_enabled"])

        status, _, _ = request(
            "PUT",
            "/api/dashboard-settings",
            token=self.admin_token,
            payload={"captions_enabled": False},
        )
        self.assertEqual(status, 200)
        status, _, body = request("GET", "/api/dashboard-settings", token=self.user_token)
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(body)["captions_enabled"])

    def test_admin_selected_grid_count_is_used_for_user(self):
        status, _, _ = request("PUT", "/api/dashboard-settings", token=self.admin_token, payload={"grid_count_enabled": False})
        self.assertEqual(status, 200)
        status, _, body = request("GET", "/api/dashboard-settings", token=self.user_token)
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(body)["grid_count_enabled"])

    def test_admin_selected_grid_debug_is_used_for_user(self):
        status, _, _ = request("PUT", "/api/dashboard-settings", token=self.admin_token, payload={"grid_debug_enabled": True})
        self.assertEqual(status, 200)
        status, _, body = request("GET", "/api/dashboard-settings", token=self.user_token)
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["grid_debug_enabled"])

    def test_admin_selected_grid_score_threshold_is_used_for_user(self):
        status, _, _ = request("PUT", "/api/dashboard-settings", token=self.admin_token, payload={"grid_score_threshold": 0.65})
        self.assertEqual(status, 200)
        status, _, body = request("GET", "/api/dashboard-settings", token=self.user_token)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["grid_score_threshold"], 0.65)


class UserResultsPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.token = user_token()

    def setUp(self):
        self.status, self.headers, self.body = request("GET", "/results", token=self.token)

    def test_user_can_open_results_page(self):
        self.assertEqual(self.status, 200)

    def test_results_page_returns_html(self):
        self.assertIn("text/html", self.headers.get("Content-Type", ""))

    def test_results_page_has_date_filter(self):
        self.assertIn('id="dateFilter"', self.body)

    def test_results_page_has_apply_filter_button(self):
        self.assertIn('id="applyFilters"', self.body)

    def test_results_page_has_clear_filter_button(self):
        self.assertIn('id="clearFilters"', self.body)

    def test_results_page_has_results_table(self):
        self.assertIn('id="resultsTable"', self.body)

    def test_results_page_does_not_have_owner_column(self):
        self.assertNotIn("<th>Owner</th>", self.body)

    def test_results_page_does_not_have_roboflow_upload_button(self):
        self.assertNotIn('id="uploadToRoboflowBtn"', self.body)


class AdminResultsPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.token = admin_tokens()["access_token"]

    def test_admin_results_page_has_owner_column(self):
        status, _, body = request("GET", "/results", token=self.token)
        self.assertEqual(status, 200)
        self.assertIn("<th>Owner</th>", body)

    def test_admin_results_page_has_roboflow_upload_button(self):
        status, _, body = request("GET", "/results", token=self.token)
        self.assertEqual(status, 200)
        self.assertIn('id="uploadToRoboflowBtn"', body)

    def test_admin_roboflow_upload_requires_selection(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("POST", "/api/roboflow/upload", token=self.token, payload={"image_paths": []})
        self.assertEqual(ctx.exception.code, 400)

    def test_admin_roboflow_upload_rejects_traversal(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("POST", "/api/roboflow/upload", token=self.token, payload={"image_paths": ["../secret.jpg"]})
        self.assertEqual(ctx.exception.code, 400)

    def test_admin_roboflow_upload_limits_batch_size(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("POST", "/api/roboflow/upload", token=self.token, payload={"image_paths": ["run/image.jpg"] * 101})
        self.assertEqual(ctx.exception.code, 400)


class AdminUsersPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.token = admin_tokens()["access_token"]

    def setUp(self):
        self.status, self.headers, self.body = request("GET", "/users", token=self.token)

    def test_admin_can_open_users_page(self):
        self.assertEqual(self.status, 200)

    def test_users_page_returns_html(self):
        self.assertIn("text/html", self.headers.get("Content-Type", ""))

    def test_users_page_has_users_table(self):
        self.assertIn('id="usersTable"', self.body)

    def test_users_page_has_username_input(self):
        self.assertIn('id="newUsername"', self.body)

    def test_users_page_has_initial_password_input(self):
        self.assertIn('id="newPassword"', self.body)

    def test_users_page_has_role_selector(self):
        self.assertIn('id="newRole"', self.body)

    def test_users_page_has_create_user_button(self):
        self.assertIn('id="createUserBtn"', self.body)

    def test_users_page_explains_password_change_on_first_login(self):
        self.assertIn("change password on first login", self.body.lower())


class UserSettingsPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.username = create_user()
        cls.token = activate_user(cls.username)["access_token"]

    def setUp(self):
        self.status, self.headers, self.body = request("GET", "/settings", token=self.token)

    def test_user_can_open_settings_page(self):
        self.assertEqual(self.status, 200)

    def test_settings_page_returns_html(self):
        self.assertIn("text/html", self.headers.get("Content-Type", ""))

    def test_settings_page_shows_read_only_username(self):
        self.assertRegex(
            self.body,
            rf"id=\"settingsUsername\"[^>]*value=\"{self.username}\"[^>]*readonly",
        )

    def test_settings_page_shows_read_only_role(self):
        self.assertRegex(
            self.body,
            r"id=\"settingsRole\"[^>]*value=\"user\"[^>]*readonly",
        )

    def test_settings_page_has_password_fields(self):
        self.assertIn('id="settingsCurrentPassword"', self.body)
        self.assertIn('id="settingsNewPassword"', self.body)
        self.assertIn('id="settingsConfirmPassword"', self.body)
        self.assertIn('id="changePasswordBtn"', self.body)

    def test_user_settings_page_does_not_expose_roboflow_fields(self):
        self.assertNotIn('id="roboflowStorageNotice"', self.body)
        self.assertNotIn('id="allowInsecureFileStorage"', self.body)
        self.assertNotIn('id="roboflowApiToken"', self.body)


class AdminSettingsPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.token = admin_tokens()["access_token"]

    def test_admin_can_open_settings_page(self):
        status, _, body = request("GET", "/settings", token=self.token)
        self.assertEqual(status, 200)
        self.assertRegex(body, r"id=\"settingsRole\"[^>]*value=\"admin\"[^>]*readonly")

    def test_admin_settings_page_has_roboflow_fields(self):
        status, _, body = request("GET", "/settings", token=self.token)
        self.assertEqual(status, 200)
        self.assertIn('id="roboflowProjectName"', body)
        self.assertIn('id="roboflowStorageNotice"', body)
        self.assertIn('id="allowInsecureFileStorage"', body)
        self.assertIn('id="roboflowApiToken"', body)
        self.assertLess(
            body.index('id="roboflowStorageNotice"'),
            body.index('id="roboflowApiToken"'),
        )
        self.assertLess(
            body.index('id="allowInsecureFileStorage"'),
            body.index('id="roboflowApiToken"'),
        )

    def test_admin_roboflow_settings_response_never_exposes_token(self):
        status, _, body = request("GET", "/api/roboflow/settings", token=self.token)
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertNotIn("api_token", data)
        self.assertIn("api_token_configured", data)
        self.assertIn("api_token_usable", data)
        self.assertIn("secure_storage_available", data)
        self.assertIn(data["secure_storage_status"], ("available", "unavailable", "error"))
        self.assertIn(
            data["api_token_storage"],
            (
                "none",
                "memory",
                "encrypted",
                "encrypted_unavailable",
                "plaintext_file",
                "plaintext_file_unconfirmed",
                "plaintext_file_unavailable",
            ),
        )
        self.assertIn("api_token_persistent", data)

    def test_admin_roboflow_settings_reject_non_boolean_plaintext_confirmation(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request(
                "PUT",
                "/api/roboflow/settings",
                token=self.token,
                payload={"allow_insecure_file_storage": "true"},
            )
        self.assertEqual(ctx.exception.code, 400)


class AuthenticatedPasswordChangeTests(unittest.TestCase):
    def test_user_can_change_password_after_activation(self):
        username = create_user(prefix="settings_user")
        activate_user(username)
        updated_password = f"{TEST_USER_NEW_PASSWORD}_{uuid.uuid4().hex[:8]}"

        status, data = change_password(username, TEST_USER_NEW_PASSWORD, updated_password)
        self.assertEqual(status, 200)
        self.assertTrue(data["success"])

        login_status, login_data = login(username, updated_password)
        self.assertEqual(login_status, 200)
        self.assertIn("access_token", login_data)


class ZAdminCreatedAdminOverrideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.username = create_user(role="admin", prefix="test_admin")
        cls.login_data = activate_user(cls.username)

    def test_created_admin_can_override_grid_count_via_http(self):
        status, _, _ = request("PUT", "/api/grid", token=self.login_data["access_token"], payload={"enabled": False})
        self.assertEqual(status, 200)

    def test_created_admin_can_override_grid_debug_via_http(self):
        status, _, _ = request("PUT", "/api/grid", token=self.login_data["access_token"], payload={"debug_enabled": True})
        self.assertEqual(status, 200)

    def test_created_admin_can_override_grid_score_threshold_via_http(self):
        status, _, _ = request("PUT", "/api/grid", token=self.login_data["access_token"], payload={"score_threshold": 0.65})
        self.assertEqual(status, 200)

    def test_created_admin_can_override_dashboard_settings_via_http(self):
        status, _, _ = request(
            "PUT",
            "/api/dashboard-settings",
            token=self.login_data["access_token"],
            payload={"vis_conf": 0.55, "model_path": "/app/model/ul/custom.engine"},
        )
        self.assertEqual(status, 200)


class UserResultsVisibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.username = create_user()
        cls.token = activate_user(cls.username)["access_token"]
        cls.admin_token = admin_tokens()["access_token"]
        cls.user_run = f"user-run-{uuid.uuid4().hex[:8]}"
        cls.admin_run = f"admin-run-{uuid.uuid4().hex[:8]}"

        for run_id, owner in ((cls.user_run, cls.username), (cls.admin_run, ADMIN_USERNAME)):
            run_dir = OUTPUT_HQ_DIR / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "metadata.json").write_text(json.dumps({"owner": owner}), encoding="utf-8")
            (run_dir / f"{run_id}.csv").write_text(
                'frame,analysis_number,detected_objects_per_class,s_value_per_class,detections\n'
                '1,test,"{""Tilletia"": 2}","{""Tilletia"": 5.6}",[]\n',
                encoding="utf-8",
            )
            (run_dir / f"{run_id}.mkv").write_bytes(b"0")

    @classmethod
    def tearDownClass(cls):
        for run_id in (cls.user_run, cls.admin_run):
            shutil.rmtree(OUTPUT_HQ_DIR / run_id, ignore_errors=True)

    def test_user_sees_only_own_results(self):
        status, _, body = request("GET", "/api/results", token=self.token)
        self.assertEqual(status, 200)
        result_ids = [item["id"] for item in json.loads(body)["results"]]
        self.assertIn(self.user_run, result_ids)
        self.assertNotIn(self.admin_run, result_ids)
        own_result = next(item for item in json.loads(body)["results"] if item["id"] == self.user_run)
        self.assertEqual(own_result["video_size"], "0.0 MB")
        self.assertNotIn("detected_objects", own_result)
        self.assertNotIn("s_value", own_result)
        self.assertNotIn("detected_objects_per_class", own_result)

    def test_user_sees_v2_per_class_results(self):
        status, _, body = request("GET", "/api/v2/results", token=self.token)
        self.assertEqual(status, 200)
        own_result = next(item for item in json.loads(body)["results"] if item["id"] == self.user_run)
        self.assertEqual(own_result["detected_objects_per_class"], {"Tilletia": 2})
        self.assertEqual(own_result["s_value_per_class"], {"Tilletia": 5.6})
        self.assertNotIn("detected_objects", own_result)

    def test_user_search_sees_only_own_results(self):
        status, _, body = request("GET", f"/api/results/search?analysis_id={self.user_run}", token=self.token)
        self.assertEqual(status, 200)
        result_ids = [item["analysis_id"] for item in json.loads(body)["results"]]
        self.assertEqual(result_ids, [self.user_run])

        status, _, body = request("GET", f"/api/results/search?analysis_id=run-", token=self.token)
        self.assertEqual(status, 200)
        result_ids = [item["analysis_id"] for item in json.loads(body)["results"]]
        self.assertNotIn(self.admin_run, result_ids)
        self.assertNotIn(self.user_run, result_ids)

    def test_user_can_read_last_row_for_own_result(self):
        status, _, body = request("GET", f"/api/results/{self.user_run}/last-row", token=self.token)
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["analysis_id"], self.user_run)
        self.assertEqual(data["row"]["analysis_number"], "test")
        self.assertEqual(data["row"]["total_unique_objects"], 2)
        self.assertEqual(data["row"]["s_value"], 5.6)
        self.assertNotIn("detected_objects_per_class", data["row"])

    def test_user_can_read_v2_last_row_for_own_result(self):
        status, _, body = request("GET", f"/api/v2/results/{self.user_run}/last-row", token=self.token)
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["analysis_id"], self.user_run)
        self.assertEqual(data["row"]["detected_objects_per_class"], {"Tilletia": 2})
        self.assertEqual(data["row"]["s_value_per_class"], {"Tilletia": 5.6})
        self.assertNotIn("total_unique_objects", data["row"])

    def test_user_cannot_read_last_row_for_foreign_result(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("GET", f"/api/results/{self.admin_run}/last-row", token=self.token)
        self.assertEqual(ctx.exception.code, 403)

    def test_user_can_download_own_result_file(self):
        status, headers, body = request("GET", f"/download/{self.user_run}/{self.user_run}.csv", token=self.token)
        self.assertEqual(status, 200)
        self.assertIn("text/csv", headers.get("Content-Type", ""))
        self.assertIn("frame,analysis_number", body)

    def test_user_cannot_download_foreign_result_file(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("GET", f"/download/{self.admin_run}/{self.admin_run}.csv", token=self.token)
        self.assertEqual(ctx.exception.code, 403)

    def test_user_can_download_own_result_zip(self):
        req = urllib.request.Request(
            f"{BASE_URL}/api/results/{self.user_run}/download",
            headers={"Authorization": f"Bearer {self.token}"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            self.assertEqual(response.status, 200)
            self.assertIn("application/zip", response.headers.get("Content-Type", ""))
            self.assertTrue(response.read().startswith(b"PK"))

    def test_user_cannot_download_foreign_result_zip(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("GET", f"/api/results/{self.admin_run}/download", token=self.token)
        self.assertEqual(ctx.exception.code, 403)

    def test_admin_v2_results_api_exposes_owner_username(self):
        status, _, body = request("GET", "/api/v2/results", token=self.admin_token)
        self.assertEqual(status, 200)
        results = {item["id"]: item for item in json.loads(body)["results"]}
        self.assertEqual(results[self.user_run]["owner_username"], self.username)
        self.assertEqual(results[self.admin_run]["owner_username"], ADMIN_USERNAME)


class AdminModelsOwnerColumnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.token = admin_tokens()["access_token"]

    def test_models_page_has_owner_column(self):
        status, _, body = request("GET", "/models", token=self.token)
        self.assertEqual(status, 200)
        self.assertIn("<th>Owner</th>", body)

    def test_model_catalog_exposes_owner_username(self):
        status, _, body = request("GET", "/api/model-catalog", token=self.token)
        self.assertEqual(status, 200)
        models = json.loads(body)["models"]
        self.assertTrue(models)
        self.assertIn("owner_username", models[0])


class ViewerPermissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.token = user_token(role="viewer")

    def assertForbidden(self, method, path, payload=None):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request(method, path, token=self.token, payload=payload)
        self.assertEqual(ctx.exception.code, 403)

    def test_viewer_can_open_main_panel_in_read_only_mode(self):
        status, _, body = request("GET", "/", token=self.token)
        self.assertEqual(status, 200)
        self.assertIn("Режим перегляду", body)

    def test_viewer_can_view_status(self):
        status, _, _ = request("GET", "/api/status", token=self.token)
        self.assertEqual(status, 200)

    def test_viewer_can_list_results(self):
        status, _, _ = request("GET", "/api/v2/results", token=self.token)
        self.assertEqual(status, 200)

    def test_viewer_cannot_start_pipeline(self):
        self.assertForbidden("POST", "/api/start", payload={})

    def test_viewer_cannot_stop_pipeline(self):
        self.assertForbidden("POST", "/api/stop", payload={})

    def test_viewer_cannot_take_snapshot(self):
        self.assertForbidden("POST", "/api/snapshot", payload={})

    def test_viewer_cannot_enter_manual_count(self):
        self.assertForbidden(
            "PUT",
            "/api/results/smoke-test-result/manual-count",
            payload={"manual_spore_count_per_class": {"Tilletia": 1}},
        )

    def test_viewer_cannot_delete_results(self):
        self.assertForbidden("DELETE", "/api/results/smoke-test-result")

    def test_viewer_cannot_access_users_page(self):
        self.assertForbidden("GET", "/users")


class EngineerPermissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.token = user_token(role="engineer")

    def assertForbidden(self, method, path):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request(method, path, token=self.token)
        self.assertEqual(ctx.exception.code, 403)

    def test_engineer_can_open_models_page(self):
        status, _, _ = request("GET", "/models", token=self.token)
        self.assertEqual(status, 200)

    def test_engineer_can_access_swagger_spec(self):
        status, _, _ = request("GET", "/apispec_1.json", token=self.token)
        self.assertEqual(status, 200)

    def test_engineer_cannot_access_users_page(self):
        self.assertForbidden("GET", "/users")

    def test_engineer_cannot_read_smtp_settings(self):
        self.assertForbidden("GET", "/api/smtp/settings")

    def test_engineer_cannot_delete_results(self):
        self.assertForbidden("DELETE", "/api/results/smoke-test-result")


class AdminUserManagementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.admin_token = admin_tokens()["access_token"]
        _, _, body = request("GET", "/auth/me", token=cls.admin_token)
        cls.admin_id = json.loads(body)["id"]

    def _user_id(self, username):
        status, data = login(username, TEST_USER_NEW_PASSWORD)
        self.assertEqual(status, 200)
        _, _, body = request("GET", "/auth/me", token=data["access_token"])
        return json.loads(body)["id"]

    def test_admin_can_change_user_role(self):
        username = create_user()
        activate_user(username)
        status, _, body = request(
            "PATCH", f"/users/{self._user_id(username)}", token=self.admin_token, payload={"roles": ["viewer"]}
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["roles"], ["viewer"])

    def test_deactivated_user_cannot_log_in_or_use_token(self):
        username = create_user()
        token = activate_user(username)["access_token"]
        status, _, _ = request(
            "PATCH", f"/users/{self._user_id(username)}", token=self.admin_token, payload={"active": False}
        )
        self.assertEqual(status, 200)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            login(username, TEST_USER_NEW_PASSWORD)
        self.assertEqual(ctx.exception.code, 401)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("GET", "/auth/me", token=token)
        self.assertEqual(ctx.exception.code, 401)

    def test_reset_password_forces_change_on_next_login(self):
        username = create_user()
        activate_user(username)
        status, _, _ = request(
            "POST",
            f"/users/{self._user_id(username)}/reset-password",
            token=self.admin_token,
            payload={"password": TEST_USER_PASSWORD},
        )
        self.assertEqual(status, 200)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            login(username, TEST_USER_PASSWORD)
        self.assertEqual(ctx.exception.code, 403)
        self.assertTrue(json.loads(ctx.exception.read().decode("utf-8"))["password_change_required"])

    def test_admin_can_skip_password_change_for_service_account(self):
        username = f"test_erp_{uuid.uuid4().hex[:8]}"
        _, _, body = request(
            "POST",
            "/users",
            token=self.admin_token,
            payload={"username": username, "password": TEST_USER_PASSWORD, "roles": ["viewer"]},
        )
        status, _, _ = request(
            "PATCH",
            f"/users/{json.loads(body)['id']}",
            token=self.admin_token,
            payload={"force_password_change": False},
        )
        self.assertEqual(status, 200)
        status, data = login(username, TEST_USER_PASSWORD)
        self.assertEqual(status, 200)
        self.assertIn("access_token", data)

    def test_admin_cannot_deactivate_self(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("PATCH", f"/users/{self.admin_id}", token=self.admin_token, payload={"active": False})
        self.assertEqual(ctx.exception.code, 400)

    def test_admin_cannot_remove_own_admin_role(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("PATCH", f"/users/{self.admin_id}", token=self.admin_token, payload={"roles": ["user"]})
        self.assertEqual(ctx.exception.code, 400)

    def test_invalid_role_is_rejected(self):
        username = create_user()
        activate_user(username)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request(
                "PATCH", f"/users/{self._user_id(username)}", token=self.admin_token, payload={"roles": ["root"]}
            )
        self.assertEqual(ctx.exception.code, 400)

    def test_unknown_user_returns_404(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("PATCH", "/users/999999999", token=self.admin_token, payload={"roles": ["user"]})
        self.assertEqual(ctx.exception.code, 404)

    def test_user_cannot_manage_users(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            request("PATCH", f"/users/{self.admin_id}", token=user_token(), payload={"roles": ["user"]})
        self.assertEqual(ctx.exception.code, 403)


if __name__ == "__main__":
    unittest.main()

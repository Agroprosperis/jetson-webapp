import re
import sys
import unittest
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from auth import ROLE_PERMISSIONS, VALID_ROLES, get_permissions_for_roles


ADMIN_ONLY = {"users:manage", "smtp:manage", "results:delete"}
RUN_CONTROL = {"pipeline:start", "pipeline:stop", "pipeline:snapshot", "stage:move"}
CONFIGURATION = {
    "dashboard:configure",
    "models:manage",
    "roboflow:manage",
    "swagger:view",
    "cameras:view",
    "upload:video",
}


class RolePermissionTests(unittest.TestCase):
    def test_every_valid_role_has_permissions(self):
        self.assertEqual(set(VALID_ROLES), set(ROLE_PERMISSIONS))

    def test_admin_has_every_permission(self):
        every = set().union(*ROLE_PERMISSIONS.values())
        self.assertEqual(ROLE_PERMISSIONS["admin"], every)

    def test_admin_only_permissions(self):
        for role in ("engineer", "user", "viewer"):
            self.assertFalse(ROLE_PERMISSIONS[role] & ADMIN_ONLY, role)

    def test_engineer_is_admin_without_user_smtp_and_delete(self):
        self.assertEqual(ROLE_PERMISSIONS["engineer"], ROLE_PERMISSIONS["admin"] - ADMIN_ONLY)

    def test_user_runs_analysis_but_sees_only_own_results(self):
        user = ROLE_PERMISSIONS["user"]
        self.assertTrue(RUN_CONTROL <= user)
        self.assertNotIn("results:view_all", user)
        self.assertFalse(user & CONFIGURATION)

    def test_viewer_sees_all_results_but_controls_nothing(self):
        viewer = ROLE_PERMISSIONS["viewer"]
        self.assertIn("results:view_all", viewer)
        self.assertIn("results:download", viewer)
        self.assertFalse(viewer & RUN_CONTROL)
        self.assertFalse(viewer & CONFIGURATION)
        self.assertNotIn("results:annotate", viewer)

    def test_permissions_for_several_roles_are_merged(self):
        merged = get_permissions_for_roles(["viewer", "user"])
        self.assertEqual(set(merged), ROLE_PERMISSIONS["viewer"] | ROLE_PERMISSIONS["user"])

    def test_every_required_permission_is_granted_to_some_role(self):
        granted = set().union(*ROLE_PERMISSIONS.values())
        pattern = re.compile(r"""(?:require_permission|user_has_permission)\([^"']*["']([a-z_]+:[a-z_]+)["']""")
        required = set()
        for path in SRC_DIR.rglob("*.py"):
            required.update(pattern.findall(path.read_text(encoding="utf-8")))
        self.assertTrue(required)
        self.assertEqual(required - granted, set())


if __name__ == "__main__":
    unittest.main()

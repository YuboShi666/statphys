"""Exercise release helpers offline, including when run outside a checkout."""
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
from pathlib import Path
import unittest


def load_tool(name):
    path = Path(__file__).resolve().parents[1] / "tools" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


settings = load_tool("configure_github")


class GitHubSettingsTests(unittest.TestCase):
    def setUp(self):
        self.repo = {"id": 1501863217, "full_name": settings.REPO, "default_branch": "main",
                     "private": True, "homepage": "https://example.org/guide"}
        self.topics = ["physics"]
        self.rules = []
        self.env = []
        self.tags = []
        self.writes = []

    def api(self, method, path="", body=None):
        if method == "GET":
            if path.startswith("/rulesets/"):
                return self.rules[int(path.split("/")[-1])]
            return {"": self.repo, "/topics": {"names": self.topics},
                    "/rulesets?per_page=100": self.rules,
                    "/environments?per_page=100": {"total_count": len(self.env), "environments": self.env},
                    "/environments/pypi": self.env[0] if self.env else None,
                    "/environments/pypi/deployment-branch-policies": {
                        "total_count": len(self.tags), "branch_policies": self.tags}}[path]
        self.writes.append((method, path))
        if path == "":
            self.assertEqual(set(body), {"description"})
            self.repo.update(body)
        elif path == "/topics":
            self.topics = body["names"]
        elif path == "/rulesets":
            self.rules.append(dict(body, id=len(self.rules)))
        elif path == "/environments/pypi":
            self.env.append(dict(body, name="pypi"))
        elif path == "/environments/pypi/deployment-branch-policies":
            self.tags.append(body)
        else:
            self.fail(f"Unexpected write to {path}")

    def test_preview_apply_and_repeat(self):
        with redirect_stdout(StringIO()):
            self.assertEqual(settings.configure(api=self.api), [])
            self.assertFalse(self.writes)
            self.assertEqual(settings.configure(True, self.api), [])
            self.assertEqual(len(self.writes), 6)
            self.assertTrue(self.repo["private"])
            self.assertIn("physics", self.topics)
            self.assertEqual(self.tags, [{"name": "v*", "type": "tag"}])
            self.assertEqual([r["conditions"]["ref_name"]["include"] for r in self.rules],
                             [["refs/heads/main"], ["refs/tags/v*"]])
            self.writes.clear()
            self.assertEqual(settings.configure(True, self.api), [])
            self.assertFalse(self.writes)

    def test_preserve_conflicting_settings(self):
        with redirect_stdout(StringIO()):
            settings.configure(True, self.api)
            self.rules[0]["enforcement"] = "disabled"
            self.tags[0] = {"name": "v1.*", "type": "tag"}
            self.topics = [f"tag-{i}" for i in range(20)]
            self.writes.clear()
            self.assertEqual(len(settings.configure(True, self.api)), 3)
            self.assertFalse(self.writes)

    def test_refuse_unexpected_repository(self):
        self.repo["id"] += 1
        with self.assertRaises(ValueError):
            settings.configure(True, self.api)
        self.assertFalse(self.writes)


class TranscriptionTests(unittest.TestCase):
    def test_reject_missing_duplicate_or_changed_values(self):
        audit = load_tool("check_figure3")
        rows = [dict(side="100", temperature=i, method=method, m=.4, cv=2.)
                for method in audit.COLORS for i in range(16)]
        paths = {(method, q): [(i, y) for i in range(16)]
                 for method in audit.COLORS for q, y in (("m", .4), ("cv", 2.))}
        self.assertEqual(max(audit.compare(rows, paths).values()), 0.)
        for data in (rows[1:], rows + rows[:1], [dict(rows[0], cv=3.)] + rows[1:]):
            with self.assertRaises(ValueError):
                audit.compare(data, paths)

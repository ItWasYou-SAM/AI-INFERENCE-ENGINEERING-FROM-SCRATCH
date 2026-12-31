"""Shared by the tests: import the tool from the folder above, and give it a temporary work folder."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab  # noqa: E402


class WorkCase(unittest.TestCase):
    """Each test gets its own empty work folder, so nothing touches a real setup."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        for name, path in {"WORK": self.work, "CLONE": self.work / "vllm", "PRISTINE": self.work / "pristine"}.items():
            p = mock.patch.object(lab, name, path)
            p.start()
            self.addCleanup(p.stop)


class RepoCase(WorkCase):
    """A tiny git repository stands in for the learner's vLLM. Like after setup, it sits on the tag, on no branch."""

    source = "class P:\n    def a(self):\n        return 1\n"
    track = {"vllm": {"tag": "v1", "repo": "o/r"},
             "stages": {"4": {"title": "T", "files": {"vllm/f.py": ["P.a"]}, "hints": ["first", "second"], "test_file": "t.py", "tests": ["test_a"]}}}

    def git(self, *a):
        return subprocess.run(["git", "-C", str(lab.CLONE), "-c", "user.name=t", "-c", "user.email=t@localhost", *a],
                              check=True, capture_output=True, text=True).stdout.strip()

    def setUp(self):
        super().setUp()
        (lab.CLONE / "vllm").mkdir(parents=True)
        (lab.CLONE / "tests").mkdir()
        self.f = lab.CLONE / "vllm" / "f.py"
        self.f.write_text(self.source)
        (lab.CLONE / "tests" / "t.py").write_text("old test\n")
        (lab.CLONE / "pyproject.toml").write_text("")
        (lab.CLONE / ".gitignore").write_text("*.so\n")
        self.git("init", "-q")
        self.git("add", ".")
        self.git("commit", "-qm", "one")
        self.git("tag", "v1")
        self.git("checkout", "-q", "--detach", "v1")
        (lab.CLONE / "vllm" / "built.so").write_text("binary")

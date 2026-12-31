import contextlib
import io
import subprocess
from pathlib import Path
from unittest import mock

from helpers import RepoCase, lab

import bugs

PR = """diff --git a/tests/t.py b/tests/t.py
--- a/tests/t.py
+++ b/tests/t.py
@@ -1 +1 @@
-old test
+new test
diff --git a/vllm/f.py b/vllm/f.py
--- a/vllm/f.py
+++ b/vllm/f.py
@@ -1,3 +1,3 @@
 class P:
     def a(self):
-        return 1
+        return 3
"""
OLD, LIVE = "b1", "b4"                    # a bug we put back, and one that is still in the release
MY_TEST = "def test_mine():\n    assert True\n"


class BugCase(RepoCase):
    def setUp(self):
        super().setUp()
        common = {"title": "T", "chapter": "V.1", "files": ["vllm/f.py"], "also": ["4"], "hints": ["one", "two"], "hidden": ["bugs/test_hidden.py"],
                  "report": "A report.", "expect": "This.", "strip": []}
        self.bugs = {
            OLD: {**common, "fix": 7, "strip": ["tests/u.py::test_tells"],
                  "edits": [{"file": "vllm/f.py", "within": "P.a", "old": "return 1", "new": "return 2"}]},
            LIVE: {**common, "fix": 9, "in_release": True}}
        folder = self.work / "course"
        folder.mkdir()
        (folder / "test_hidden.py").write_text("def test_hidden():\n    pass\n")
        for b in self.bugs:
            (folder / f"test_{b}_start.py").write_text(f'"""Your test for {b}."""\n')
        (lab.CLONE / "tests" / "u.py").write_text("def test_other():\n    pass\n\n\n@deco\ndef test_tells():\n    pass\n")
        self.git("add", ".")
        self.git("commit", "-qm", "two")
        self.git("tag", "-f", "v1")
        lab.ensure_pristine(self.track)
        for target, name, value in ((bugs, "BUGS", folder), (bugs, "load_bugs", lambda: self.bugs), (lab, "download", mock.Mock(return_value=PR))):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    def do(self, command, bug, *more):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                bugs.COMMANDS[command](self.track, bug, *more)
            except SystemExit as e:
                print(e)
        return out.getvalue()

    def mine(self, bug):
        return lab.CLONE / bugs.my_test(bug)


class StartTest(BugCase):
    def test_puts_the_bug_back_and_adds_a_test_file(self):
        out = self.do("start", OLD)
        self.assertIn("return 2", self.f.read_text())
        self.assertIn("Your test for b1", self.mine(OLD).read_text())
        self.assertEqual(self.git("branch", "--show-current"), "bug-b1")
        self.assertEqual(self.git("status", "--porcelain"), "")
        self.assertIn("A report.", out)

    def test_nothing_the_learner_would_normally_see_gives_the_bug_away(self):
        out = self.do("start", OLD)
        self.assertNotIn("test_tells", (lab.CLONE / "tests/u.py").read_text())
        self.assertIn("test_other", (lab.CLONE / "tests/u.py").read_text())
        self.assertEqual(len(self.git("log", "--format=%H").split()), 1)          # no parent, so git show has nothing to compare with
        self.assertNotIn("7", out.replace(str(self.work), ""))                    # the pull request

    def test_starting_again_keeps_the_work(self):
        self.do("start", OLD)
        self.mine(OLD).write_text(MY_TEST)
        self.assertIn("unsaved changes", self.do("start", LIVE))
        self.git("commit", "-qam", "mine")
        self.do("start", LIVE)
        self.do("start", OLD)
        self.assertEqual(self.mine(OLD).read_text(), MY_TEST)

    def test_a_new_file_of_the_learner_is_never_overwritten(self):
        self.mine(OLD).parent.mkdir(parents=True)
        self.mine(OLD).write_text("precious")
        self.assertIn("already", self.do("start", OLD))
        self.assertEqual(self.mine(OLD).read_text(), "precious")
        self.assertEqual(self.git("branch", "--show-current"), "")

    def test_commits_on_no_branch_are_kept(self):
        self.git("commit", "-q", "--allow-empty", "-m", "loose")
        loose = self.git("rev-parse", "HEAD")
        self.do("start", OLD)
        self.assertIn("my-work-", self.git("branch", "--contains", loose))

    def test_a_bug_that_is_still_in_the_release_needs_the_fix_from_github(self):
        lab.download.side_effect = SystemExit("Could not reach GitHub")
        before = self.git("rev-parse", "HEAD")
        self.assertIn("Could not reach", self.do("start", LIVE))
        self.assertEqual((self.git("branch", "--show-current"), self.git("rev-parse", "HEAD")), ("", before))
        self.assertEqual(self.git("branch", "--list", "bug-*"), "")
        lab.download.side_effect = None
        self.do("start", LIVE)
        self.assertIn("return 1", self.f.read_text())
        lab.download.side_effect = SystemExit("offline")                           # it was saved, so the rest works offline
        self.assertIn("return 3", bugs.fixed(self.track, LIVE)["vllm/f.py"])

    def test_stopped_in_the_middle_leaves_no_half_made_bug(self):
        real = lab.run
        for word in ("read-tree", "hash-object", "write-tree", "commit-tree", "update-ref", "switch"):
            def stops(cmd, **kw):
                if word in cmd:
                    raise KeyboardInterrupt
                return real(cmd, **kw)
            with self.subTest(word), mock.patch.object(lab, "run", stops), self.assertRaises(KeyboardInterrupt):
                self.do("start", OLD)
            self.assertEqual((self.git("status", "--porcelain"), self.git("branch", "--show-current")), ("", ""), word)
        self.do("start", OLD)
        self.assertIn("return 2", self.f.read_text())
        self.assertEqual(len(self.git("log", "--format=%H").split()), 1)

    def test_unknown_bug(self):
        self.assertIn("There is no bug b9", self.do("start", "b9"))


class CheckTest(BugCase):
    """The fake test runner decides by what is in the folder: broken returns 2, fixed returns 1, the learner's has no vLLM."""

    def play(self, broken=("test_mine",), fixed=(), mine=(), hidden=(), also=(), why="assert 2 == 1"):
        self.ran = []

        def fake(test_file, tests, stop_early=False, tests_root=None, limit=120):
            f = Path(tests_root) / "vllm/f.py"
            where = "mine" if not f.exists() else "broken" if "return 2" in f.read_text() else "fixed"
            kind = "hidden" if "hidden" in tests[0] else "also" if "test_a" in tests[0] else where
            for t in tests:
                self.assertTrue(kind == "also" or (Path(tests_root) / t.split("::")[0]).exists(), t)
            self.ran.append(kind)
            bad = {"broken": broken, "fixed": fixed, "mine": mine, "hidden": hidden, "also": also}[kind]
            return lab.Result(passed=1, failed={t: why for t in bad})

        with mock.patch.object(lab, "run_tests", fake):
            return self.do("check", OLD)

    def setUp(self):
        super().setUp()
        self.do("start", OLD)
        self.mine(OLD).write_text(MY_TEST)

    def passed(self):
        return OLD in lab.load_progress()["passed"]

    def test_all_good(self):
        out = self.play()
        self.assertTrue(self.passed(), out)
        self.assertEqual(sorted(self.ran), ["also", "broken", "fixed", "hidden", "mine"])

    def test_no_test_written_yet(self):
        self.mine(OLD).write_text('"""Nothing"""\n# def test_x\n')
        self.assertIn("no test", self.play())
        self.assertEqual(self.ran, [])

    def test_a_test_that_python_cannot_read(self):
        self.mine(OLD).write_text("def test_x(:\n")
        self.assertIn("line 1", self.play())

    def test_tests_in_a_class_count(self):
        self.mine(OLD).write_text("class TestMine:\n    def helper(self):\n        pass\n\n    def test_inside(self):\n        pass\n")
        self.assertEqual(bugs.my_tests(OLD), ["TestMine::test_inside"])
        self.play(broken=("test_inside",))
        self.assertTrue(self.passed())

    def test_async_tests_are_explained(self):
        self.mine(OLD).write_text("async def test_a():\n    pass\n")
        self.assertIn("without async", self.play())

    def test_a_skipped_test_is_called_skipped(self):
        out = self.play(broken=("test_mine",), fixed=("test_mine",), why="skipped: later")
        self.assertIn("was skipped", out)
        self.assertNotIn("another reason", out)

    def test_a_deleted_test_file(self):
        self.mine(OLD).unlink()
        self.assertIn("is gone", self.play())

    def test_a_test_that_does_not_see_the_bug(self):
        self.assertIn("passes even though the bug is there", self.play(broken=()))
        self.assertFalse(self.passed())

    def test_a_test_that_fails_for_another_reason(self):
        out = self.play(fixed=("test_mine",), why="NameError: name 'pol' is not defined")
        self.assertIn("also fails when the bug is fixed", out)
        self.assertIn("NameError", out)
        self.assertFalse(self.passed())

    def test_bug_not_fixed_yet(self):
        self.assertIn("Your test is good", self.play(mine=("test_mine",)))
        self.assertFalse(self.passed())

    def test_fix_is_not_complete(self):
        self.assertIn("your fix is not complete", self.play(hidden=("test_hidden",)))
        self.assertFalse(self.passed())

    def test_fix_breaks_something_else(self):
        out = self.play(also=("test_a",))
        self.assertIn("breaks something else", out)
        self.assertIn("test_a", out)
        self.assertFalse(self.passed())

    def test_failing_later_takes_the_pass_away(self):
        self.play()
        self.play(hidden=("test_hidden",))
        self.assertFalse(self.passed())

    def test_needs_the_right_branch(self):
        self.git("commit", "-qam", "mine")
        self.git("switch", "-q", "--detach", "v1")
        self.assertIn("start b1", self.play())

    def test_leaves_nothing_behind(self):
        self.play()
        self.assertEqual(sorted(p.name for p in self.work.iterdir()), ["course", "pristine", "progress.json", "vllm"])


class HelpTest(BugCase):
    def test_answers_wait_until_you_pass(self):
        self.do("start", OLD)
        for command in ("diff", "solution"):
            self.assertIn("not passed", self.do(command, OLD))
        lab.save_progress({"passed": [OLD], "hints": {}})
        out = self.do("solution", OLD)
        self.assertIn("+        return 1", out)
        self.assertIn("/pull/7", out)

    def test_anyway(self):
        self.assertIn("+        return 1", self.do("solution", OLD, True))

    def test_diff_shows_both_changes_and_leaves_out_the_test(self):
        self.do("start", OLD)
        self.f.write_text(self.source.replace("return 1", "return 0 + 1"))
        self.mine(OLD).write_text(MY_TEST)
        out = self.do("diff", OLD, True)
        self.assertIn("+        return 0 + 1", out)
        self.assertIn("+        return 1\n", out)
        self.assertNotIn("test_mine", out)

    def test_hints(self):
        self.assertIn("Hint 1 of 2: one", self.do("hint", OLD))
        self.assertIn("Hint 2 of 2: two", self.do("hint", OLD))
        self.assertIn("no more hints", self.do("hint", OLD))


class MainTest(BugCase):
    def test_the_tool_sends_bug_numbers_here(self):
        (lab.WORK / "installed").write_text("v1")
        with mock.patch.object(lab, "load_track", return_value=self.track), mock.patch.dict(bugs.COMMANDS, {"start": (seen := mock.Mock())}):
            lab.main(["start", "b1"])
        seen.assert_called_once_with(self.track, "b1")

    def test_status_lists_bugs(self):
        self.do("start", OLD)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            lab.status(self.track)
            bugs.status(self.track)
        self.assertRegex(out.getvalue(), r"Bug b1 +started")
        self.assertRegex(out.getvalue(), r"Bug b4 +not started")


class RealBugsTest(RepoCase):
    """The real file, without vLLM."""

    def test_every_bug_is_complete(self):
        track = lab.load_track()
        for name, b in bugs.load_bugs().items():
            self.assertEqual(len(b["hints"]), 3, name)
            self.assertTrue(b.get("edits") or b.get("in_release"), name)
            self.assertTrue(b["answer"], name)
            self.assertLessEqual({*b["also"]}, {*track["stages"]}, name)
            subprocess.run(["python", "-m", "py_compile", bugs.BUGS / f"test_{name}_start.py"], check=True)
            for t in b["hidden"]:
                self.assertTrue(not t.startswith("bugs/") or (lab.HERE / t).exists(), t)


if __name__ == "__main__":
    import unittest
    unittest.main()

import contextlib
import io
import os
import subprocess
import sys
import unittest
from unittest import mock

from helpers import RepoCase, WorkCase, lab

XML = '''<testsuites><testsuite tests="4">
<testcase name="test_prefill[sha256]"/><testcase name="test_decode"/>
<testcase name="test_evict[a]"/>
<testcase name="test_evict[b]"><failure message="assert 1 == 2">long text</failure></testcase>
</testsuite></testsuites>'''
CRASH = '<testsuites><testsuite><testcase name="tests.v1.core.x"><error message="ImportError: no">t</error></testcase></testsuite></testsuites>'


class JunitTest(unittest.TestCase):
    def test_reads_counts_and_names(self):
        r = lab.parse_junit(XML)
        self.assertEqual((r.passed, list(r.failed)), (2, ["test_evict"]))
        self.assertIn("assert 1 == 2", r.failed["test_evict"])

    def test_an_import_crash_is_a_failure(self):
        self.assertEqual(lab.parse_junit(CRASH).passed, 0)
        self.assertTrue(lab.parse_junit(CRASH).failed)

    def test_no_tests_collected_is_not_a_pass(self):
        with self.assertRaisesRegex(SystemExit, "no tests ran"):
            lab.parse_junit("<testsuites><testsuite tests='0'/></testsuites>")


SYNTAX = """<testsuites><testsuite><testcase name="t"><error message="collection failure">  File "block_pool.py", line 9
E       x = = 1
E   SyntaxError: invalid syntax</error></testcase></testsuite></testsuites>"""


class SyntaxErrorTest(unittest.TestCase):
    def test_shows_the_real_reason(self):
        self.assertIn("SyntaxError: invalid syntax", lab.parse_junit(SYNTAX).failed["t"])


class CheckTest(RepoCase):
    def test_check_before_start_does_not_congratulate(self):
        with mock.patch.object(lab, "run_tests", return_value=lab.Result(passed=9)):
            with self.assertRaisesRegex(SystemExit, "start 4"):
                lab.check(self.track, "4")


class SkippedTest(unittest.TestCase):
    def test_a_skipped_test_is_not_a_pass(self):
        r = lab.parse_junit('<testsuites><testsuite><testcase name="t"><skipped message="no gpu"/></testcase></testsuite></testsuites>')
        self.assertEqual(r.passed, 0)
        self.assertIn("skipped", r.failed["t"])


class HelpTest(RepoCase):
    """hint, diff, solution and status."""

    def out(self, fn, *a):
        with contextlib.redirect_stdout(io.StringIO()) as o:
            fn(self.track, *a)
        return o.getvalue()

    def solve(self):
        self.out(lab.start, "4")
        self.f.write_text(self.source.replace("return 1", "return 0 + 1"))
        with mock.patch.object(lab, "run_tests", return_value=lab.Result(passed=1)):
            self.out(lab.check, "4")

    def test_hints_come_one_at_a_time(self):
        self.assertIn("Hint 1 of 2: first", self.out(lab.hint, "4"))
        self.assertIn("Hint 2 of 2: second", self.out(lab.hint, "4"))
        self.assertIn("no more hints", self.out(lab.hint, "4"))

    def test_answers_stay_hidden_until_the_stage_passes(self):
        self.out(lab.start, "4")
        for command in (lab.diff, lab.solution):
            with self.assertRaisesRegex(SystemExit, "--anyway"):
                command(self.track, "4")
        self.assertIn("return 1", self.out(lab.solution, "4", True))

    def test_diff_shows_both_versions_after_passing(self):
        self.solve()
        text = self.out(lab.diff, "4")
        self.assertIn("-        return 1", text)
        self.assertIn("+        return 0 + 1", text)

    def test_diff_on_a_broken_or_renamed_function_says_so(self):
        self.out(lab.start, "4")
        for text, words in (("class P:\n    def a(:\n", "line 2"), (self.source.replace("def a", "def b"), "P.a is not in")):
            self.f.write_text(text)
            with self.assertRaisesRegex(SystemExit, words):
                self.out(lab.diff, "4", True)

    def test_a_file_that_does_not_load_takes_the_pass_away(self):
        self.solve()
        with mock.patch.object(lab, "run_tests", side_effect=SystemExit("could not load")), self.assertRaises(SystemExit):
            self.out(lab.check, "4")
        self.assertNotIn("passed", self.out(lab.status))

    def test_status(self):
        self.assertIn("not started", self.out(lab.status))
        self.out(lab.start, "4")
        self.assertIn("started", self.out(lab.status))
        self.assertNotIn("not started", self.out(lab.status))
        self.solve()
        self.assertIn("passed", self.out(lab.status))

    def test_a_later_failure_takes_the_pass_away(self):
        self.solve()
        with mock.patch.object(lab, "run_tests", return_value=lab.Result(failed={"t": "no"})), self.assertRaises(SystemExit):
            self.out(lab.check, "4")
        self.assertNotIn("passed", self.out(lab.status))


class RunTest(WorkCase):
    def test_a_loop_that_eats_memory_is_stopped(self):
        hungry = self.work / "hungry.py"               # stands in for pytest: reserves far more than the limit
        hungry.write_text("x = bytearray(20 * 10**9)\n")
        p = subprocess.run([sys.executable, str(hungry)], capture_output=True, text=True, preexec_fn=lab.limit_memory)
        self.assertIn("MemoryError", p.stderr)

    def test_a_file_that_does_not_load_shows_only_the_reason(self):
        out = "../a.py:3: in <module>\n    from b import c\n" * 30 + 'E     File "pool.py", line 825\nE       x +=\nE   SyntaxError: invalid syntax\n'
        with mock.patch("subprocess.run", return_value=subprocess.CompletedProcess([], 4, out, "")):
            with self.assertRaises(SystemExit) as e:
                lab.run_tests("t.py", ["test_a"])
        self.assertIn("SyntaxError: invalid syntax", str(e.exception))
        self.assertIn("line 825", str(e.exception))
        self.assertNotIn("in <module>", str(e.exception))

    def test_code_that_never_ends_is_reported(self):
        with mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired("pytest", 1)):
            r = lab.run_tests("t.py", ["test_a"])
        self.assertEqual(r.passed, 0)
        self.assertIn("never ends", r.failed["test_a"])


class ScratchTest(WorkCase):
    def test_folders_of_dead_runs_are_removed_and_others_stay(self):
        dead = subprocess.Popen(["true"])
        dead.wait()
        for name in (f"scratch-{dead.pid}-x", f"scratch-{os.getppid()}-x", "tmp-notes"):
            (self.work / name).mkdir()
        with lab.scratch_folder() as d:
            self.assertTrue(d.is_dir())
            left = {p.name for p in self.work.iterdir()} - {d.name}
        self.assertEqual(left, {f"scratch-{os.getppid()}-x", "tmp-notes"})
        self.assertFalse(d.exists())


if __name__ == "__main__":
    unittest.main()

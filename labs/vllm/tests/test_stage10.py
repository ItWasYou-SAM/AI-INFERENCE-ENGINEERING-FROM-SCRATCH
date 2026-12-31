import contextlib
import io
import unittest
from unittest import mock

from helpers import RepoCase, lab

SRC = "import os\n\n\ndef a():\n    return 1\n\n\ndef middle():\n    return 0\n\n\ndef b():\n    return 2\n"


class CombineTest(RepoCase):
    source = SRC
    track = {"vllm": {"tag": "v1"}, "stages": {
        "2": {"title": "A", "files": {"vllm/f.py": ["a"]}, "hints": ["h"], "test_file": "t.py", "tests": ["test_a"]},
        "3": {"title": "B", "files": {"vllm/f.py": ["b"]}, "hints": ["h"], "test_file": "u.py", "tests": ["test_b"]},
        "10": {"title": "Together", "files": {}, "hints": ["h"], "combine": True}}}

    def quiet(self, fn, *a):
        with contextlib.redirect_stdout(io.StringIO()) as o:
            fn(self.track, *a)
        return o.getvalue()

    def solve(self, stage, old, new, commit=True):
        self.quiet(lab.start, stage)
        self.f.write_text(self.f.read_text().replace(old, new))
        with mock.patch.object(lab, "run_tests", return_value=lab.Result(passed=1)):
            self.quiet(lab.check, stage)
        if commit:
            self.git("commit", "-qam", f"stage {stage} done")

    def solve_both(self):
        self.solve("2", 'raise NotImplementedError("Stage 2: write a")', "return my_helper()")
        self.f.write_text(self.f.read_text().replace("import os\n", "import os\n\n\ndef my_helper():\n    return 10\n"))
        self.git("commit", "-qam", "helper")
        self.solve("3", 'raise NotImplementedError("Stage 3: write b")', "return 20")

    def test_passed_stages_come_together_with_their_helpers(self):
        self.solve_both()
        out = self.quiet(lab.start, "10")
        text = self.f.read_text()
        for part in ("def my_helper", "return my_helper()", "return 20"):
            self.assertIn(part, text)
        self.assertNotIn("NotImplementedError", text)
        self.assertEqual(self.git("branch", "--show-current"), "stage-10")
        self.assertIn("2, 3", out)

    def test_unfinished_stages_keep_vllms_code_and_are_named(self):
        self.solve("3", 'raise NotImplementedError("Stage 3: write b")', "return 20")
        out = self.quiet(lab.start, "10")
        self.assertIn("return 1\n", self.f.read_text())
        self.assertRegex(out, r"vLLM's own code.*2")

    def test_running_it_again_adds_newer_work_and_keeps_edits(self):
        self.solve_both()
        self.quiet(lab.start, "10")
        self.f.write_text(self.f.read_text().replace("return 0", "return 'mine'"))
        self.git("commit", "-qam", "own change")
        self.git("switch", "-q", "stage-3")
        self.f.write_text(self.f.read_text().replace("return 20", "return 21"))
        self.git("commit", "-qam", "better")
        self.quiet(lab.start, "10")
        self.assertIn("return 21", self.f.read_text())
        self.assertIn("return 'mine'", self.f.read_text())

    def test_conflicts_are_undone_and_explained(self):
        self.solve_both()
        self.git("switch", "-q", "stage-3")
        self.f.write_text(self.f.read_text().replace("import os\n", "import os\n\n\ndef other():\n    return 3\n"))
        self.git("commit", "-qam", "touches the same place")
        with self.assertRaisesRegex(SystemExit, "same place"):
            self.quiet(lab.start, "10")
        self.assertEqual(self.git("status", "--porcelain"), "")
        self.assertEqual(self.git("branch", "--show-current"), "stage-3")        # exactly where the learner was
        self.assertEqual(self.git("branch", "--list", "stage-10"), "")

    def test_a_conflict_keeps_an_earlier_stage_10_as_it_was(self):
        self.solve_both()
        self.quiet(lab.start, "10")
        before = self.git("rev-parse", "stage-10")
        self.f.write_text(self.f.read_text().replace("return 20", "return 'edited here'"))
        self.git("commit", "-qam", "mine")
        mine = self.git("rev-parse", "stage-10")
        self.git("switch", "-q", "stage-3")
        self.f.write_text(self.f.read_text().replace("return 20", "return 'edited there'"))
        self.git("commit", "-qam", "theirs")
        with self.assertRaisesRegex(SystemExit, "same place"):
            self.quiet(lab.start, "10")
        self.assertEqual(self.git("rev-parse", "stage-10"), mine)
        self.assertNotEqual(before, mine)

    def test_other_git_problems_show_gits_own_words(self):
        self.solve_both()
        real = lab.subprocess.run

        def broken(cmd, **kw):
            if "merge" in cmd and "--abort" not in cmd:
                return lab.subprocess.CompletedProcess(cmd, 128, "", "fatal: something odd")
            return real(cmd, **kw)
        with mock.patch.object(lab.subprocess, "run", broken), self.assertRaisesRegex(SystemExit, "something odd"):
            self.quiet(lab.start, "10")

    def test_git_settings_of_the_learner_do_not_matter(self):
        self.solve_both()
        self.git("config", "merge.ff", "only")
        self.quiet(lab.start, "10")
        self.assertIn("return 20", self.f.read_text())

    def test_a_passed_stage_that_is_blank_again_is_named(self):
        self.solve("2", 'raise NotImplementedError("Stage 2: write a")', "return 10", commit=False)
        self.git("restore", ".")
        with self.assertRaisesRegex(SystemExit, "Stage 2.*not committed"):
            self.quiet(lab.start, "10")

    def test_newer_work_on_a_merged_stage_does_not_drop_its_tests(self):
        self.solve_both()
        self.quiet(lab.start, "10")
        self.git("branch", "stage-2-old")
        self.git("switch", "-q", "stage-3")
        self.git("commit", "-q", "--allow-empty", "-m", "newer")
        self.git("switch", "-q", "stage-10")
        with mock.patch.object(lab, "run_tests", return_value=lab.Result(passed=2)) as run:
            out = self.quiet(lab.check, "10")
        self.assertEqual(sorted(run.call_args.args[1]), ["t.py::test_a", "u.py::test_b"])
        self.assertRegex(out, "stage 3 has newer work")

    def test_check_without_merged_stages_is_not_a_pass(self):
        self.git("switch", "-q", "-c", "stage-10")
        with self.assertRaisesRegex(SystemExit, "start 10"):
            self.quiet(lab.check, "10")

    def test_refuses_unsaved_work(self):
        self.solve_both()
        self.f.write_text("unsaved")
        with self.assertRaisesRegex(SystemExit, "commit"):
            self.quiet(lab.start, "10")
        self.assertEqual(self.f.read_text(), "unsaved")

    def test_nothing_passed_yet(self):
        with self.assertRaisesRegex(SystemExit, "not passed any stage"):
            self.quiet(lab.start, "10")

    def test_check_runs_the_tests_of_the_merged_stages(self):
        self.solve_both()
        self.quiet(lab.start, "10")
        with mock.patch.object(lab, "run_tests", return_value=lab.Result(passed=2)) as run:
            self.quiet(lab.check, "10")
        self.assertEqual(sorted(run.call_args.args[1]), ["t.py::test_a", "u.py::test_b"])

    def test_commands_without_a_meaning_here_say_so(self):
        for command in (lab.diff, lab.solution):
            with self.assertRaisesRegex(SystemExit, "stage 10"):
                self.quiet(command, "10")


if __name__ == "__main__":
    unittest.main()

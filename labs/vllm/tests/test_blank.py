import ast
import unittest

from helpers import RepoCase, lab
from blank import blank, blank_block, block_source, function_source, marked, put_block, replace_in

SRC = '''class P:
    @wraps
    def a(self, n: int) -> int:
        """Doc."""
        x = go(n)
        return x

    # a comment that must survive
    def b(self):
        go(1)
'''


class BlankTest(unittest.TestCase):
    def test_keeps_signature_decorator_and_docstring(self):
        out = blank(SRC, ["P.a"], "4")
        self.assertIn('    @wraps\n    def a(self, n: int) -> int:\n        """Doc."""\n'
                      '        raise NotImplementedError("Stage 4: write P.a")\n', out)
        self.assertNotIn("x = go(n)", out)

    def test_leaves_the_rest_alone(self):
        out = blank(SRC, ["P.a"], "4")
        self.assertIn("    # a comment that must survive\n    def b(self):\n        go(1)\n", out)

    def test_blanking_all_still_parses(self):
        ast.parse(blank(SRC, ["P.a", "P.b"], "4"))

    def test_missing_name_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "P.zzz"):
            blank(SRC, ["P.zzz"], "4")

    def test_module_level_functions(self):
        self.assertIn('    raise NotImplementedError("Stage 2: write f")', blank("def f(x):\n    return x\n", ["f"], "2"))

    def test_decorated_inner_function_is_blanked_whole(self):
        out = blank("def f():\n    @deco\n    def g():\n        pass\n    return g\n", ["f"], "2")
        self.assertEqual(out, 'def f():\n    raise NotImplementedError("Stage 2: write f")\n')

    def test_one_line_functions_are_refused(self):
        with self.assertRaisesRegex(ValueError, "one line"):
            blank("def f(x): return x\n", ["f"], "2")

    def test_function_source(self):
        self.assertEqual(function_source(SRC, "P.b"), "    def b(self):\n        go(1)\n")
        self.assertTrue(function_source(SRC, "P.a").startswith("    @wraps\n"))

    def test_replace_in_only_touches_that_function(self):
        src = SRC.replace("x = go(n)", "x = go(1)")
        out = replace_in(src, "P.b", "go(1)", "go(2)")
        self.assertIn("x = go(1)", out)
        self.assertIn("        go(2)", out)

    def test_replace_in_needs_exactly_one_match(self):
        with self.assertRaises(ValueError):
            replace_in(SRC, "P.b", "nope", "x")


LOOP = """class S:
    def go(self):
        for r in self.running:
            n = (
                r.total - r.done
            )
            n = min(n, budget)
            keep(n)

    def other(self):
            n = (
                1
            )
"""
BLOCK = {"within": "S.go", "name": "how many", "task": "Set n.", "first": "            n = (", "last": "            n = min(n, budget)"}


class BlockTest(unittest.TestCase):
    def test_block_is_replaced_by_marked_space(self):
        out = blank_block(LOOP, BLOCK, "8")
        self.assertIn("""        for r in self.running:
            # >>> stage 8, how many: start of your code
            # Set n.
            raise NotImplementedError("Stage 8: write 'how many'")
            # <<< stage 8, how many: end of your code
            keep(n)
""", out)
        self.assertNotIn("min(n, budget)", out)
        self.assertIn("                1\n", out)              # the look-alike in the other function is untouched
        ast.parse(out)

    def test_source_of_the_block(self):
        self.assertEqual(block_source(LOOP, BLOCK), "n = (\n    r.total - r.done\n)\nn = min(n, budget)\n")

    def test_what_the_learner_wrote_comes_back(self):
        out = blank_block(LOOP, BLOCK, "8").replace("raise NotImplementedError(\"Stage 8: write 'how many'\")", "n = 5")
        self.assertEqual(marked(out, BLOCK, "8"), "# Set n.\nn = 5\n")

    def test_missing_markers_are_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "comment lines"):
            marked(LOOP, BLOCK, "8")

    def test_put_block_indents(self):
        self.assertEqual(put_block(LOOP, BLOCK, block_source(LOOP, BLOCK)), LOOP)

    def test_a_block_that_moved_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "how many"):
            blank_block(LOOP, {**BLOCK, "first": "nope"}, "8")


class StartTest(RepoCase):
    source = SRC

    def test_start_blanks_the_code_on_its_own_branch(self):
        lab.start(self.track, "4")
        self.assertIn("Stage 4: write P.a", self.f.read_text())
        self.assertEqual(self.git("branch", "--show-current"), "stage-4")
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_start_refuses_uncommitted_edits(self):
        self.f.write_text("my work")
        with self.assertRaisesRegex(SystemExit, "commit"):
            lab.start(self.track, "4")
        self.assertEqual(self.f.read_text(), "my work")

    def test_start_again_keeps_earlier_work(self):
        lab.start(self.track, "4")
        self.f.write_text("my answer")
        self.git("commit", "-qam", "answer")
        self.git("checkout", "-q", "--detach", "v1")
        lab.start(self.track, "4")
        self.assertEqual(self.f.read_text(), "my answer")

    def test_commits_made_before_start_stay_on_a_branch(self):
        self.f.write_text("early work")
        self.git("commit", "-qam", "early")
        early = self.git("rev-parse", "HEAD")
        lab.start(self.track, "4")
        self.assertIn("my-work", self.git("branch", "--contains", early))

    def test_a_failed_start_leaves_no_half_made_stage(self):
        track = {**self.track, "stages": {"4": {**self.track["stages"]["4"], "files": {"vllm/f.py": ["P.gone"]}}}}
        with self.assertRaises(ValueError):
            lab.start(track, "4")
        self.assertEqual(self.git("branch", "--list", "stage-4"), "")

    def test_signed_commits_setting_does_not_break_start(self):
        self.git("config", "commit.gpgsign", "true")
        self.git("config", "gpg.program", "/bin/false")
        lab.start(self.track, "4")
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_unknown_stage_is_a_clear_error(self):
        with self.assertRaisesRegex(SystemExit, "no stage 99"):
            lab.start(self.track, "99")


if __name__ == "__main__":
    unittest.main()

import collections
import unittest
import urllib.error
from unittest import mock

from helpers import RepoCase, WorkCase, lab

ASSETS = [{"name": f"vllm-9.9+{v}-cp311-abi3-manylinux_2_39_{m}.whl", "browser_download_url": f"https://x/{v}-{m}"}
          for v in ("xpu", "cpu") for m in ("x86_64", "aarch64")]
Usage = collections.namedtuple("Usage", "total used free")


class WheelTest(unittest.TestCase):
    def test_picks_cpu_wheel_for_machine(self):
        self.assertEqual(lab.cpu_wheel_url(ASSETS, "x86_64"), "https://x/cpu-x86_64")

    def test_unknown_machine_is_a_clear_error(self):
        with self.assertRaisesRegex(SystemExit, "riscv64"):
            lab.cpu_wheel_url(ASSETS, "riscv64")


class EnvTest(unittest.TestCase):
    def test_vllm_runs_are_private_and_may_cache_compiled_files(self):
        self.assertEqual(lab.ENV["VLLM_NO_USAGE_STATS"], "1")
        # assertFalse, not assertNotIn: a failure must not print the whole environment, which can hold secrets
        self.assertFalse("PYTHONDONTWRITEBYTECODE" in lab.ENV)


class DiskTest(WorkCase):
    def test_refuses_when_disk_is_low(self):
        with mock.patch("shutil.disk_usage", return_value=Usage(100e9, 98e9, 2e9)):
            with self.assertRaisesRegex(SystemExit, "6 GB"):
                lab.check_disk()

    def test_space_already_used_by_setup_counts(self):
        (self.work / "big").write_bytes(b"")
        with mock.patch("shutil.disk_usage", return_value=Usage(100e9, 96e9, 4e9)), \
                mock.patch.object(lab, "size_gb", return_value=3.4):
            lab.check_disk()

    def test_allows_enough_disk(self):
        with mock.patch("shutil.disk_usage", return_value=Usage(100e9, 90e9, 10e9)):
            lab.check_disk()


class CloneTest(WorkCase):
    track = {"vllm": {"repo": "o/r", "tag": "v1"}}

    def fake_clone(self, cmd, **kw):
        self.commands.append(cmd)
        dest = self.work / "vllm.partial"
        self.assertFalse(dest.exists(), "old leftovers must be gone before cloning")
        (dest / ".git").mkdir(parents=True)
        (dest / ".git" / "HEAD").write_text("ref")

    def ensure(self):
        self.commands = []
        with mock.patch.object(lab, "run", self.fake_clone):
            lab.ensure_clone(self.track)

    def test_leftovers_of_a_broken_download_are_replaced(self):
        (self.work / "vllm.partial" / ".git").mkdir(parents=True)
        self.ensure()
        self.assertIn("clone", self.commands[0])
        self.assertTrue((lab.CLONE / ".git" / "HEAD").exists())
        self.assertFalse((self.work / "vllm.partial").exists())

    def test_a_finished_clone_is_kept(self):
        (lab.CLONE / ".git").mkdir(parents=True)
        (lab.CLONE / ".git" / "HEAD").write_text("ref")
        (lab.CLONE / "my_work.py").write_text("mine")
        self.ensure()
        self.assertEqual(self.commands, [])
        self.assertEqual((lab.CLONE / "my_work.py").read_text(), "mine")


class DamagedCloneTest(WorkCase):
    def test_a_damaged_clone_is_not_deleted(self):
        lab.CLONE.mkdir()
        (lab.CLONE / "my_work.py").write_text("mine")
        with mock.patch.object(lab, "run"), self.assertRaisesRegex(SystemExit, "damaged"):
            lab.ensure_clone(CloneTest.track)
        self.assertEqual((lab.CLONE / "my_work.py").read_text(), "mine")


class NewReleaseTest(RepoCase):
    def test_an_older_setup_is_not_mixed_with_a_new_release(self):
        (self.work / "installed").write_text("v0")
        with self.assertRaisesRegex(SystemExit, "v0"):
            lab.check_release(self.track)

    def test_same_release_is_fine(self):
        (self.work / "installed").write_text("v1")
        lab.check_release(self.track)


class FriendlyErrorsTest(WorkCase):
    def test_offline(self):
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("no route")):
            with self.assertRaisesRegex(SystemExit, "internet"):
                lab.download("https://example.invalid/")

    def test_commands_before_setup(self):
        for command in ("start", "check", "watch", "hint", "diff", "solution"):
            with self.assertRaisesRegex(SystemExit, "lab.py setup"):
                lab.main([command, "4"])
        with self.assertRaisesRegex(SystemExit, "lab.py setup"):
            lab.main(["status"])


class PristineTest(RepoCase):
    def test_half_extracted_tests_are_replaced(self):
        partial = self.work / "pristine.partial"
        partial.mkdir()
        (partial / "pyproject.toml").write_text("")
        lab.ensure_pristine(self.track)
        self.assertEqual((lab.PRISTINE / "tests" / "t.py").read_text(), "old test\n")
        self.assertFalse(partial.exists())

    def test_an_interrupted_copy_is_not_accepted(self):
        real = lab.run
        def interrupted(cmd, **kw):
            if cmd[0] == "tar":
                raise KeyboardInterrupt
            return real(cmd, **kw)
        with mock.patch.object(lab, "run", interrupted), self.assertRaises(KeyboardInterrupt):
            lab.ensure_pristine(self.track)
        self.assertFalse(lab.PRISTINE.exists())


if __name__ == "__main__":
    unittest.main()

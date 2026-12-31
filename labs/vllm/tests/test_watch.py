import json
import os
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

from helpers import RepoCase, WorkCase, lab

STEP = {"state": {}}


def fake_record(stage, files):
    """Stands in for running vLLM: a file that says 'bad' gives an error."""
    bad = any("bad" in p.read_text() for p in files.values())
    return {"steps": [] if bad else [STEP], "error": "SyntaxError: no (line 1)" if bad else None}


class WatchTest(WorkCase):
    def setUp(self):
        super().setUp()
        self.file = self.work / "block_pool.py"
        self.file.write_text("good")
        self.other = self.work / "other.py"
        self.other.write_text("good")
        p = mock.patch.object(lab, "record", fake_record)
        p.start()
        self.addCleanup(p.stop)
        self.server = lab.make_server("4", "T", {"a.py": self.file, "b.py": self.other}, {"steps": [STEP], "error": None}, 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def get(self, path):
        return urllib.request.urlopen(f"http://127.0.0.1:{self.server.server_address[1]}{path}", timeout=5).read()

    def trace(self):
        return json.loads(self.get("/trace.json"))

    def save_and_wait(self, text):
        before = self.trace()["version"]
        self.file.write_text(text)
        os.utime(self.file, (time.time() + before, time.time() + before))     # a new time even on coarse clocks
        for _ in range(60):
            if (now := self.trace())["version"] > before:
                return now
            time.sleep(0.05)
        self.fail("the page never saw the save")

    def test_first_answer_is_ready(self):
        t = self.trace()
        self.assertEqual((t["first_difference"], t["mine"]["error"], t["title"], t["stage"]),
                         (None, None, "T", "4"))

    def test_error_then_good_save_recovers(self):
        bad = self.save_and_wait("bad")
        self.assertIn("SyntaxError", bad["mine"]["error"])
        self.assertEqual(bad["first_difference"], 0)
        good = self.save_and_wait("good again")
        self.assertIsNone(good["mine"]["error"])
        self.assertIsNone(good["first_difference"])

    def test_an_editor_that_replaces_the_file_is_fine(self):
        self.file.unlink()
        time.sleep(0.5)
        self.assertIn("SyntaxError", self.save_and_wait("bad")["mine"]["error"])

    def test_only_listens_on_this_machine(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_serves_the_page_and_the_course_colours(self):
        self.assertIn(b"<!DOCTYPE html>", self.get("/"))
        css = self.get("/theme.css").decode()
        self.assertIn("--paper:", css)
        self.assertNotIn("@theme", css)

    def test_other_websites_cannot_read_it(self):
        port = self.server.server_address[1]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/trace.json", headers={"Host": "evil.example"})
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(e.exception.code, 403)
        e.exception.close()

    def test_other_paths_are_not_served(self):
        for path in ("/../lab.py", "/lab.py", "/.work/vllm"):
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.get(path)
            self.assertEqual(e.exception.code, 404)
            e.exception.close()


class BrokenAtStartTest(RepoCase):
    """The learner's file is already broken when `watch` starts. A stand-in vLLM is enough to test the start-up."""

    track = {**RepoCase.track, "stages": {"4": {**RepoCase.track["stages"]["4"], "files": {"vllm/v1/core/block_pool.py": ["f"]}}}}

    def setUp(self):
        super().setUp()
        self.git("checkout", "-q", "-b", "stage-4")
        core = lab.CLONE / "vllm" / "v1" / "core"
        core.mkdir(parents=True)
        self.pool = core / "block_pool.py"
        self.pool.write_text("GOOD = 1\n")
        for other in ("v1/request.py", "sampling_params.py"):          # the recorder loads these too
            (lab.CLONE / "vllm" / other).write_text("")
        self.git("add", ".")
        self.git("commit", "-qm", "pool")
        self.git("tag", "-f", "v1")
        env = {**lab.ENV, "PYTHONPATH": str(lab.CLONE)}
        self.recorder = lab.Recorder()
        self.addCleanup(self.recorder.close)
        for name, value in {"PY": sys.executable, "ENV": env, "RECORDER": self.recorder,
                            "edited_files": lambda track: ["vllm/v1/core/block_pool.py"]}.items():
            p = mock.patch.object(lab, name, value)
            p.start()
            self.addCleanup(p.stop)
        load = mock.patch.object(lab, "load_track", return_value=self.track)
        load.start()
        self.addCleanup(load.stop)

    def test_recorder_starts_although_the_learners_file_is_broken(self):
        self.pool.write_text("def (:\n")
        self.assertIn("SyntaxError", lab.record("4", {"vllm/v1/core/block_pool.py": self.pool})["error"])

    def test_watch_says_so_when_vllm_itself_cannot_run(self):
        with self.assertRaisesRegex(SystemExit, "vLLM's own code"):       # the stand-in has no BlockPool
            lab.watch(self.track, "4")


if __name__ == "__main__":
    unittest.main()

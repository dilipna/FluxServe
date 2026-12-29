"""Negative controls for the published release observations."""
import unittest
from unittest.mock import patch

import verify_release as release


class TestRelease(unittest.TestCase):
    def corrupt(self, name, change, check):
        load = release.load
        data = load(name)
        change(data)
        with patch.object(release, "load", lambda key: data if key == name else load(key)):
            with self.assertRaises(ValueError):
                check()

    def test_reject_power_change(self):
        self.corrupt("conditions-matched", lambda r: r["ac_samples"].append(0),
                     release.check_conditions)

    def test_reject_competing_compute(self):
        self.corrupt("conditions-matched", lambda r: r["cursor"].append([1, 8, 0, 0]),
                     release.check_conditions)

    def test_reject_missing_finish(self):
        self.corrupt("worker-torch", lambda r: r["events"].pop(), release.check_streams)

    def test_reject_extra_finish(self):
        self.corrupt("worker-torch", lambda r: r["events"].append(r["events"][-1]),
                     release.check_streams)

    def test_reject_modified_output(self):
        def change(data):
            answers = data["runs"][0]["workloads"]["4xshort"]["tokens"]
            next(iter(answers.values()))[0] += 1
        self.corrupt("e2e_speed", change, release.check_workers)

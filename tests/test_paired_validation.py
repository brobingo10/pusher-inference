"""Regression tests for paired scoring, control geometry and stale results."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from validation.common import bind, inputs, read, sha
from validation.export import displacement
from validation.generate import controls
from validation.statistics import by_parent, compare, paired_difference, summary


class PairedValidationTests(unittest.TestCase):
    def test_periodic_displacement_respects_column_lattice(self):
        p = dict(fractional_coordinates=[[.99, .01, .5]],
                 lattice_columns_angstrom=[[2., 1., 0.], [0., 3., 0.], [0., 0., 4.]])
        draw = dict(parent=p, geometry=dict(fractional_coordinates=[[.01, .98, .5]]))
        np.testing.assert_allclose(displacement(draw), [[.01, -.09, 0.]], atol=1.e-15)

    def test_projection_controls(self):
        # A two-atom, equal-mass cell with one internal x mode.
        q = torch.tensor([1., 0., 0., -1., 0., 0.])[:, None] / np.sqrt(2.)
        x = torch.tensor([[.02, .07, 0.], [-.02, -.07, 0.]])
        ctx = SimpleNamespace(site_counts=[2], mode_factors=[(torch.ones(6), q)],
                              centered=lambda v: v - v.mean(0))
        out = controls(ctx, x, dict(radius_scale_angstrom=.10, orthogonal_decay=2.))
        torch.testing.assert_close(out["source"], x)
        torch.testing.assert_close(out["projected"][:, 0], x[:, 0])
        torch.testing.assert_close(out["projected"][:, 1], torch.zeros(2))
        torch.testing.assert_close(out["fixed"][:, 0], torch.tensor([.1, -.1]))
        torch.testing.assert_close(out["fixed"][:, 1], x[:, 1] * .75**8)

    def test_aggregate_before_bootstrap(self):
        values = np.array([[[-1., .001], [-2., .01]], [[0., .0015], [1., .02]]])
        row = summary(values, .001)
        self.assertEqual([row[k] for k in ("lower", "lower_by_one", "parents_lower", "force_pass")],
                         [2, 1, 1, 1])
        result = paired_difference([1, 0], [0, 0])
        self.assertEqual(result, dict(difference=.5, ci95=[0., 1.], positive=1, negative=0))
        with self.assertRaises(ValueError):
            by_parent({"a": []}, ["a", "b"], 2)

    @staticmethod
    def run_data(out, seed):
        plan = dict(seed=seed, draws=1, included=["p"],
                    data=dict(snapshot="s", physics=dict(checkpoint_sha256="t", force_tolerance_ev_a=.001)))
        bind(out / "plan.json", plan)
        draw = dict(seed=seed, selection=[0], parent={}, geometry={})
        bind(out / "source/draws.json", {"p": [draw]})
        bind(out / "source/receipt.json", dict(method="source", checkpoint_sha256=None,
             draws_sha256=sha(out / "source/draws.json"), plan_sha256=sha(out / "plan.json")))
        bind(out / "source/raw.json", dict(receipt_sha256=sha(out / "source/receipt.json"),
             tace_sha256="t", batch_size=2, values={"p": [dict(delta_mev_atom=-2., fmax_ev_a=.3)]}))

    def test_seed_pooling_and_tamper_detection(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            self.run_data(a, 13)
            self.run_data(b, 29)
            result = compare([a, b], ["source"])
            self.assertEqual(result["parents"], 1)
            self.assertEqual(result["methods"]["source"]["draws"], 2)
            with self.assertRaisesRegex(ValueError, "distinct seeds"):
                compare([a, a], ["source"])
            bind(a / "plan.json", read(a / "plan.json"))
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                bind(a / "plan.json", {"seed": 47})
            (b / "source/draws.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Changed inputs"):
                inputs(b, "source")

    def test_incompatible_backend_or_missing_scores(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            self.run_data(a, 13)
            self.run_data(b, 29)
            path = b / "source/raw.json"
            raw = read(path)
            path.write_text(json.dumps(dict(raw, oeq=True)))
            with self.assertRaisesRegex(ValueError, "backend"):
                compare([a, b], ["source"])
            path.write_text(json.dumps(dict(raw, values={})))
            with self.assertRaisesRegex(ValueError, "Missing"):
                compare([a, b], ["source"])


if __name__ == "__main__":
    unittest.main()

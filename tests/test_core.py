import copy
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from tests.make_fixture import make_fixture
from trfc.config import BASE_FEATURES, TORQUE_FEATURES, load_config, validate_config, write_json
from trfc.compare import compare
from trfc.data import Episode, WindowDataset, fit_stats, load_episodes, load_manifest, read_episode
from trfc.make_split import make_split
from trfc.metrics import error_metrics, predict_rows, write_csv
from trfc.model import build_model


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        make_fixture(cls.root)
        cls.full = load_config(cls.root / "configs/full.json")
        cls.reduced = load_config(cls.root / "configs/reduced.json")
        cls.manifest = load_manifest(cls.root / "split.json")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_only_feature_list_differs(self):
        a, b = copy.deepcopy(self.full), copy.deepcopy(self.reduced)
        self.assertEqual(a.pop("features"), BASE_FEATURES + TORQUE_FEATURES)
        self.assertEqual(b.pop("features"), BASE_FEATURES)
        a.pop("name")
        b.pop("name")
        self.assertEqual(a, b)
        broken = copy.deepcopy(self.reduced)
        broken["features"].remove("speed_kmh")
        with self.assertRaisesRegex(ValueError, "speed"):
            validate_config(broken)

    def test_group_split_and_overlap_rejection(self):
        groups = self.root / "groups.csv"
        with groups.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["episode", "group"])
            for i in range(8):
                writer.writerow([f"episode_{i:02d}", f"group_{i//2}"])
        path = self.root / "group_split.json"
        manifest = make_split(self.root / "data", path, groups_csv=groups)
        for entries in manifest["splits"].values():
            for entry in entries:
                self.assertEqual(sum(e["group"] == entry["group"] for e in entries), 2)
        bad = copy.deepcopy(self.manifest)
        bad["splits"]["val"][0]["group"] = bad["splits"]["train"][0]["group"]
        write_json(self.root / "bad.json", bad)
        with self.assertRaisesRegex(ValueError, "group"):
            load_manifest(self.root / "bad.json")

    def test_training_stats_and_window_boundaries(self):
        episodes = load_episodes(self.root / "data", self.manifest, "train", self.full)
        stats = fit_stats(episodes)
        raw = np.concatenate([ep.x for ep in episodes]).astype(np.float64)
        np.testing.assert_allclose(stats["mean"], raw.mean(0))
        self.assertEqual(stats["training_rows"], len(raw))
        val = load_episodes(self.root / "data", self.manifest, "val", self.full)
        for ep in val:
            ep.x[:] = 1e6
        self.assertEqual(stats, fit_stats(episodes))
        data = WindowDataset(episodes, self.full, stats)
        for index in (0, data.ends[0]-1, data.ends[0], len(data)-1):
            episode, start, end = data.locate(index)
            x, y, _ = data[index]
            self.assertEqual(end-start+1, 8)
            np.testing.assert_allclose(x.numpy(), (episode.x[start:end+1]-data.mean)/data.std)
            self.assertEqual(y.item(), float(episode.y[end]))
        self.assertNotEqual(data.locate(data.ends[0]-1)[0].name, data.locate(data.ends[0])[0].name)

    def test_reduced_requires_no_removed_signals_and_no_label_for_inference(self):
        original = self.root / "data/episode_00/dynamics.csv"
        with original.open() as handle:
            rows = list(csv.DictReader(handle))
        path = self.root / "reduced_only.csv"
        columns = ["time_s", *self.reduced["features"]]
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        episode = read_episode(path, self.reduced, require_label=False)
        self.assertIsNone(episode.y)
        self.assertEqual(episode.x.shape[1], 13)
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            read_episode(path, self.full, require_label=False)
        data = WindowDataset([episode], self.reduced, fit_stats([episode]))
        result = predict_rows(build_model(self.reduced), data, torch.device("cpu"), batch_size=17)
        self.assertEqual(len(result), len(data))
        self.assertNotIn("mu_true", result[0])

    def test_bad_time_and_changed_file_are_rejected(self):
        config = copy.deepcopy(self.full)
        config["data"]["sample_period_s"] = 0.02
        with self.assertRaisesRegex(ValueError, "Time"):
            read_episode(self.root / "data/episode_00/dynamics.csv", config)
        bad = copy.deepcopy(self.manifest)
        bad["splits"]["train"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "changed"):
            load_episodes(self.root / "data", bad, "train", self.full)

    def test_nan_and_short_episode_rejected(self):
        source = (self.root / "data/episode_00/dynamics.csv").read_text().splitlines()
        short = self.root / "short.csv"
        short.write_text("\n".join(source[:3]))
        with self.assertRaisesRegex(ValueError, "shorter"):
            read_episode(short, self.full)
        row = source[1].split(",")
        row[2] = "nan"
        source[1] = ",".join(row)
        bad = self.root / "nan.csv"
        bad.write_text("\n".join(source))
        with self.assertRaisesRegex(ValueError, "NaN"):
            read_episode(bad, self.full)

    def test_forward_backward_and_checkpoint_roundtrip(self):
        for config in (self.full, self.reduced):
            model = build_model(config)
            x = torch.randn(3, 8, len(config["features"]))
            y = model(x)
            self.assertEqual(y.shape, (3,))
            y.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            path = self.root / "model.pt"
            torch.save({"model": model.state_dict(), "config": config}, path)
            restored = torch.load(path, weights_only=True)
            other = build_model(restored["config"])
            other.load_state_dict(restored["model"])
            torch.testing.assert_close(model.eval()(x), other.eval()(x))

    def test_metric_definition(self):
        metrics = error_metrics([0.5, 0.5], [0.4, 0.7])
        self.assertAlmostEqual(metrics["mae"], 0.15)
        self.assertAlmostEqual(metrics["rmse"], (0.025)**0.5)
        self.assertAlmostEqual(metrics["bias"], 0.05)

    def test_comparison_accepts_only_aligned_ablation(self):
        metrics = error_metrics([0.5], [0.6])
        metrics.update(episode_macro_mae=metrics["mae"], episode_macro_rmse=metrics["rmse"])
        dirs = [self.root / "compare_full", self.root / "compare_reduced"]
        prediction = [{"episode": "case", "row_index": 7, "time_s": 0.07, "mu_true": 0.5, "mu_pred": 0.6}]
        for path, config in zip(dirs, (self.full, self.reduced)):
            write_json(path / "metrics.json", {"name": config["name"], "features": config["features"],
                       "config": config, "manifest": self.manifest, "subset": "test", "world_size": 1,
                       "metrics": metrics})
            write_csv(path / "predictions.csv", prediction)
        table = compare(*dirs, self.root / "compare_ok")
        self.assertEqual([r["n_features"] for r in table], [17, 13])
        altered = copy.deepcopy(prediction)
        altered[0]["time_s"] = 0.08
        write_csv(dirs[1] / "predictions.csv", altered)
        with self.assertRaisesRegex(ValueError, "same test samples"):
            compare(*dirs, self.root / "compare_bad")

    def test_reduced_input_and_statistics_are_independent_of_torque(self):
        original = self.root / "data/episode_00/dynamics.csv"
        before = read_episode(original, self.reduced)
        with original.open() as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            rows = list(reader)
        for row in rows:
            for feature in TORQUE_FEATURES:
                row[feature] = "nan"
        altered = self.root / "invalid_torque.csv"
        with altered.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        after = read_episode(altered, self.reduced)
        np.testing.assert_array_equal(before.x, after.x)
        np.testing.assert_array_equal(before.y, after.y)
        self.assertEqual(fit_stats([before]), fit_stats([after]))
        with self.assertRaisesRegex(ValueError, "NaN"):
            read_episode(altered, self.full)


if __name__ == "__main__":
    unittest.main()

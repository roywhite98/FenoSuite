"""SAM2 must resolve both ONNX files from the same model directory."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from plant_phenotype.annotation.inference import sam2_download as weights


class Sam2WeightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.workspace = self.root / "workspace"
        self.cache = self.root / "cache"
        env = patch.dict(os.environ, PLANT_PHENOTYPE_WORKSPACE=str(self.workspace),
                         PLANT_PHENO_SAM2_CACHE="")
        env.start()
        self.addCleanup(env.stop)
        cfg = weights.load_sam2_weight_config()
        self.names = cfg["encoder_filename"], cfg["decoder_filename"]
        self.local = self.write_pair(self.workspace / "weights")
        self.cached = self.write_pair(self.cache)

    def write_pair(self, folder):
        folder.mkdir(parents=True)
        pair = tuple(folder / name for name in self.names)
        for path in pair:
            path.write_bytes(b"model")
        return pair

    def test_complete_workspace_precedes_old_cache(self):
        with patch.object(weights, "default_cache_dir", return_value=self.cache):
            self.assertEqual(weights.ensure_sam2_weights(), self.local)

    def test_missing_or_empty_file_falls_back_as_a_pair(self):
        with patch.object(weights, "default_cache_dir", return_value=self.cache):
            self.local[1].write_bytes(b"")
            self.assertEqual(weights.ensure_sam2_weights(), self.cached)
            self.local[1].unlink()
            self.assertEqual(weights.ensure_sam2_weights(), self.cached)
            self.assertFalse(self.local[1].exists())

    def test_explicit_directory_overrides_environment_and_workspace(self):
        other = self.write_pair(self.root / "other")
        os.environ["PLANT_PHENO_SAM2_CACHE"] = str(self.cache)
        self.assertEqual(weights.ensure_sam2_weights(), self.cached)
        self.assertEqual(weights.ensure_sam2_weights(cache_dir=other[0].parent), other)

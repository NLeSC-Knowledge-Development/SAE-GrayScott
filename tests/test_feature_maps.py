import unittest
from unittest.mock import patch

import numpy as np
import torch

from features.feature_maps import feature_correlations
from pipeline.generate_data import laplacian


class FeatureMapTests(unittest.TestCase):
    def test_correlations_pool_states_and_ignore_constant_features(self):
        rng = np.random.default_rng(42)
        states = np.zeros((5, 2, 2, 4, 4), dtype=np.float32)
        states[:, -1, 1] = rng.normal(size=(5, 4, 4))

        def tokens(_model, batch, _layer):
            v = batch[:, -1, 1]
            curvature = np.stack([laplacian(field) for field in v])
            return torch.from_numpy(np.stack((v, -curvature, np.ones_like(v)), axis=-1)
                                    .reshape(-1, 3))

        class FakeSAE:
            n_latent = 3

            def encode(self, values):
                return values

        with patch("features.feature_maps.token_activations", side_effect=tokens):
            result = feature_correlations(None, FakeSAE(), "layer", states,
                                          np.zeros(2), np.ones(2))
        self.assertAlmostEqual(result[0, 0], 1)
        self.assertAlmostEqual(result[1, 1], -1)
        self.assertTrue(np.isnan(result[:, 2]).all())


if __name__ == "__main__":
    unittest.main()

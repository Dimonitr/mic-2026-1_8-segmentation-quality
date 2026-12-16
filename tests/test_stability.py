"""Geometry/consistency tests for segqual.stability with tiny dummy networks (CPU)."""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch  # noqa: E402

from segqual.reference_seg import CONFIGS, as_critic, score_binary_candidate  # noqa: E402
from segqual.stability import (  # noqa: E402
    Perturbation,
    predict_perturbed,
    prob_agreement,
    sample_perturbations,
    spatial_error_eval,
    valid_region,
)


class Threshold(torch.nn.Module):
    """'Segments' foreground where the image channel > 0.5."""

    def forward(self, x):
        z = (x[:, :1] - 0.5) * 40
        return torch.cat([-z, z], dim=1)


class EchoMask(torch.nn.Module):
    """Critic that returns the candidate mask channel as its prediction."""

    def forward(self, x):
        z = (x[:, 1:2] - 0.5) * 40
        return torch.cat([-z, z], dim=1)


def _disk_image(shape):
    yy, xx = np.mgrid[: shape[-2], : shape[-1]]
    disk = ((yy - shape[-2] * 0.45) ** 2 + (xx - shape[-1] * 0.55) ** 2) < (min(shape[-2:]) * 0.25) ** 2
    img = np.broadcast_to(disk, shape).astype(np.float32)
    return img


class TestStability(unittest.TestCase):
    dev = torch.device("cpu")
    rot_only = Perturbation(angle_deg=23.0, gamma=1.0, noise_std=0.0, blur_sigma=0.0)

    def test_perturbations_reproducible(self):
        a, b = sample_perturbations(4, 7), sample_perturbations(4, 7)
        self.assertEqual(a, b)
        self.assertTrue(all(5 <= abs(p.angle_deg) <= 30 for p in a))

    def test_valid_region_excludes_corners(self):
        v = valid_region((64, 64), self.rot_only, 2, self.dev)
        self.assertTrue(bool(v[32, 32]))
        self.assertFalse(bool(v[0, 0]))
        v3 = valid_region((4, 64, 64), self.rot_only, 3, self.dev)
        self.assertTrue(torch.equal(v3[0], v3[3]))  # in-plane only

    def test_reference_rotation_roundtrip_2d_and_3d(self):
        for shape, cfg in [((96, 96), replace(CONFIGS["cryofib"], num_classes=2)),
                           ((8, 64, 64), replace(CONFIGS["cryoet"], patch_size=(8, 64, 64), sw_batch_size=1))]:
            img = torch.from_numpy(_disk_image(shape))
            p0 = img.clone()  # Threshold model on the clean image returns ~the disk
            pk = predict_perturbed([Threshold()], img, cfg, self.dev, self.rot_only, seed=0)
            v = valid_region(shape, self.rot_only, cfg.spatial_dims, self.dev)
            agr = prob_agreement(p0, pk, v, 2)
            self.assertGreater(agr["soft_dice"], 0.95, shape)
            self.assertLess(agr["hard_change"], 0.08, shape)

    def test_critic_echo_scores_candidate_high(self):
        shape = (96, 96)
        cfg = as_critic(replace(CONFIGS["cryofib"], num_classes=2))
        img = torch.from_numpy(_disk_image(shape))
        mask = (img > 0.5).to(torch.uint8)
        qk = predict_perturbed([EchoMask()], img, cfg, self.dev, self.rot_only, seed=0, cond_mask_t=mask)
        v = valid_region(shape, self.rot_only, 2, self.dev)
        self.assertGreater(score_binary_candidate(mask[v], qk[v])["ref_soft_dice"], 0.95)

    def test_spatial_error_eval_perfect_map(self):
        gt = _disk_image((64, 64)) > 0.5
        mask = gt.copy()
        mask[:10] = True  # add a false-positive band
        q = gt.astype(np.float32)  # critic knows the truth -> error map == true error
        m = spatial_error_eval(mask.astype(np.uint8), q, gt.astype(np.uint8), multiclass=False)
        self.assertGreater(m["auroc"], 0.99)


if __name__ == "__main__":
    unittest.main()

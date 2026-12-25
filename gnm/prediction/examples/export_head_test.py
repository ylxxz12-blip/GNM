"""Offline checks for GNM skin conversion to AHMR coordinates."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gnm.prediction.examples.export_head import export_skin, photo_rotation
import numpy as np


class SyntheticHead:
    def __call__(self, identity):
        # Subject left, unused internal point, right, nose, crown.
        return np.array([[1, 0, 0], [0, 0, 0], [-1, 0, 0],
                         [0, -1, 0], [0, 0, identity[0]]]) + [3, 4, 5]

    def vertex_group_mask(self, *groups):
        return np.arange(5) == {'&left': 0, '&right': 2, 'nose_region': 3}[groups[-1]]

    def triangles_group(self, group):
        assert group == 'skin'
        return np.array([[2, 3, 4], [3, 0, 4]])


class ExportTest(unittest.TestCase):
    def test_skin_is_frontal_with_compact_one_based_indices(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'model.obj'
            export_skin(SyntheticHead(), [2], dest)
            lines = dest.read_text().splitlines()
            vertices = [[float(x) for x in line.split()[1:]]
                        for line in lines if line.startswith('v ')]
            np.testing.assert_allclose(vertices, [[1, 0, 0], [-1, 0, 0],
                                                  [0, 0, 1], [0, 2, 0]])
            self.assertEqual(lines[-2:], ['f 2 3 4', 'f 3 1 4'])

    def test_rotation_tracks_pose_without_translation_scale_or_reflection(self):
        neutral = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        expected = np.array([[1., 0., 0.], [0., .8, .6], [0., -.6, .8]])
        posed = 1.3 * neutral @ expected + [2., -4., 8.]
        rotation = photo_rotation(neutral, posed)
        np.testing.assert_allclose(rotation, expected, atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(photo_rotation(neutral, -posed)), 1.)

    def test_invalid_coordinates_rejected(self):
        with self.assertRaises(ValueError):
            export_skin(SyntheticHead(), [np.nan], None)

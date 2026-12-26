"""Offline checks for GNM skin conversion to AHMR coordinates."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gnm.prediction.examples.export_head import export_skin, lip_rim, photo_rotation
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
    def test_lip_rim_requires_one_oriented_exterior_loop(self):
        # Unsorted faces, different starting corners, unrelated skin triangle.
        faces = np.array([[2, 4, 1], [0, 1, 4], [4, 3, 0], [2, 3, 4], [0, 1, 3]])
        mouth = np.arange(5) == 4
        np.testing.assert_array_equal(lip_rim(faces, ~mouth, mouth), [0, 1, 2, 3])
        for invalid in (faces[1:], np.vstack([faces, faces[0]])):
            self.assertEqual(lip_rim(invalid, ~mouth, mouth).size, 0)
        two = np.tile(mouth, 2)
        self.assertEqual(lip_rim(np.vstack([faces, faces + 5]), ~two, two).size, 0)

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


class MetadataTest(unittest.TestCase):
    def test_export_links_source_and_filters_uncertainty(self):
        from gnm.prediction.examples.export_head import refinement_metadata
        with TemporaryDirectory() as tmp:
            job = Path(tmp)
            for name in ('head.obj', 'portrait.png', 'parameters.npz'):
                (job / name).write_bytes(name.encode())
            keep = np.array([True, False, True])
            def metadata(sigmas):
                return refinement_metadata(job, (400, 300), keep, sigmas)
            old = metadata(None)
            self.assertNotIn('pixel_sigma', old)
            np.testing.assert_array_equal(old['image_size_px'], [400, 300])
            (job / 'portrait.png').write_bytes(b'changed')
            new = metadata(np.array([[[3, 4], [8, 9], [5, 5]]]))
            self.assertNotEqual(old['portrait_sha256'], new['portrait_sha256'])
            self.assertEqual(old['head_sha256'], new['head_sha256'])
            np.testing.assert_allclose(new['pixel_sigma'], [np.sqrt(12.5), 5])
            np.testing.assert_allclose(metadata(np.ones((1, 3, 1)))['pixel_sigma'], [1, 1])
            with self.assertRaises(ValueError):
                metadata(np.ones((1, 2, 1)))

    def test_existing_photo_not_overwritten(self):
        from gnm.prediction.examples.export_head import reconstruct
        with TemporaryDirectory() as tmp:
            job = Path(tmp)
            (job / 'portrait.png').write_bytes(b'old')
            with self.assertRaises(FileExistsError):
                reconstruct(job)
            self.assertEqual((job / 'portrait.png').read_bytes(), b'old')

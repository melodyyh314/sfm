"""Check the pose evaluator against a known similarity and filename mapping."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

SPEC = importlib.util.spec_from_file_location(
    'evaluate_python_sfm', Path(__file__).resolve().parents[1] / 'scripts/evaluate_python_sfm.py')
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


class PoseEvaluation(unittest.TestCase):
    def test_known_similarity_and_unmatched_views(self):
        rng = np.random.default_rng(19)
        Q = Rotation.from_rotvec([.3, -.4, .2]).as_matrix()
        translation = np.array([10., -2., 5.])
        computed, reference = {}, {}
        for i in range(9):
            R = Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
            C = rng.normal(size=3)
            computed[f'{i}.jpg'] = (R, C)
            reference[f'{i}.jpg'] = (R @ Q.T, 3.2 * Q @ C + translation)
        computed['unmatched.jpg'] = (np.eye(3), np.zeros(3))
        reference = dict(reversed(list(reference.items())))
        result = evaluation.evaluate(computed, reference)
        self.assertEqual(result['evaluated_cameras'], 9)
        self.assertEqual(result['computed_without_reference'], ['unmatched.jpg'])
        self.assertLess(result['position_error_reference_units']['max'], 1e-10)
        self.assertLess(result['rotation_error_deg']['max'], 1e-10)
        self.assertAlmostEqual(result['scale'], 3.2)

    def test_collinear_centers_are_rejected(self):
        poses = {str(i): (np.eye(3), np.array([i, 0., 0.])) for i in range(4)}
        with self.assertRaisesRegex(ValueError, 'collinear'):
            evaluation.evaluate(poses, poses)

    def test_insufficient_reference_overlap_is_rejected(self):
        poses = {'a': (np.eye(3), np.zeros(3))}
        with self.assertRaisesRegex(ValueError, 'at least three'):
            evaluation.evaluate(poses, poses)


if __name__ == '__main__':
    unittest.main()

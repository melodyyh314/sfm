#!/usr/bin/env python3
"""Evaluate OpenMVG JSON camera poses by filename, without OpenMVG executables."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def load_poses(path):
    scene = json.loads(Path(path).read_text())
    extrinsics = {entry['key']: entry['value'] for entry in scene['extrinsics']}
    poses = {}
    for view in scene['views']:
        data = view['value']['ptr_wrapper']['data']
        pose = extrinsics.get(data['id_pose'])
        if pose is None:
            continue
        name = str(Path(data.get('local_path', '')) / data['filename'])
        if name in poses:
            raise ValueError(f'duplicate image path {name!r}')
        R, C = np.asarray(pose['rotation'], float), np.asarray(pose['center'], float)
        if R.shape != (3, 3) or C.shape != (3,) or not np.isfinite(R).all() or not np.isfinite(C).all():
            raise ValueError(f'invalid pose for {name}')
        poses[name] = (R, C)
    return poses


def align_centers(source, target):
    """Least-squares Sim(3) alignment; source coordinates map to target."""
    source, target = np.asarray(source), np.asarray(target)
    if len(source) < 3:
        raise ValueError('at least three shared camera centers are required')
    a, b = source - source.mean(0), target - target.mean(0)
    if np.linalg.matrix_rank(a) < 2 or np.linalg.matrix_rank(b) < 2:
        raise ValueError('camera centers are collinear; full similarity alignment is ambiguous')
    U, singular, Vt = np.linalg.svd(b.T @ a)
    signs = np.array([1., 1., np.linalg.det(U @ Vt)])
    R = U @ np.diag(signs) @ Vt
    scale = float(singular @ signs / np.sum(a * a))
    if scale <= 0:
        raise ValueError('similarity scale must be positive')
    translation = target.mean(0) - scale * R @ source.mean(0)
    return scale, R, translation


def evaluate(computed, reference):
    names = sorted(set(computed) & set(reference))
    scale, alignment, translation = align_centers(
        [computed[n][1] for n in names], [reference[n][1] for n in names])
    distances, angles = [], []
    for name in names:
        Rc, Cc = computed[name]; Rr, Cr = reference[name]
        distances.append(float(np.linalg.norm(scale * alignment @ Cc + translation - Cr)))
        # Camera rotations are world-to-camera. A world coordinate rotation
        # therefore acts on their right with the inverse alignment.
        angles.append(float(np.degrees(Rotation.from_matrix(Rc @ alignment.T @ Rr.T).magnitude())))
    def stats(values):
        return {'mean': float(np.mean(values)), 'median': float(np.median(values)),
                'rmse': float(np.sqrt(np.mean(np.square(values)))), 'max': float(np.max(values))}
    return {'alignment': 'least-squares Sim(3) on camera centers, no nonlinear refinement',
            'computed_cameras': len(computed), 'reference_cameras': len(reference),
            'evaluated_cameras': len(names), 'matched_images': names,
            'computed_without_reference': sorted(set(computed) - set(reference)),
            'reference_without_computed': sorted(set(reference) - set(computed)),
            'position_error_reference_units': stats(distances), 'rotation_error_deg': stats(angles),
            'scale': scale, 'rotation': alignment.tolist(), 'translation': translation.tolist(),
            'per_image': {n: {'position_error': d, 'rotation_error_deg': a}
                          for n, d, a in zip(names, distances, angles)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('computed', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    metrics = evaluate(load_poses(args.computed), load_poses(args.reference))
    metrics['sources'] = {'computed': str(args.computed), 'reference': str(args.reference)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: metrics[key] for key in ('evaluated_cameras',
                     'position_error_reference_units', 'rotation_error_deg')}, indent=2))


if __name__ == '__main__':
    main()

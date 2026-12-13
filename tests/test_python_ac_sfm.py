"""Geometry regressions for the standalone Python reconstruction pipeline."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    'python_ac_sfm', Path(__file__).resolve().parents[1] / 'scripts/python_ac_sfm.py')
sfm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sfm)


class FundamentalRegression(unittest.TestCase):
    def test_batched_fundamental_fit_and_sampson_match_scalar_versions(self):
        rng=np.random.default_rng(311)
        points1=rng.normal(size=(4,8,2))*250+np.array([600.,400.])
        points2=points1+rng.normal(0,4,points1.shape)
        models=sfm.fit_fundamental_batch(points1,points2)
        self.assertEqual(models.shape,(4,3,3))
        for index,model in enumerate(models):
            scalar=sfm.fit_fundamental(points1[index],points2[index])
            np.testing.assert_allclose(sfm.sampson(model,points1[index],points2[index]),
                                       sfm.sampson(scalar,points1[index],points2[index]),rtol=1e-8,atol=1e-8)

    def test_match_graph_geometry_filter_removes_pairwise_outliers(self):
        rng = np.random.default_rng(12)
        K = sfm.camera_matrix(800, (800, 1200))
        xyz = rng.uniform([-2, -1, 4], [2, 1, 10], (100, 3))
        R = sfm.Rotation.from_rotvec([.03, .08, -.02]).as_matrix()
        t = np.array([-.8, .02, .1])
        def project(points):
            q = points @ K.T
            return q[:, :2] / q[:, 2:]
        a = project(xyz)
        b = project(xyz @ R.T + t)
        true = np.ones(100, bool)
        outliers = rng.choice(100, 30, replace=False)
        true[outliers] = False
        b[outliers] = rng.uniform([0, 0], [1200, 800], (30, 2))
        features = [(a, None), (b, None)]
        matches = {(0, 1): np.c_[np.arange(100), np.arange(100)]}
        filtered = sfm.filter_match_graph(features, matches, threshold=1.5)
        kept = filtered[(0, 1)][:, 0]
        self.assertGreaterEqual(len(kept), 68)
        self.assertLessEqual(int(np.sum(~true[kept])), 1)

    def test_unrelated_images_do_not_produce_significant_models(self):
        rng = np.random.default_rng(42)
        a = rng.uniform([0, 0], [1200, 800], (100, 2))
        b = rng.uniform([0, 0], [1200, 800], (100, 2))
        for estimator in (sfm.ac_fundamental, sfm.ac_homography):
            with self.subTest(estimator=estimator.__name__):
                model, mask, score = estimator(a, b, iterations=500)
                self.assertIsNone(model)
                self.assertFalse(mask.any())
                self.assertEqual(score, float('inf'))

    def test_all_pairs_use_ac_filter_and_geometric_threshold_cap(self):
        rng=np.random.default_rng(210);K=sfm.camera_matrix(800,(800,1200))
        xyz=rng.uniform([-2,-1,4],[2,1,10],(120,3));R=sfm.Rotation.from_rotvec([.03,.08,-.02]).as_matrix();t=np.array([-.8,.02,.1])
        def project(points):
            q=points@K.T;return q[:,:2]/q[:,2:]
        a=project(xyz)+rng.normal(0,.2,(120,2));b=project(xyz@R.T+t)+rng.normal(0,.2,(120,2))
        features=[(a,None),(b,None)];matches={(0,1):np.c_[np.arange(120),np.arange(120)]}
        loose=sfm.filter_match_graph(features,matches,threshold=1.,max_iterations=800)[(0,1)]
        tight=sfm.filter_match_graph(features,matches,threshold=.1,max_iterations=800)[(0,1)]
        self.assertGreaterEqual(len(loose),110);self.assertGreater(len(loose),len(tight))
        unrelated=[(rng.uniform([0,0],[1200,800],(120,2)),None),
                   (rng.uniform([0,0],[1200,800],(120,2)),None)]
        self.assertEqual(sfm.filter_match_graph(unrelated,matches,max_iterations=500),{})

    def test_minimal_samples_cannot_validate_themselves(self):
        rng = np.random.default_rng(7)
        for estimator, size in ((sfm.ac_fundamental, 8), (sfm.ac_homography, 4)):
            with self.subTest(estimator=estimator.__name__):
                model, mask, _ = estimator(rng.random((size, 2)), rng.random((size, 2)))
                self.assertIsNone(model)
                self.assertFalse(mask.any())

    def test_shuffled_outliers_keep_original_correspondence_indices(self):
        rng = np.random.default_rng(8)
        K = sfm.camera_matrix(800, (800, 1200))
        xyz = rng.uniform([-2, -1, 4], [2, 1, 10], (100, 3))
        R = sfm.Rotation.from_rotvec([.05, .12, -.02]).as_matrix()
        t = np.array([-.9, .1, .2])
        def project(points):
            q = points @ K.T
            return q[:, :2] / q[:, 2:]
        a = project(xyz) + rng.normal(0, .1, (100, 2))
        b = project(xyz @ R.T + t) + rng.normal(0, .1, (100, 2))
        true_inliers = np.ones(100, bool)
        bad = rng.choice(100, 25, replace=False)
        true_inliers[bad] = False
        b[bad] = rng.uniform([0, 0], [1200, 800], (25, 2))
        F, mask, _ = sfm.ac_fundamental(a, b, iterations=500)
        self.assertIsNotNone(F)
        self.assertGreaterEqual(int(np.sum(mask & true_inliers)), 65)
        self.assertLessEqual(int(np.sum(mask & ~true_inliers)), 1)
        self.assertLess(float(np.median(sfm.sampson(F, a[true_inliers], b[true_inliers]))), .2)


class PointCloudExportRegression(unittest.TestCase):
    def test_colored_ply_averages_track_observations(self):
        graph=sfm.TrackGraph({(0,1):np.array([[0,0]])})
        track_id=next(iter(graph.tracks))
        graph.set_landmark(track_id,np.array([1.,2.,3.]),{0:0,1:0})
        features=[(np.array([[1.,1.]]),None),(np.array([[1.,1.]]),None)]
        with tempfile.TemporaryDirectory() as directory:
            paths=[]
            for view,bgr in enumerate(([10,20,30],[30,40,50])):
                path=Path(directory)/f'{view}.png'
                image=np.zeros((3,3,3),dtype=np.uint8);image[1,1]=bgr
                self.assertTrue(sfm.cv2.imwrite(str(path),image));paths.append(path)
            colors=sfm.sample_point_colors(paths,graph,features)
            self.assertEqual(colors.tolist(),[[40,30,20]])
            ply=Path(directory)/'cloud.ply'
            sfm.write_ply(ply,graph.points(),colors)
            lines=ply.read_text().splitlines()
            self.assertIn('property uchar red',lines)
            self.assertEqual(lines[-1],'1 2 3 40 30 20')


class KnownPoseRegression(unittest.TestCase):
    def test_pose_loading_uses_filename_and_pose_id_and_rejects_invalid_rotation(self):
        import json
        R=sfm.Rotation.from_rotvec([.1,.2,-.1]).as_matrix();center=np.array([2.,3.,4.])
        scene={'views':[{'key':13,'value':{'ptr_wrapper':{'data':{'filename':'a.png','id_pose':99}}}}],
               'extrinsics':[{'key':99,'value':{'rotation':R.tolist(),'center':center.tolist()}}]}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'scene.json';path.write_text(json.dumps(scene))
            poses=sfm.read_openmvg_poses(path,[Path('a.png')])
            np.testing.assert_allclose(poses[0][0],R)
            np.testing.assert_allclose(poses[0][1],-R@center)
            with self.assertRaisesRegex(ValueError,'missing known pose'):
                sfm.read_openmvg_poses(path,[Path('b.png')])
            scene['extrinsics'][0]['value']['rotation'][0][0]=2.
            path.write_text(json.dumps(scene))
            with self.assertRaisesRegex(ValueError,'orthonormal'):
                sfm.read_openmvg_poses(path,[Path('a.png')])

    def test_fixed_pose_structure_refinement_supports_pinhole_and_spherical(self):
        rng=np.random.default_rng(93)
        xyz=rng.uniform([-1.,-1.,4.],[1.,1.,8.],(35,3))
        poses={v:(np.eye(3),np.array([-v*.5,0.,0.])) for v in range(3)}
        for model in ('pinhole','spherical'):
            cameras=sfm.CameraSet({0:sfm.camera_matrix(700.,(600,1200))},
                                  dict.fromkeys(poses,0),dict.fromkeys(poses,(600,1200)),models={0:model})
            features=[(sfm.project_camera(cameras.camera(v),xyz+poses[v][1]),None) for v in poses]
            graph=sfm.TrackGraph({(0,1):np.c_[np.arange(35),np.arange(35)],
                                 (1,2):np.c_[np.arange(35),np.arange(35)]})
            for key in graph.tracks:graph.set_landmark(key,xyz[key]+rng.normal(0,.02,3),dict.fromkeys(poses,key))
            original={v:(R.copy(),t.copy()) for v,(R,t) in poses.items()}
            info=sfm.refine_known_structure(cameras,poses,graph,features)
            self.assertTrue(info['success'],info)
            np.testing.assert_allclose(graph.points(),xyz,atol=1e-5)
            for v in poses:
                np.testing.assert_array_equal(poses[v][0],original[v][0])
                np.testing.assert_array_equal(poses[v][1],original[v][1])


class ResectionRegression(unittest.TestCase):
    def scene(self, noise=0.3):
        rng = np.random.default_rng(23)
        K = sfm.camera_matrix(800, (800, 1200))
        xyz = rng.uniform([-2, -1, 4], [2, 1, 10], (120, 3))
        R = sfm.Rotation.from_rotvec([.05, .12, -.02]).as_matrix()
        t = np.array([-.9, .1, .2])
        q = (xyz @ R.T + t) @ K.T
        pixels = q[:, :2] / q[:, 2:] + rng.normal(0, noise, (120, 2))
        truth = np.ones(120, bool)
        bad = rng.choice(120, 36, replace=False)
        truth[bad] = False
        pixels[bad] = rng.uniform([0, 0], [1200, 800], (36, 2))
        return xyz, pixels, K, R, t, truth

    def test_resection_recovers_pose_and_original_indices_at_different_noise_scales(self):
        thresholds = []
        for noise in (.3, 3.):
            with self.subTest(noise=noise):
                xyz, pixels, K, R, t, truth = self.scene(noise)
                pose, mask, nfa, threshold = sfm.ac_resection(xyz, pixels, K, (800, 1200), 500)
                self.assertIsNotNone(pose)
                self.assertLess(nfa, 0)
                self.assertGreaterEqual(int(np.sum(mask & truth)), 72)
                self.assertLessEqual(int(np.sum(mask & ~truth)), 2)
                angle = sfm.Rotation.from_matrix(pose[0] @ R.T).magnitude()
                self.assertLess(angle, .015)
                self.assertLess(np.linalg.norm(pose[1] - t), .08)
                thresholds.append(threshold)
        self.assertGreater(thresholds[1], 3. * thresholds[0])
        self.assertGreater(thresholds[1], 3.)

    def test_random_correspondences_are_rejected(self):
        xyz, pixels, K, _, _, _ = self.scene()
        rng = np.random.default_rng(44)
        pixels = rng.uniform([0, 0], [1200, 800], pixels.shape)
        pose, mask, nfa, threshold = sfm.ac_resection(xyz, pixels, K, (800, 1200), 500)
        self.assertIsNone(pose)
        self.assertFalse(mask.any())
        self.assertEqual(nfa, float('inf'))

    def test_minimal_and_collinear_support_are_rejected(self):
        xyz, pixels, K, _, _, _ = self.scene()
        for points, uv in ((xyz[:6], pixels[:6]),
                           (np.c_[np.arange(120), np.zeros((120, 2))], pixels)):
            pose, mask, _, _ = sfm.ac_resection(points, uv, K, (800, 1200), 100)
            self.assertIsNone(pose)
            self.assertFalse(mask.any())

    def test_triangulation_uses_each_cameras_threshold(self):
        K = sfm.camera_matrix(800, (800, 1200))
        a = (np.eye(3), np.zeros(3))
        b = (np.eye(3), np.array([-1., 0., 0.]))
        xyz = np.array([[0., 0., 5.]])
        uv1 = np.array([[600.5, 400.]])
        uv2 = np.array([[442., 400.]])
        self.assertTrue(sfm.filter_triangulated(K, a, b, xyz, uv1, uv2, (1., 3.))[0])
        self.assertFalse(sfm.filter_triangulated(K, a, b, xyz, uv1, uv2, (3., 1.))[0])

    def test_negative_depth_is_not_an_inlier(self):
        K = sfm.camera_matrix(800, (800, 1200))
        xyz = np.array([[0., 0., -4.], [0., 0., 4.]])
        uv = np.array([[600., 400.], [600., 400.]])
        errors = sfm.resection_errors(K, (np.eye(3), np.zeros(3)), xyz, uv)
        self.assertTrue(np.isinf(errors[0]))
        self.assertEqual(errors[1], 0.)

class TrackRegression(unittest.TestCase):
    def test_transitive_components_and_conflicts_are_order_independent(self):
        matches = {(0, 1): np.array([[0, 0], [1, 1], [2, 2]]),
                   (1, 2): np.array([[0, 0], [1, 1]]),
                   (0, 2): np.array([[3, 1]])}
        graph = sfm.TrackGraph(matches)
        reversed_graph = sfm.TrackGraph(dict((k, v[::-1]) for k, v in reversed(list(matches.items()))))
        self.assertEqual(graph.tracks, reversed_graph.tracks)
        self.assertEqual(graph.conflicting_components, 1)
        self.assertEqual(list(graph.tracks.values()), [{0: 0, 1: 0, 2: 0}, {0: 2, 1: 2}])
        self.assertNotIn((0, 1), graph.observation_track)
        self.assertNotIn((0, 3), graph.observation_track)

    def scene(self):
        K = sfm.camera_matrix(800, (800, 1200))
        poses = {v: (np.eye(3), np.array([-float(v), 0., 0.])) for v in range(4)}
        xyz = np.array([.2, -.1, 6.])
        features = []
        for R, t in poses.values():
            q = K @ (R @ xyz + t)
            features.append(((q[:2]/q[2]).reshape(1, 2), None))
        return K, poses, xyz, features

    def test_multiview_triangulation_rejects_corrupt_observation(self):
        K, poses, xyz, features = self.scene()
        features[2][0][0] += [100., 70.]
        result = sfm.triangulate_track(K, poses, dict.fromkeys(range(4), 0), features,
                                      dict.fromkeys(range(4), 1.))
        self.assertIsNotNone(result)
        point, observations = result
        np.testing.assert_allclose(point, xyz, atol=1e-10)
        self.assertEqual(observations, {0: 0, 1: 0, 3: 0})

    def test_low_parallax_and_negative_depth_are_rejected(self):
        K, poses, xyz, features = self.scene()
        same = {v: poses[0] for v in poses}
        self.assertIsNone(sfm.triangulate_track(K, same, {0: 0, 1: 0}, features, {0: 1., 1: 1.}))
        # The rays intersect behind the two cameras.
        features[1][0][0] = features[0][0][0] + [100., 0.]
        self.assertIsNone(sfm.triangulate_track(K, poses, {0: 0, 1: 0}, features, {0: 1., 1: 1.}))

    def test_transitive_resection_and_extension_preserve_one_landmark(self):
        K, poses, xyz, features = self.scene()
        graph = sfm.TrackGraph({(0, 1): np.array([[0, 0]]), (1, 2): np.array([[0, 0]]),
                                (2, 3): np.array([[0, 0]])})
        graph.set_landmark(0, xyz, {0: 0, 1: 0})
        self.assertEqual(graph.correspondences(3), [(0, 0)])
        sfm.grow_tracks(graph, K, poses, features, dict.fromkeys(poses, 1.))
        self.assertEqual(graph.active[0], dict.fromkeys(range(4), 0))
        self.assertEqual(len(graph.landmarks), 1)

    def test_track_waits_for_two_registered_views_before_triangulation(self):
        K, poses, xyz, features = self.scene()
        graph = sfm.TrackGraph({(0, 1): np.array([[0, 0]]), (1, 2): np.array([[0, 0]])})
        thresholds = dict.fromkeys(poses, 1.)
        sfm.grow_tracks(graph, K, {0: poses[0]}, features, thresholds)
        self.assertFalse(graph.landmarks)
        sfm.grow_tracks(graph, K, {0: poses[0], 2: poses[2]}, features, thresholds, view=2)
        np.testing.assert_allclose(graph.landmarks[0], xyz, atol=1e-10)
        self.assertEqual(graph.active[0], {0: 0, 2: 0})
        sfm.grow_tracks(graph, K, poses, features, thresholds, view=1)
        self.assertEqual(graph.active[0], {0: 0, 1: 0, 2: 0})

    def test_ba_and_export_do_not_merge_colocated_landmarks(self):
        import json
        import tempfile
        K, poses, xyz, features = self.scene()
        features = [(np.repeat(f[0], 2, axis=0), None) for f in features[:2]]
        poses = {v: poses[v] for v in range(2)}
        graph = sfm.TrackGraph({(0, 1): np.array([[0, 0], [1, 1]])})
        for track_id in range(2):
            graph.set_landmark(track_id, xyz, {0: track_id, 1: track_id})
        _, points, _, info = sfm.bundle_adjust(K, poses, graph, features, optimize_focal=False)
        self.assertEqual(points.shape, (2, 3))
        self.assertEqual(len(graph.landmarks), 2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'scene.json'
            sfm.write_openmvg_json(path, folder, [Path('a.png'), Path('b.png')],
                                   [np.zeros((800, 1200))]*2, K, poses, graph, features)
            scene = json.loads(path.read_text())
        self.assertEqual([e['key'] for e in scene['structure']], [0, 1])
        for entry in scene['structure']:
            self.assertEqual(len(entry['value']['observations']), 2)
            self.assertTrue(all(o['value']['id_feat'] == entry['key'] for o in entry['value']['observations']))

class BundleAdjustmentRegression(unittest.TestCase):
    def scene(self):
        rng=np.random.default_rng(171)
        K=sfm.camera_matrix(800.,(800,1200))
        xyz=rng.uniform([-1.,-.5,4.],[1.,.5,8.],(40,3))
        poses={v:(sfm.Rotation.from_rotvec([.02*v,.06*v,.01]).as_matrix(),
                  np.array([-.7*v,.02,.03])) for v in range(3)}
        features=[]
        for R,t in poses.values():
            q=(xyz@R.T+t)@K.T
            features.append((q[:,:2]/q[:,2:],None))
        matches={(0,1):np.c_[np.arange(40),np.arange(40)],
                 (1,2):np.c_[np.arange(40),np.arange(40)]}
        graph=sfm.TrackGraph(matches)
        for k,X in enumerate(xyz):
            graph.set_landmark(k,X+rng.normal(0,.02,3),{0:k,1:k,2:k})
        return K,poses,features,graph

    def test_analytic_jacobian_matches_finite_differences_including_scale(self):
        from unittest.mock import patch
        K,poses,features,graph=self.scene()
        def inspect(fun,x,**kwargs):
            jac=kwargs['jac'](x).toarray()
            numeric=np.empty_like(jac)
            for j in range(len(x)):
                step=1e-6
                a=x.copy(); b=x.copy(); a[j]+=step; b[j]-=step
                numeric[:,j]=(fun(a)-fun(b))/(2*step)
            np.testing.assert_allclose(jac,numeric,rtol=2e-5,atol=2e-5)
            raise ValueError('jacobian inspected')
        with patch.object(sfm,'least_squares',side_effect=inspect):
            _,_,_,info=sfm.bundle_adjust(K,poses,graph,features)
        self.assertEqual(info['reason'],'jacobian inspected')

    def test_ba_reduces_residual_and_preserves_anchor_and_baseline(self):
        K,poses,features,graph=self.scene()
        anchor=(poses[0][0].copy(),poses[0][1].copy())
        def rmse():
            errors=[sfm.resection_errors(K,poses[v],X[None],features[v][0][k:k+1])[0]
                    for k,X in graph.landmarks.items() for v in poses]
            return float(np.sqrt(np.mean(np.square(errors))))
        before=rmse()
        _,_,_,info=sfm.bundle_adjust(K,poses,graph,features,optimize_focal=False)
        self.assertTrue(info['success'],info)
        self.assertLess(rmse(),before*.01)
        np.testing.assert_array_equal(poses[0][0],anchor[0])
        np.testing.assert_array_equal(poses[0][1],anchor[1])
        self.assertAlmostEqual(info['baseline_after'],info['baseline_before'],places=5)

    def test_cleanup_removes_bad_observations_and_unsupported_landmarks(self):
        K,poses,features,graph=self.scene()
        # Use exact positions so the only residual failures are intentional.
        for k in graph.landmarks:
            # Recover exact point from the two perfect input observations.
            X=sfm.triangulate(K,(poses[0],poses[1]),
                              (features[0][0][k:k+1],features[1][0][k:k+1]))[0]
            graph.landmarks[k]=X
        features[2][0][0]+=[100.,50.]
        features[1][0][1]+=[100.,50.]; features[2][0][1]+=[100.,50.]
        graph.landmarks[2]=np.array([0.,0.,-5.])
        stats=sfm.clean_structure(graph,K,poses,features,max_error=2.)
        self.assertEqual(stats,{'removed_observations':7,'removed_landmarks':2})
        self.assertEqual(graph.active[0],{0:0,1:0})
        self.assertNotIn(1,graph.landmarks)
        self.assertNotIn(2,graph.landmarks)
        self.assertEqual(len(graph.landmarks),38)

    def test_refinement_refits_after_observation_removal(self):
        from unittest.mock import patch
        K,poses,features,graph=self.scene()
        # Corruption must be excluded, including removal of a destabilized landmark.
        features[2][0][0]+=[100.,80.]
        with patch.object(sfm,'bundle_adjust',wraps=sfm.bundle_adjust) as optimizer:
            _,_,info=sfm.refine_structure(K,poses,graph,features,optimize_focal=False)
        self.assertGreaterEqual(optimizer.call_count,2)
        self.assertGreater(info['rounds'][0]['cleanup']['removed_observations'],0)
        self.assertEqual(info['rounds'][-1]['cleanup']['removed_observations'],0)
        self.assertTrue(info['success'],info)
        self.assertNotIn(2,graph.active.get(0,{}))

    def test_cleanup_drops_low_parallax_tracks(self):
        K,poses,features,graph=self.scene()
        # Project one very distant point exactly; residual alone cannot reject it.
        graph.landmarks[0]=np.array([0.,0.,100000.])
        for v,(R,t) in poses.items():
            q=K@(R@graph.landmarks[0]+t)
            features[v][0][0]=q[:2]/q[2]
        sfm.clean_structure(graph,K,poses,features)
        self.assertNotIn(0,graph.landmarks)

class MultiCameraRegression(unittest.TestCase):
    def scene(self):
        rng=np.random.default_rng(42)
        xyz=rng.uniform([-1.,-.7,4.],[1.,.7,8.],(60,3))
        poses={v:(sfm.Rotation.from_rotvec([.03*v,.09*v,-.02*v]).as_matrix(),
                  np.array([-.8*v,.03*v,.05*v])) for v in range(4)}
        # Non-contiguous IDs, shared by non-adjacent views, and an unused group.
        cameras=sfm.CameraSet({7:sfm.camera_matrix(600.,(600,800),(390.,305.)),
                               21:sfm.camera_matrix(1000.,(900,1400),(705.,440.)),
                               99:sfm.camera_matrix(400.,(300,500))},
                              {0:7,1:21,2:7,3:21,4:99},
                              {0:(600,800),1:(900,1400),2:(600,800),3:(900,1400),4:(300,500)})
        features=[]
        for v,(R,t) in poses.items():
            q=(xyz@R.T+t)@cameras.camera(v).T
            features.append((q[:,:2]/q[:,2:],None))
        matches={(v,v+1):np.c_[np.arange(60),np.arange(60)] for v in range(3)}
        graph=sfm.TrackGraph(matches)
        for k,X in enumerate(xyz):graph.set_landmark(k,X.copy(),dict.fromkeys(range(4),k))
        return cameras,poses,features,graph,xyz

    def test_mixed_camera_geometry_and_resection(self):
        cameras,poses,features,graph,xyz=self.scene()
        K1,K2=cameras.camera(0),cameras.camera(1)
        R1,t1=poses[0];R2,t2=poses[1]
        relative_R=R2@R1.T;relative_t=t2-relative_R@t1
        E=sfm.skew(relative_t)@relative_R
        R,t,mask=sfm.decompose(E,(K1,K2),features[0][0],features[1][0])
        np.testing.assert_allclose(R,relative_R,atol=1e-10)
        self.assertTrue(mask.all())
        np.testing.assert_allclose(t,relative_t/np.linalg.norm(relative_t),atol=1e-10)
        point,observations=sfm.triangulate_track(cameras,poses,graph.tracks[0],features,dict.fromkeys(poses,1.))
        np.testing.assert_allclose(point,xyz[0],atol=1e-10)
        self.assertEqual(len(observations),4)
        recovered,mask,_,_=sfm.ac_resection(xyz,features[3][0],cameras.camera(3),cameras.shapes[3],100)
        self.assertTrue(mask.all())
        np.testing.assert_allclose(recovered[0],poses[3][0],atol=1e-6)
        np.testing.assert_allclose(recovered[1],poses[3][1],atol=1e-6)
        self.assertEqual(sfm.clean_structure(graph,cameras,poses,features)['removed_observations'],0)

    def test_grouped_ba_jacobian_and_focal_recovery(self):
        from unittest.mock import patch
        cameras,poses,features,graph,xyz=self.scene()
        initial=cameras.copy();initial.matrices[7][:2,:2]*=1.04;initial.matrices[21][:2,:2]*=.96
        original_solver=sfm.least_squares
        def inspect(fun,x,**kwargs):
            analytic=kwargs['jac'](x).toarray();numeric=np.empty_like(analytic)
            for j in range(len(x)):
                a=x.copy();b=x.copy();a[j]+=1e-6;b[j]-=1e-6
                numeric[:,j]=(fun(a)-fun(b))/2e-6
            np.testing.assert_allclose(analytic,numeric,atol=3e-5,rtol=3e-5)
            return original_solver(fun,x,**kwargs)
        with patch.object(sfm,'least_squares',side_effect=inspect):
            _,_,result,info=sfm.bundle_adjust(initial,poses,graph,features,max_nfev=150)
        self.assertTrue(info['success'],info)
        self.assertAlmostEqual(result.matrices[7][0,0],600.,places=2)
        self.assertAlmostEqual(result.matrices[21][0,0],1000.,places=2)
        np.testing.assert_array_equal(result.matrices[99],cameras.matrices[99])
        self.assertEqual(result.view_intrinsics,cameras.view_intrinsics)
        # Caller calibration remains intact until accepting the returned result.
        self.assertEqual(initial.matrices[7][0,0],624.)

    def test_fixed_focal_preserves_all_groups(self):
        cameras,poses,features,graph,_=self.scene()
        _,_,result,info=sfm.bundle_adjust(cameras,poses,graph,features,optimize_focal=False)
        self.assertTrue(info['success'],info)
        for key in cameras.matrices:
            np.testing.assert_array_equal(result.matrices[key],cameras.matrices[key])

    def test_invalid_calibrations_and_shapes_are_rejected(self):
        import tempfile,json
        K=sfm.camera_matrix(600.,(600,800))
        for value in (0.,float('nan')):
            invalid=K.copy();invalid[0,0]=invalid[1,1]=value
            with self.assertRaisesRegex(ValueError,'invalid pinhole'):
                sfm.CameraSet({0:invalid},{0:0},{0:(600,800)})
        with self.assertRaisesRegex(ValueError,'same image dimensions'):
            sfm.CameraSet({0:K},{0:0,1:0},{0:(600,800),1:(300,400)})
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'camera.json'
            data={'width':800,'height':600,'focal_length':600.,'principal_point':[400.,300.]}
            scene={'intrinsics':[{'key':0,'value':{'polymorphic_name':'pinhole',
                                                    'ptr_wrapper':{'data':data}}}]}
            path.write_text(json.dumps(scene))
            loaded=sfm.read_openmvg_intrinsics(path,[Path('a.png')],[(600,800)])
            self.assertEqual(loaded.camera(0)[0,0],600.)
            with self.assertRaisesRegex(ValueError,'dimensions'):
                sfm.read_openmvg_intrinsics(path,[Path('a.png')],[(300,400)])
            scene['intrinsics'][0]['value']['polymorphic_name']='pinhole_fisheye'
            path.write_text(json.dumps(scene))
            with self.assertRaisesRegex(ValueError,'unsupported'):
                sfm.read_openmvg_intrinsics(path,[Path('a.png')],[(600,800)])

    def test_json_roundtrip_and_missing_calibrations(self):
        import tempfile,json
        cameras,poses,features,graph,_=self.scene()
        paths=[Path(f'{v}.png') for v in range(5)]
        images=[np.zeros(cameras.shapes[v],np.uint8) for v in range(5)]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'scene.json'
            sfm.write_openmvg_json(path,folder,paths,images,cameras,poses,graph,features)
            loaded=sfm.read_openmvg_intrinsics(path,paths,[im.shape for im in images])
            self.assertEqual(loaded.view_intrinsics,cameras.view_intrinsics)
            for key in cameras.matrices:np.testing.assert_array_equal(loaded.matrices[key],cameras.matrices[key])
            scene=json.loads(path.read_text());scene['views'].pop();path.write_text(json.dumps(scene))
            with self.assertRaisesRegex(ValueError,'missing calibration'):
                sfm.read_openmvg_intrinsics(path,paths,[im.shape for im in images])
            scene['views'].append(scene['views'][0]);path.write_text(json.dumps(scene))
            with self.assertRaisesRegex(ValueError,'duplicate'):
                sfm.read_openmvg_intrinsics(path,paths,[im.shape for im in images])

class RadialCameraRegression(unittest.TestCase):
    def test_projection_and_inverse_match_opencv(self):
        rng=np.random.default_rng(91)
        xyz=np.c_[rng.uniform(-1.5,1.5,(100,2)),rng.uniform(3.,6.,100)]
        for coeff in ([.2],[-.18,.03,.004],[0.,0.,0.]):
            with self.subTest(coeff=coeff):
                K=sfm.RadialCamera(sfm.camera_matrix(700.,(600,900),(440.,305.)),coeff)
                expected,_=sfm.cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),np.asarray(K),sfm.opencv_distortion(K))
                actual=sfm.project_camera(K,xyz)
                np.testing.assert_allclose(actual,expected.reshape(-1,2),atol=1e-10)
                undistorted=sfm.undistort_pixels(K,actual)
                np.testing.assert_allclose(undistorted,xyz[:,:2]/xyz[:,2:]*700.+[440.,305.],atol=1e-8)
                np.testing.assert_array_equal(sfm.undistort_pixels(K,np.array([[440.,305.]])),[[440.,305.]])

    def scene(self):
        cameras,poses,_,graph,xyz=MultiCameraRegression().scene()
        cameras.distortion[7]=np.array([-.2,.04,.005])
        cameras.distortion[21]=np.array([.16])
        features=[]
        for v,(R,t) in poses.items():features.append((sfm.project_camera(cameras.camera(v),xyz@R.T+t),None))
        return cameras,poses,features,graph,xyz

    def test_radial_triangulation_resection_and_cleanup(self):
        cameras,poses,features,graph,xyz=self.scene()
        point,obs=sfm.triangulate_track(cameras,poses,graph.tracks[0],features,dict.fromkeys(poses,1.))
        np.testing.assert_allclose(point,xyz[0],atol=1e-9)
        self.assertEqual(len(obs),4)
        pose,mask,_,_=sfm.ac_resection(xyz,features[3][0],cameras.camera(3),cameras.shapes[3],100)
        self.assertTrue(mask.all())
        np.testing.assert_allclose(pose[0],poses[3][0],atol=1e-6)
        self.assertEqual(sfm.clean_structure(graph,cameras,poses,features)['removed_observations'],0)

    def test_radial_ba_derivatives_and_coefficient_recovery(self):
        from unittest.mock import patch
        cameras,poses,features,graph,xyz=self.scene()
        initial=cameras.copy();initial.distortion[7]+=np.array([.02,-.01,.001]);initial.distortion[21]+=.02
        solver=sfm.least_squares
        def inspect(fun,x,**kwargs):
            analytic=kwargs['jac'](x).toarray();numeric=np.empty_like(analytic)
            for j in range(len(x)):
                a=x.copy();b=x.copy();a[j]+=1e-6;b[j]-=1e-6
                numeric[:,j]=(fun(a)-fun(b))/2e-6
            np.testing.assert_allclose(analytic,numeric,rtol=5e-5,atol=5e-5)
            return solver(fun,x,**kwargs)
        with patch.object(sfm,'least_squares',side_effect=inspect):
            _,_,result,info=sfm.bundle_adjust(initial,poses,graph,features,max_nfev=150,optimize_distortion=True)
        self.assertTrue(info['success'],info)
        for k in (7,21):
            np.testing.assert_allclose(result.distortion[k],cameras.distortion[k],atol=2e-4)
            self.assertAlmostEqual(result.matrices[k][0,0],cameras.matrices[k][0,0],places=2)
        np.testing.assert_array_equal(initial.distortion[21],[.18])

    def test_fixed_coefficients_are_preserved_and_invalid_models_fail(self):
        cameras,poses,features,graph,_=self.scene()
        _,_,result,info=sfm.bundle_adjust(cameras,poses,graph,features)
        self.assertTrue(info['success'],info)
        for k in cameras.distortion:
            np.testing.assert_array_equal(result.distortion[k],cameras.distortion[k])
        K=sfm.camera_matrix(700.,(600,900))
        for coeff in ([.1,.2],[float('nan')]):
            with self.assertRaisesRegex(ValueError,'invalid radial'):
                sfm.CameraSet({0:K},{0:0},{0:(600,900)},{0:coeff})
        with self.assertRaisesRegex(ValueError,'not invertible'):
            sfm.undistort_pixels(sfm.RadialCamera(K,[-1.]),np.array([[1100.,300.]]))

    def test_mixed_model_export_import_preserves_radial_coefficients(self):
        import tempfile
        cameras,poses,features,graph,_=self.scene()
        paths=[Path(f'{v}.png') for v in range(5)]
        images=[np.zeros(cameras.shapes[v],np.uint8) for v in range(5)]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'scene.json'
            sfm.write_openmvg_json(path,folder,paths,images,cameras,poses,graph,features)
            result=sfm.read_openmvg_intrinsics(path,paths,[im.shape for im in images])
            for key in cameras.matrices:
                np.testing.assert_array_equal(result.distortion[key],cameras.distortion[key])
                np.testing.assert_array_equal(result.matrices[key],cameras.matrices[key])

class BrownCameraRegression(unittest.TestCase):
    def scene(self):
        cameras,poses,features,graph=PrincipalPointRegression().scene()
        cameras.distortion[21]=np.array([.08,-.01,.002])
        cameras.matrices.pop(99);cameras.distortion.pop(99);cameras.tangential.pop(99);cameras.models.pop(99)
        cameras.models[7]=cameras.models[21]='pinhole_brown_t2'
        cameras.tangential[7]=np.array([.002,-.001])
        cameras.tangential[21]=np.array([-.0015,.0025])
        xyz=np.asarray([graph.landmarks[k] for k in sorted(graph.landmarks)])
        features=[(sfm.project_camera(cameras.camera(v),xyz@R.T+t),None)
                  for v,(R,t) in poses.items()]
        return cameras,poses,features,graph,xyz

    def test_projection_and_inverse_match_opencv(self):
        rng=np.random.default_rng(314)
        K=sfm.RadialCamera(sfm.camera_matrix(700.,(600,900),(440.,305.)),
                           [-.18,.03,.004],[.002,-.003])
        xyz=np.c_[rng.uniform(-1.5,1.5,(100,2)),rng.uniform(3.,6.,100)]
        expected,_=sfm.cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),np.asarray(K),
                                         sfm.opencv_distortion(K))
        actual=sfm.project_camera(K,xyz)
        np.testing.assert_allclose(actual,expected.reshape(-1,2),atol=1e-10)
        np.testing.assert_allclose(sfm.undistort_pixels(K,actual),
                                   xyz[:,:2]/xyz[:,2:]*700.+[440.,305.],atol=1e-8)

    def test_brown_ba_jacobian_and_coefficient_recovery(self):
        from unittest.mock import patch
        cameras,poses,features,graph,xyz=self.scene()
        initial=cameras.copy()
        for key in (7,21):
            initial.distortion[key]+=np.array([.01,-.006,.001])
            initial.tangential[key]+=np.array([.001,-.0015])
        solver=sfm.least_squares
        def inspect(fun,x,**kwargs):
            analytic=kwargs['jac'](x).toarray();numeric=np.empty_like(analytic)
            for j in range(len(x)):
                a=x.copy();b=x.copy();a[j]+=1e-6;b[j]-=1e-6
                numeric[:,j]=(fun(a)-fun(b))/2e-6
            np.testing.assert_allclose(analytic,numeric,rtol=5e-5,atol=5e-5)
            return solver(fun,x,**kwargs)
        with patch.object(sfm,'least_squares',side_effect=inspect):
            _,_,result,info=sfm.bundle_adjust(initial,poses,graph,features,
                                               optimize_distortion=True,max_nfev=120)
        self.assertTrue(info['success'],info)
        for key in (7,21):
            np.testing.assert_allclose(result.distortion[key],cameras.distortion[key],atol=3e-4)
            np.testing.assert_allclose(result.tangential[key],cameras.tangential[key],atol=3e-4)

    def test_openmvg_roundtrip_preserves_brown_model(self):
        import tempfile
        cameras,poses,features,graph,_=self.scene()
        paths=[Path(f'{v}.png') for v in range(8)]
        images=[np.zeros(cameras.shapes[v],np.uint8) for v in range(8)]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'scene.json'
            sfm.write_openmvg_json(path,folder,paths,images,cameras,poses,graph,features)
            result=sfm.read_openmvg_intrinsics(path,paths,[im.shape for im in images])
        for key in (7,21):
            self.assertEqual(result.models[key],'pinhole_brown_t2')
            np.testing.assert_allclose(result.distortion[key],cameras.distortion[key])
            np.testing.assert_allclose(result.tangential[key],cameras.tangential[key])


class FisheyeCameraRegression(unittest.TestCase):
    def test_projection_and_inverse_match_opencv(self):
        rng=np.random.default_rng(442)
        coeff=[-.054,.014,.006,.011]
        K=sfm.RadialCamera(sfm.camera_matrix(1000.,(1000,1000),(500.,500.)),coeff,model='fisheye')
        xyz=np.c_[rng.uniform(-1.0,1.0,(100,2)),rng.uniform(3.,6.,100)]
        expected,_=sfm.cv2.fisheye.projectPoints(xyz.reshape(-1,1,3),np.zeros(3),np.zeros(3),
                                                 np.asarray(K),np.asarray(coeff))
        np.testing.assert_allclose(sfm.project_camera(K,xyz),expected.reshape(-1,2),atol=1e-10)
        np.testing.assert_allclose(sfm.undistort_pixels(K,sfm.project_camera(K,xyz)),
                                   xyz[:,:2]/xyz[:,2:]*1000.+500.,atol=1e-8)

    def test_fisheye_ba_jacobian_and_json_roundtrip(self):
        rng=np.random.default_rng(448);xyz=rng.uniform([-1.,-1.,4.],[1.,1.,8.],(40,3))
        shapes={v:(1000,1000) for v in range(5)}
        cameras=sfm.CameraSet({7:sfm.camera_matrix(1000.,(1000,1000),(500.,500.))},
                              dict.fromkeys(range(5),7),shapes,{7:[-.054,.014,.006,.011]},
                              models={7:'fisheye'})
        poses={v:(sfm.Rotation.from_rotvec([0.,.08*v,0.]).as_matrix(),[-.5*v,0.,0.]) for v in range(5)}
        features=[(sfm.project_camera(cameras.camera(v),xyz@R.T+t),None) for v,(R,t) in poses.items()]
        graph=sfm.TrackGraph({(v,v+1):np.c_[np.arange(len(xyz)),np.arange(len(xyz))] for v in range(4)})
        for k,X in enumerate(xyz):graph.set_landmark(k,X,dict.fromkeys(poses,k))
        initial=cameras.copy();initial.distortion[7]+=np.array([.002,-.001,.001,-.0005])
        from unittest.mock import patch
        solver=sfm.least_squares
        def inspect(fun,x,**kwargs):
            analytic=kwargs['jac'](x).toarray();numeric=np.empty_like(analytic)
            for j in range(len(x)):
                a=x.copy();b=x.copy();a[j]+=1e-6;b[j]-=1e-6
                numeric[:,j]=(fun(a)-fun(b))/2e-6
            np.testing.assert_allclose(analytic,numeric,rtol=7e-5,atol=7e-5)
            return solver(fun,x,**kwargs)
        with patch.object(sfm,'least_squares',side_effect=inspect):
            _,_,result,info=sfm.bundle_adjust(initial,poses,graph,features,optimize_distortion=True,max_nfev=100)
        self.assertTrue(info['success'],info)
        np.testing.assert_allclose(result.distortion[7],cameras.distortion[7],atol=3e-4)
        pose,mask,_,_=sfm.ac_resection(xyz,features[4][0],cameras.camera(4),shapes[4],100)
        self.assertTrue(mask.all());np.testing.assert_allclose(pose[0],poses[4][0],atol=1e-5)
        np.testing.assert_allclose(pose[1],poses[4][1],atol=1e-5)
        import tempfile
        paths=[Path(f'{v}.png') for v in range(5)];images=[np.zeros(shapes[v],np.uint8) for v in range(5)]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'scene.json';sfm.write_openmvg_json(path,folder,paths,images,cameras,poses,graph,features)
            loaded=sfm.read_openmvg_intrinsics(path,paths,[im.shape for im in images])
        self.assertEqual(loaded.models[7],'fisheye');np.testing.assert_allclose(loaded.distortion[7],cameras.distortion[7])


class SphericalCameraRegression(unittest.TestCase):
    def scene(self):
        rng=np.random.default_rng(904);directions=rng.normal(size=(120,3));directions/=np.linalg.norm(directions,axis=1)[:,None]
        xyz=directions*rng.uniform(4.,10.,(120,1));R=sfm.Rotation.from_rotvec([.06,.18,-.03]).as_matrix();t=np.array([-.8,.04,.12])
        shape=(500,1000);K1=sfm.CameraSet({0:sfm.camera_matrix(1000/(2*np.pi),shape,(500,250))},{0:0},{0:shape},models={0:'spherical'}).camera(0)
        K2=sfm.CameraSet({1:sfm.camera_matrix(1000/(2*np.pi),shape,(500,250))},{1:1},{1:shape},models={1:'spherical'}).camera(1)
        b1=xyz/np.linalg.norm(xyz,axis=1)[:,None];q2=xyz@R.T+t;b2=q2/np.linalg.norm(q2,axis=1)[:,None]
        p1=sfm.project_camera(K1,xyz);p2=sfm.project_camera(K2,q2)
        return xyz,R,t,K1,K2,b1,b2,p1,p2

    def test_bearing_essential_pose_and_triangulation(self):
        xyz,R,t,K1,K2,b1,b2,p1,p2=self.scene()
        E=sfm.fit_bearing_essential(b1,b2)
        self.assertLess(np.median(sfm.bearing_sampson(E,b1,b2)),1e-10)
        recovered_R,recovered_t,mask,recovered_xyz=sfm.decompose_bearing_essential(E,b1,b2)
        self.assertEqual(mask.sum(),len(xyz))
        np.testing.assert_allclose(recovered_R,R,atol=1e-7)
        self.assertGreater(np.dot(recovered_t,t),0.)
        np.testing.assert_allclose(recovered_xyz,xyz/np.linalg.norm(t),atol=1e-7)
        triangulated=sfm.triangulate((K1,K2),((np.eye(3),np.zeros(3)),(R,t)),(p1,p2))
        np.testing.assert_allclose(triangulated,xyz,atol=1e-7)
        self.assertTrue(sfm.filter_triangulated((K1,K2),(np.eye(3),np.zeros(3)),(R,t),triangulated,p1,p2).all())
        R1=sfm.Rotation.from_rotvec([-.08,.11,.03]).as_matrix();t1=np.array([.4,-.2,.1])
        R2=R@R1;t2=t+R@t1
        pixels1=sfm.project_camera(K1,xyz@R1.T+t1);pixels2=sfm.project_camera(K2,xyz@R2.T+t2)
        reconstructed=sfm.triangulate((K1,K2),((R1,t1),(R2,t2)),(pixels1,pixels2))
        np.testing.assert_allclose(reconstructed,xyz,atol=1e-7)

    def test_ac_bearing_estimator_rejects_epipolar_outliers(self):
        _,_,_,_,_,b1,b2,_,_=self.scene();rng=np.random.default_rng(905)
        bad=rng.choice(len(b2),30,replace=False);b2[bad]=rng.normal(size=(len(bad),3));b2[bad]/=np.linalg.norm(b2[bad],axis=1)[:,None]
        E,mask,score=sfm.ac_spherical_essential(b1,b2,(500,1000),iterations=400)
        self.assertIsNotNone(E);self.assertLess(score,0.)
        self.assertGreaterEqual(mask.sum(),86)
        self.assertLessEqual(int(mask[bad].sum()),2)

    def test_bearing_space_pnp_handles_full_sphere_and_outliers(self):
        xyz,_,_,K,_,_,_,_,_=self.scene();R=sfm.Rotation.from_rotvec([.14,-.22,.08]).as_matrix();t=np.array([-.5,.2,.3])
        pixels=sfm.project_camera(K,xyz@R.T+t);rng=np.random.default_rng(906);bad=rng.choice(len(xyz),20,replace=False)
        pixels[bad]=np.c_[rng.uniform(0,1000,len(bad)),rng.uniform(0,500,len(bad))]
        pose,mask,score,_=sfm.ac_resection(xyz,pixels,K,(500,1000),iterations=500)
        self.assertIsNotNone(pose);self.assertLess(score,0.);self.assertGreaterEqual(mask.sum(),98)
        np.testing.assert_allclose(pose[0],R,atol=1e-5);np.testing.assert_allclose(pose[1],t,atol=1e-4)

    def test_spherical_residual_wraps_seam_and_rejects_antipodal_ray(self):
        _,_,_,K,_,_,_,_,_=self.scene()
        xyz=np.array([[.001,0.,-5.]])
        pixels=sfm.project_camera(K,xyz);pixels[:,0]-=1000.
        errors=sfm.resection_errors(K,(np.eye(3),np.zeros(3)),xyz,pixels)
        np.testing.assert_allclose(errors,0.,atol=1e-10)
        antipodal=sfm.project_camera(K,-xyz)
        rejected=sfm.filter_triangulated((K,K),(np.eye(3),np.zeros(3)),
                                        (np.eye(3),np.zeros(3)),xyz,pixels,antipodal)
        self.assertFalse(rejected.any())

    def test_unrelated_spherical_bearings_have_no_significant_model(self):
        rng=np.random.default_rng(918);b1=rng.normal(size=(120,3));b2=rng.normal(size=(120,3))
        b1/=np.linalg.norm(b1,axis=1)[:,None];b2/=np.linalg.norm(b2,axis=1)[:,None]
        model,mask,_=sfm.ac_spherical_essential(b1,b2,(500,1000),iterations=400)
        self.assertIsNone(model);self.assertFalse(mask.any())

    def test_spherical_bundle_adjustment_jacobian_and_refinement(self):
        from unittest.mock import patch
        rng=np.random.default_rng(907);directions=rng.normal(size=(45,3));directions/=np.linalg.norm(directions,axis=1)[:,None]
        xyz=directions*rng.uniform(4.,9.,(45,1));shape=(500,1000);views=range(5)
        matrices={v:sfm.camera_matrix(1000/(2*np.pi),shape,(500,250)) for v in views}
        cameras=sfm.CameraSet(matrices,dict.fromkeys(views,0),{v:shape for v in views},models={v:'spherical' for v in views})
        true_poses={};initial_poses={}
        for v in views:
            R=sfm.Rotation.from_rotvec([.08*v,.12*np.sin(v),-.04*v]).as_matrix();center=np.array([.35*v,.1*np.sin(v),.08*v*v]);t=-R@center
            true_poses[v]=(R,t)
            if v==0:initial_poses[v]=(R,t)
            else:initial_poses[v]=(sfm.Rotation.from_rotvec([.004,-.003,.002]).as_matrix()@R,t+np.array([.015,-.01,.008]))
        features=[(sfm.project_camera(cameras.camera(v),xyz@R.T+t),None) for v,(R,t) in true_poses.items()]
        graph=sfm.TrackGraph({(v,v+1):np.c_[np.arange(len(xyz)),np.arange(len(xyz))] for v in range(4)})
        for k,X in enumerate(xyz):graph.set_landmark(k,X+rng.normal(0,.01,3),dict.fromkeys(views,k))
        solver=sfm.least_squares
        def inspect(fun,x,**kwargs):
            analytic=kwargs['jac'](x).toarray();numeric=np.empty_like(analytic)
            for j in range(len(x)):
                a=x.copy();b=x.copy();a[j]+=1e-6;b[j]-=1e-6
                numeric[:,j]=(fun(a)-fun(b))/2e-6
            np.testing.assert_allclose(analytic,numeric,rtol=2e-4,atol=2e-4)
            return solver(fun,x,**kwargs)
        with patch.object(sfm,'least_squares',side_effect=inspect):
            _,_,result,info=sfm.bundle_adjust(cameras,initial_poses,graph,features,max_nfev=100)
        self.assertTrue(info['success'],info)
        self.assertLess(info['cost'],1.)
        np.testing.assert_allclose(result.matrices[0],cameras.matrices[0])

    def test_openmvg_projection_bearings_and_json_roundtrip(self):
        import json, tempfile
        shapes={v:(500,1000) for v in range(3)}
        camera_set=sfm.CameraSet({4:sfm.camera_matrix(1000/(2*np.pi),(500,1000),(500,250))},
                                 dict.fromkeys(range(3),4),shapes,models={4:'spherical'})
        camera=camera_set.camera(0)
        rays=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.],[0.,-1.,0.]])
        pixels=sfm.project_camera(camera,rays)
        np.testing.assert_allclose(pixels,[[500,250],[750,250],[500,500],[250,250],[500,0]],atol=1e-10)
        bearings=sfm.bearing_from_pixels(camera,pixels)
        np.testing.assert_allclose(bearings,rays,atol=1e-12)
        with self.assertRaisesRegex(ValueError,'3D bearings'):
            sfm.undistort_pixels(camera,pixels)
        paths=[Path(f'{v}.png') for v in range(3)];images=[np.zeros(shapes[v],np.uint8) for v in range(3)]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'scene.json'
            sfm.write_openmvg_json(path,folder,paths,images,camera_set,{},sfm.TrackGraph({}),[(np.empty((0,2)),None)]*3)
            scene=json.loads(path.read_text());self.assertEqual(scene['intrinsics'][0]['value']['polymorphic_name'],'spherical')
            self.assertEqual(scene['intrinsics'][0]['value']['ptr_wrapper']['data'],
                             {'value0':{'width':1000,'height':500}})
            loaded=sfm.read_openmvg_intrinsics(path,paths,[image.shape for image in images])
        self.assertEqual(loaded.models[4],'spherical')
        np.testing.assert_allclose(sfm.bearing_from_pixels(loaded.camera(0),pixels),rays,atol=1e-12)


class PrincipalPointRegression(unittest.TestCase):
    def scene(self, radial=True):
        rng=np.random.default_rng(2026)
        xyz=rng.uniform([-2.,-1.5,4.],[2.,1.5,10.],(70,3))
        shapes={v:((800,1200) if v%2==0 else (1000,1400)) for v in range(8)}
        cameras=sfm.CameraSet({7:sfm.camera_matrix(800.,(800,1200),(590.,415.)),
                              21:sfm.camera_matrix(1000.,(1000,1400),(720.,490.)),
                              99:sfm.camera_matrix(500.,(400,600))},
                             {v:(7 if v%2==0 else 21) for v in range(8)},shapes,
                             {7:[-.12,.02,.003],21:[.08]} if radial else None)
        poses={}
        for v in range(8):
            R=sfm.Rotation.from_rotvec(rng.uniform(-.25,.25,3)).as_matrix()
            center=rng.uniform([-2.,-1.,-.5],[2.,1.,.5])
            poses[v]=(R,-R@center)
        features=[(sfm.project_camera(cameras.camera(v),xyz@R.T+t),None) for v,(R,t) in poses.items()]
        ids=np.arange(len(xyz));graph=sfm.TrackGraph({(v,v+1):np.c_[ids,ids] for v in range(7)})
        for k,X in enumerate(xyz):graph.set_landmark(k,X,dict.fromkeys(poses,k))
        return cameras,poses,features,graph

    def test_joint_intrinsic_jacobian_and_recovery(self):
        from unittest.mock import patch
        cameras,poses,features,graph=self.scene()
        initial=cameras.copy()
        for k in (7,21):
            initial.matrices[k][:2,2]+=[5.,-4.]
            initial.matrices[k][0,0]*=1.01;initial.matrices[k][1,1]*=1.01
            initial.distortion[k][0]+=.01
        solver=sfm.least_squares
        def inspect(fun,x,**kwargs):
            jac=kwargs['jac'](x).toarray();numeric=np.empty_like(jac)
            for j in range(len(x)):
                a=x.copy();b=x.copy();a[j]+=1e-5;b[j]-=1e-5
                numeric[:,j]=(fun(a)-fun(b))/2e-5
            np.testing.assert_allclose(jac,numeric,atol=3e-5,rtol=3e-5)
            return solver(fun,x,**kwargs)
        with patch.object(sfm,'least_squares',side_effect=inspect):
            _,_,result,info=sfm.bundle_adjust(initial,poses,graph,features,
                optimize_distortion=True,optimize_principal_point=True)
        self.assertTrue(info['success'],info)
        for k in (7,21):
            np.testing.assert_allclose(result.matrices[k],cameras.matrices[k],atol=.002)
            np.testing.assert_allclose(result.distortion[k],cameras.distortion[k],atol=2e-4)
            np.testing.assert_array_equal(initial.matrices[k][:2,2],cameras.matrices[k][:2,2]+[5.,-4.])
        np.testing.assert_array_equal(result.matrices[99],cameras.matrices[99])

    def test_principal_only_keeps_focal_and_distortion_fixed(self):
        cameras,poses,features,graph=self.scene()
        initial=cameras.copy()
        for k in (7,21):initial.matrices[k][:2,2]+=[4.,-3.]
        _,_,result,info=sfm.bundle_adjust(initial,poses,graph,features,
            optimize_focal=False,optimize_principal_point=True)
        self.assertTrue(info['success'],info)
        for k in cameras.matrices:
            np.testing.assert_allclose(result.matrices[k],cameras.matrices[k],atol=.001)
            np.testing.assert_array_equal(result.distortion[k],cameras.distortion[k])

    def test_default_principal_is_fixed(self):
        cameras,poses,features,graph=self.scene()
        _,_,result,info=sfm.bundle_adjust(cameras,poses,graph,features,optimize_distortion=True)
        self.assertTrue(info['success'],info)
        for k in cameras.matrices:
            np.testing.assert_array_equal(result.matrices[k][:2,2],cameras.matrices[k][:2,2])

    def test_legacy_shared_matrix_and_refinement_propagate_principal_option(self):
        K,poses,features,graph=BundleAdjustmentRegression().scene()
        initial=K.copy();initial[:2,2]+=[2.,-1.]
        _,result,info=sfm.refine_structure(initial,poses,graph,features,
            optimize_focal=False,optimize_principal_point=True)
        self.assertTrue(info['success'],info)
        np.testing.assert_allclose(result[:2,2],K[:2,2],atol=.01)
        np.testing.assert_array_equal(initial[:2,2],K[:2,2]+[2.,-1.])


if __name__ == '__main__':
    unittest.main()

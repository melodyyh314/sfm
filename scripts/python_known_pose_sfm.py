#!/usr/bin/env python3
"""Reconstruct structure with fixed OpenMVG camera calibration and poses."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

import python_ac_sfm as sfm


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('images',type=Path)
    ap.add_argument('scene',type=Path,help='OpenMVG JSON with calibrated views and known extrinsics')
    ap.add_argument('output',type=Path)
    ap.add_argument('--features',type=int,default=12000)
    ap.add_argument('--match-ratio',type=float,default=.6)
    ap.add_argument('--pair-window',type=int,default=10,help='0 matches every pair')
    ap.add_argument('--max-error',type=float,default=4.)
    ap.add_argument('--max-evaluations',type=int,default=150)
    args=ap.parse_args()
    if min(args.features,args.max_evaluations)<1 or args.pair_window<0:
        ap.error('features and evaluations must be positive; pair window must be nonnegative')
    if not 0<args.match_ratio<1 or not np.isfinite(args.max_error) or args.max_error<=0:
        ap.error('match ratio must be in (0,1); max error must be finite and positive')
    started=time.perf_counter()
    paths,images=sfm.load_images(args.images)
    cameras=sfm.read_openmvg_intrinsics(args.scene,paths,[im.shape for im in images])
    poses=sfm.read_openmvg_poses(args.scene,paths)
    if len(poses)<2:ap.error('at least two known camera poses are required')
    features=sfm.extract(images,args.features)
    candidates=None if not args.pair_window else [(i,j) for i in range(len(paths))
        for j in range(i+1,min(len(paths),i+args.pair_window+1))]
    matches=sfm.match_all(features,args.match_ratio,candidates)
    raw_pairs=len(matches)
    # Known poses provide the epipolar model directly, including mixed models.
    filtered={}
    for (a,b),pair in matches.items():
        if not len(pair):continue
        camera1=sfm.view_camera(cameras,a);camera2=sfm.view_camera(cameras,b)
        p1=features[a][0][pair[:,0]];p2=features[b][0][pair[:,1]]
        R1,t1=poses[a];R2,t2=poses[b]
        rotation=R2@R1.T;translation=t2-rotation@t1
        if np.linalg.norm(translation)<1e-10:continue
        essential=sfm.skew(translation/np.linalg.norm(translation))@rotation
        bearing1=sfm.bearing_from_pixels(camera1,p1);bearing2=sfm.bearing_from_pixels(camera2,p2)
        # Convert the pixel cutoff to a conservative angular limit for both views.
        scales=[max(camera.image_shape)/(2*np.pi) if camera.model=='spherical' else camera[0,0]
                for camera in (camera1,camera2)]
        limit=args.max_error/min(scales)
        keep=sfm.bearing_epipolar_angle(essential,bearing1,bearing2)<=limit
        if np.sum(keep)>=2:filtered[a,b]=pair[keep]
    graph=sfm.TrackGraph(filtered)
    sfm.grow_tracks(graph,cameras,poses,features,dict.fromkeys(poses,args.max_error))
    if not graph.landmarks:raise RuntimeError('no tracks triangulate with the supplied camera poses')
    result=sfm.refine_known_structure(cameras,poses,graph,features,args.max_error,args.max_evaluations)
    args.output.mkdir(parents=True,exist_ok=True)
    sfm.write_openmvg_json(args.output/'sfm_data.json',args.images,paths,images,cameras,poses,graph,features)
    sfm.write_ply(args.output/'cloud.ply',graph.points(),sfm.sample_point_colors(paths,graph,features))
    errors=[sfm.resection_errors(cameras.camera(v),poses[v],graph.landmarks[key][None],
             features[v][0][f:f+1])[0] for key,obs in graph.active.items() for v,f in obs.items()]
    status={'method':'Python structure reconstruction with fixed known camera poses and intrinsics',
            'input_scene':str(args.scene),'registered_cameras':len(poses),'landmarks':len(graph.landmarks),
            'observations':len(errors),'raw_matched_pairs':raw_pairs,'filtered_pairs':len(filtered),
            'reprojection_rmse_px':float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            'poses_optimized':False,'intrinsics_optimized':False,'refinement':result,
            'elapsed_seconds':time.perf_counter()-started}
    (args.output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status,indent=2),flush=True)


if __name__=='__main__':main()

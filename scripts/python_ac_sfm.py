#!/usr/bin/env python3
"""Standalone Python incremental SfM prototype; does not use OpenMVG.

Uses OpenCV for SIFT and linear algebra primitives, NumPy for geometry and
SciPy for optional numerical optimization. The AC-RANSAC scoring, model
selection and incremental reconstruction orchestration are implemented here.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.special import gammaln
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix


def normalize(points):
    mean = points.mean(axis=0)
    scale = np.sqrt(2.0) / max(np.linalg.norm(points - mean, axis=1).mean(), 1e-12)
    T = np.array([[scale, 0, -scale * mean[0]], [0, scale, -scale * mean[1]], [0, 0, 1.]])
    p = np.c_[points, np.ones(len(points))] @ T.T
    return p[:, :2], T


def fit_fundamental(p1, p2):
    a, T1 = normalize(p1); b, T2 = normalize(p2)
    x, y = a.T; u, v = b.T
    A = np.c_[u*x, u*y, u, v*x, v*y, v, x, y, np.ones(len(x))]
    # Eight rows need the ninth right singular vector. Overdetermined fits
    # only need the reduced SVD (avoid allocating a quadratic left matrix).
    _, _, vt = np.linalg.svd(A, full_matrices=len(A)<9)
    F = vt[-1].reshape(3, 3)
    U, s, Vt = np.linalg.svd(F); s[-1] = 0
    F = U @ np.diag(s) @ Vt
    F = T2.T @ F @ T1
    return F / max(np.linalg.norm(F), 1e-15)


def fit_fundamental_batch(points1, points2):
    """Fit one normalized eight-point F matrix for each sample in a batch."""
    mean1=points1.mean(axis=1);mean2=points2.mean(axis=1)
    scale1=np.sqrt(2.)/np.maximum(np.linalg.norm(points1-mean1[:,None,:],axis=2).mean(axis=1),1e-12)
    scale2=np.sqrt(2.)/np.maximum(np.linalg.norm(points2-mean2[:,None,:],axis=2).mean(axis=1),1e-12)
    normalized1=(points1-mean1[:,None,:])*scale1[:,None,None]
    normalized2=(points2-mean2[:,None,:])*scale2[:,None,None]
    x,y=normalized1[:,:,0],normalized1[:,:,1]
    u,v=normalized2[:,:,0],normalized2[:,:,1]
    ones=np.ones_like(x)
    design=np.stack((u*x,u*y,u,v*x,v*y,v,x,y,ones),axis=2)
    _,_,vt=np.linalg.svd(design,full_matrices=True)
    matrices=vt[:,-1,:].reshape(-1,3,3)
    U,s,Vt=np.linalg.svd(matrices)
    s[:,-1]=0.
    matrices=(U*s[:,None,:])@Vt
    T1=np.zeros((len(points1),3,3));T2=np.zeros_like(T1)
    T1[:,0,0]=T1[:,1,1]=scale1;T2[:,0,0]=T2[:,1,1]=scale2
    T1[:,0,2]=-scale1*mean1[:,0];T1[:,1,2]=-scale1*mean1[:,1]
    T2[:,0,2]=-scale2*mean2[:,0];T2[:,1,2]=-scale2*mean2[:,1]
    T1[:,2,2]=T2[:,2,2]=1.
    matrices=np.swapaxes(T2,1,2)@matrices@T1
    norms=np.linalg.norm(matrices,axis=(1,2))
    return matrices/np.maximum(norms[:,None,None],1e-15)


def sampson(F, p1, p2):
    x1 = np.c_[p1, np.ones(len(p1))]; x2 = np.c_[p2, np.ones(len(p2))]
    Fx1 = x1 @ F.T; Ftx2 = x2 @ F
    e = np.sum(x2 * Fx1, axis=1)
    return np.sqrt(e*e / (Fx1[:,0]**2 + Fx1[:,1]**2 + Ftx2[:,0]**2 + Ftx2[:,1]**2 + 1e-15))


def sampson_batch(F, p1, p2):
    """Compute Sampson errors for a batch of F matrices against one pair."""
    x1=np.c_[p1,np.ones(len(p1))];x2=np.c_[p2,np.ones(len(p2))]
    Fx1=np.einsum('bij,nj->bni',F,x1,optimize=True)
    Ftx2=np.einsum('bji,nj->bni',F,x2,optimize=True)
    numerator=np.einsum('ni,bni->bn',x2,Fx1,optimize=True)
    denominator=Fx1[:,:,0]**2+Fx1[:,:,1]**2+Ftx2[:,:,0]**2+Ftx2[:,:,1]**2
    return np.sqrt(numerator**2/np.maximum(denominator,1e-15))


def fit_bearing_essential(b1, b2):
    """Fit an essential matrix directly to unit spherical-camera bearings."""
    A=np.einsum('ni,nj->nij',b2,b1).reshape(-1,9)
    _,_,vt=np.linalg.svd(A,full_matrices=len(A)<9)
    E=vt[-1].reshape(3,3);u,s,vt=np.linalg.svd(E)
    if np.linalg.det(u@vt)<0:vt[-1]*=-1
    value=.5*(s[0]+s[1])
    return u@np.diag([value,value,0.])@vt


def bearing_sampson(E, b1, b2):
    l2=b1@E.T;l1=b2@E
    error=np.sum(b2*l2,axis=1)
    g1=l1-np.sum(l1*b1,axis=1)[:,None]*b1
    g2=l2-np.sum(l2*b2,axis=1)[:,None]*b2
    return np.sqrt(error*error/(np.sum(g1*g1,axis=1)+np.sum(g2*g2,axis=1)+1e-15))


def bearing_epipolar_angle(E,b1,b2):
    """Maximum distance to the two epipolar great circles, in radians."""
    l2=b1@E.T;l1=b2@E;n1=np.linalg.norm(l1,axis=1);n2=np.linalg.norm(l2,axis=1)
    e=np.abs(np.sum(b2*l2,axis=1))
    a=np.arcsin(np.clip(e/np.maximum(n1,1e-15),0.,1.))
    b=np.arcsin(np.clip(e/np.maximum(n2,1e-15),0.,1.))
    return np.where((n1>1e-12)&(n2>1e-12),np.maximum(a,b),np.pi/2.)


def triangulate_bearings(b1, b2, pose2):
    """Triangulate matching unit bearings in camera 1 coordinates."""
    R,t=pose2;b1=np.asarray(b1,dtype=float).reshape(-1,3);b2=np.asarray(b2,dtype=float).reshape(-1,3)
    output=np.full((len(b1),3),np.nan)
    for i,(a,b) in enumerate(zip(b1,b2)):
        A=np.vstack((skew(a),skew(b)@R));rhs=np.r_[np.zeros(3),-skew(b)@t]
        try:output[i]=np.linalg.lstsq(A,rhs,rcond=None)[0]
        except np.linalg.LinAlgError:pass
    return output


def decompose_bearing_essential(E, b1, b2):
    """Choose an essential decomposition by positive distance along both rays."""
    u,_,vt=np.linalg.svd(E)
    if np.linalg.det(u@vt)<0:vt[-1]*=-1
    W=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    candidates=[]
    for R in (u@W@vt,u@W.T@vt):
        if np.linalg.det(R)<0:R=-R
        t=u[:,2];t=t/max(np.linalg.norm(t),1e-15)
        for direction in (t,-t):
            xyz=triangulate_bearings(b1,b2,(R,direction))
            positive=(np.sum(xyz*b1,axis=1)>1e-8)&(np.sum((xyz@R.T+direction)*b2,axis=1)>1e-8)
            candidates.append((int(positive.sum()),R,direction,positive,xyz))
    _,R,t,mask,xyz=max(candidates,key=lambda c:c[0])
    return R,t,mask,xyz


def fit_homography(p1, p2):
    a,T1=normalize(p1); b,T2=normalize(p2)
    rows=[]
    for (x,y),(u,v) in zip(a,b):
        rows.extend(([-x,-y,-1,0,0,0,u*x,u*y,u], [0,0,0,-x,-y,-1,v*x,v*y,v]))
    _,_,vt=np.linalg.svd(np.asarray(rows),full_matrices=len(rows)<9)
    H=np.linalg.inv(T2)@vt[-1].reshape(3,3)@T1
    return H/(H[2,2] if abs(H[2,2])>1e-12 else np.linalg.norm(H))


def homography_error(H,p1,p2):
    x1=np.c_[p1,np.ones(len(p1))]; x2=np.c_[p2,np.ones(len(p2))]
    try: Hi=np.linalg.inv(H)
    except np.linalg.LinAlgError: return np.full(len(p1),np.inf)
    q2=(H@x1.T).T; q1=(Hi@x2.T).T
    q2=q2[:,:2]/np.where(np.abs(q2[:,2:])<1e-12,1e-12,q2[:,2:])
    q1=q1[:,:2]/np.where(np.abs(q1[:,2:])<1e-12,1e-12,q1[:,2:])
    return np.sqrt((np.sum((q2-p2)**2,axis=1)+np.sum((q1-p1)**2,axis=1))/2)


def nfa_log_combinations(n, min_support):
    """Precompute the support-count term shared by RANSAC hypotheses."""
    k=np.arange(min_support+1,n+1,dtype=float)
    return (gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)
            +gammaln(k+1)-gammaln(min_support+1)
            -gammaln(k-min_support+1))/np.log(10.)


def best_nfa_threshold(sorted_errors, min_support, iterations, area, error_power, area_factor,
                       log_combinations=None):
    """Evaluate all support thresholds in one vectorized NFA calculation."""
    n=len(sorted_errors)
    k=np.arange(min_support+1,n+1,dtype=float)
    eps=np.maximum(sorted_errors[min_support:n],1e-12)
    log_alpha0=np.log10(area_factor/max(area,1.))
    log_alpha=log_alpha0+error_power*np.log10(eps)
    if log_combinations is None:
        log_combinations=nfa_log_combinations(n,min_support)
    log_tests=np.log10(max(iterations*(n-min_support),1))
    scores=log_tests+(k-min_support)*log_alpha+log_combinations
    index=int(np.argmin(scores))
    return float(scores[index]),float(eps[index])


def ac_homography(p1,p2,iterations=1200):
    n=len(p1)
    if n<=4: return None,np.zeros(n,bool),float('inf')
    rng=np.random.default_rng(8128+n); area=max(np.ptp(p1[:,0])*np.ptp(p1[:,1]),1.)
    log_combinations=nfa_log_combinations(n,4)
    best=(float('inf'),None,None)
    for _ in range(iterations):
        idx=rng.choice(n,4,replace=False)
        try: H=fit_homography(p1[idx],p2[idx])
        except np.linalg.LinAlgError: continue
        d=np.sort(homography_error(H,p1,p2))
        score,eps=best_nfa_threshold(d,4,iterations,area,2.,np.pi,log_combinations)
        if score<best[0]: best=(score,H,eps)
    if best[1] is None or best[0]>=0: return None,np.zeros(n,bool),float('inf')
    try:
        mask=homography_error(best[1],p1,p2)<=best[2]
        if mask.sum()<8: return None,np.zeros(n,bool),float('inf')
        H=fit_homography(p1[mask],p2[mask])
        d=homography_error(H,p1,p2)
        return H,d<=best[2],best[0]
    except np.linalg.LinAlgError: return best[1],homography_error(best[1],p1,p2)<=best[2],best[0]


def ac_fundamental(p1, p2, iterations=2500):
    """Eight-point a-contrario RANSAC; selects by NFA, not a fixed pixel cutoff."""
    n = len(p1)
    if n <= 8: return None, np.zeros(n, bool), float('inf')
    rng = np.random.default_rng(2012 + n)
    best = (float('inf'), None, None)
    area = max(np.ptp(p1[:,0])*np.ptp(p1[:,1]), np.ptp(p2[:,0])*np.ptp(p2[:,1]), 1.)
    diagonal=max(float(np.linalg.norm(np.ptp(p1,axis=0))),float(np.linalg.norm(np.ptp(p2,axis=0))),1.)
    log_combinations=nfa_log_combinations(n,8)
    batch_size=32
    for start in range(0,iterations,batch_size):
        count=min(batch_size,iterations-start)
        samples=np.asarray([rng.choice(n,8,replace=False) for _ in range(count)])
        try:
            models=fit_fundamental_batch(p1[samples],p2[samples])
            residuals=sampson_batch(models,p1,p2)
        except np.linalg.LinAlgError:
            # Retain a scalar fallback for rare ill-conditioned batches.
            models=[]; residuals=[]
            for idx in samples:
                try:
                    model=fit_fundamental(p1[idx],p2[idx])
                    models.append(model);residuals.append(sampson(model,p1,p2))
                except np.linalg.LinAlgError:
                    models.append(None);residuals.append(None)
        for F,d in zip(models,residuals):
            if F is None:continue
            d=np.sort(d)
            # NFA: number of tests times binomial support probability.
            # Epipolar residuals are point-to-line errors; their probability is
            # proportional to threshold times image diagonal / image area.
            log_nfa,eps=best_nfa_threshold(d,8,iterations,area,1.,2.*diagonal,log_combinations)
            if log_nfa<best[0]: best=(log_nfa,F,eps)
    if best[1] is None or best[0]>=0: return None, np.zeros(n, bool), float('inf')
    try:
        mask=sampson(best[1],p1,p2)<=best[2]
        if mask.sum()<16: return None,np.zeros(n,bool),float('inf')
        F=fit_fundamental(p1[mask],p2[mask])
        return F,sampson(F,p1,p2)<=best[2],best[0]
    except np.linalg.LinAlgError: return best[1],sampson(best[1],p1,p2)<=best[2],best[0]


def ac_spherical_essential(b1,b2,image_shape,iterations=2500,second_shape=None):
    """A-contrario epipolar fitting in bearing space, scored in spherical pixels."""
    n=len(b1)
    if n<=8:return None,np.zeros(n,bool),float('inf')
    rng=np.random.default_rng(811+n);best=(float('inf'),None,None)
    second_shape=image_shape if second_shape is None else second_shape
    scale=(max(image_shape)+max(second_shape))/(4*np.pi)
    area=float(np.sqrt(np.prod(image_shape)*np.prod(second_shape)))
    log_combinations=nfa_log_combinations(n,8)
    for _ in range(iterations):
        idx=rng.choice(n,8,replace=False)
        try:E=fit_bearing_essential(b1[idx],b2[idx])
        except np.linalg.LinAlgError:continue
        errors=np.sort(bearing_epipolar_angle(E,b1,b2)*scale)
        # For uniform sphere rays P(distance to a great circle <= a)=sin(a)<=a.
        score,threshold=best_nfa_threshold(errors,8,iterations,area,1.,area/scale,log_combinations)
        if score<best[0]:best=(score,E,threshold)
    if best[1] is None or best[0]>=0:return None,np.zeros(n,bool),float('inf')
    mask=bearing_epipolar_angle(best[1],b1,b2)*scale<=best[2]
    if mask.sum()<8:return None,np.zeros(n,bool),float('inf')
    try:
        R,t,_,_=decompose_bearing_essential(best[1],b1[mask],b2[mask])
        x0=np.r_[Rotation.from_matrix(R).as_rotvec(),t]
        def residual(x):
            direction=x[3:]/max(np.linalg.norm(x[3:]),1e-12)
            model=skew(direction)@Rotation.from_rotvec(x[:3]).as_matrix()
            return bearing_sampson(model,b1[mask],b2[mask])*scale
        fit=least_squares(residual,x0,max_nfev=100,loss='soft_l1',f_scale=1.)
        direction=fit.x[3:]/max(np.linalg.norm(fit.x[3:]),1e-12)
        E=skew(direction)@Rotation.from_rotvec(fit.x[:3]).as_matrix()
        errors=bearing_epipolar_angle(E,b1,b2)*scale
    except np.linalg.LinAlgError:return best[1],mask,best[0]
    score,threshold=best_nfa_threshold(np.sort(errors),8,iterations,area,1.,area/scale,log_combinations)
    if score<best[0]:return E,errors<=max(threshold,1e-3),score
    return best[1],mask,best[0]


class RadialCamera(np.ndarray):
    """Pinhole matrix with grouped OpenMVG distortion parameters."""
    def __new__(cls, matrix, radial, tangential=None, model=None):
        result=np.asarray(matrix,dtype=float).view(cls)
        result.radial=np.asarray(radial,dtype=float)
        result.tangential=np.asarray(tangential if tangential is not None else [0.,0.],dtype=float)
        result.model=model or ('pinhole_radial_k1' if len(result.radial)==1 else 'pinhole_radial_k3' if len(result.radial)==3 else 'pinhole')
        return result

    def __array_finalize__(self, source):
        self.radial=getattr(source,'radial',np.zeros(0))
        self.tangential=getattr(source,'tangential',np.zeros(2))
        self.model=getattr(source,'model','pinhole')
        self.image_shape=getattr(source,'image_shape',None)


def radial_coefficients(camera):
    return getattr(camera,'radial',np.zeros(0))


def tangential_coefficients(camera):
    return getattr(camera,'tangential',np.zeros(2))


def distort_normalized(xy, radial, tangential=None, model=None):
    xy=np.asarray(xy,dtype=float);r2=np.sum(xy*xy,axis=-1);factor=np.ones_like(r2)
    if model=='fisheye':
        r=np.sqrt(r2);theta=np.arctan(r);theta2=theta*theta;theta_dist=theta.copy()
        for j,k in enumerate(radial):theta_dist+=k*theta**(2*j+3)
        scale=np.divide(theta_dist,r,out=np.ones_like(r),where=r>1e-8)
        out=xy*scale[...,None]
    else:
        for j,k in enumerate(radial):factor+=k*r2**(j+1)
        out=xy*factor[...,None]
    if tangential is not None:
        t1,t2=tangential;x,y=xy[...,0],xy[...,1]
        out=out+np.stack((t2*(r2+2*x*x)+2*t1*x*y,
                          t1*(r2+2*y*y)+2*t2*x*y),axis=-1)
    return out


def project_camera(camera, xyz):
    xyz=np.asarray(xyz,dtype=float)
    if getattr(camera,'model',None)=='spherical':
        width,height=getattr(camera,'image_shape',(1,1));scale=max(width,height)
        lon=np.arctan2(xyz[:,0],xyz[:,2])
        lat=np.arctan2(-xyz[:,1],np.hypot(xyz[:,0],xyz[:,2]))
        return np.c_[lon/(2*np.pi)*scale+width/2.,-lat/(2*np.pi)*scale+height/2.]
    xy=xyz[:,:2]/np.maximum(xyz[:,2:],1e-8)
    return distort_normalized(xy,radial_coefficients(camera),tangential_coefficients(camera),getattr(camera,'model',None))*camera[0,0]+np.asarray(camera)[:2,2]


def undistort_pixels(camera, pixels):
    """Invert radial/Brown distortion by fixed point with convergence checks."""
    if getattr(camera,'model',None)=='spherical':
        raise ValueError('spherical observations map to 3D bearings, not pinhole coordinates')
    pixels=np.asarray(pixels,dtype=float).reshape(-1,2);K=np.asarray(camera)
    distorted=(pixels-K[:2,2])/K[0,0];estimate=distorted.copy()
    radial=radial_coefficients(camera);tangential=tangential_coefficients(camera)
    for _ in range(100):
        mapped=distort_normalized(estimate,radial,tangential,getattr(camera,'model',None))
        residual=mapped-distorted
        if np.max(np.abs(residual),initial=0.)<1e-12:break
        r2=np.sum(estimate*estimate,axis=1);derivative=np.ones_like(r2)
        if getattr(camera,'model',None)=='fisheye':
            theta=np.arctan(np.sqrt(r2))
            for j,k in enumerate(radial):derivative+=(2*j+3)*k*theta**(2*j+2)
            if np.any(theta>=np.pi/2-1e-8):raise ValueError('fisheye ray is outside the pinhole field of view')
        else:
            for j,k in enumerate(radial):derivative+=(2*j+3)*k*r2**(j+1)
        if np.any(derivative<=1e-10):raise ValueError('radial distortion is not invertible for these pixels')
        estimate-=residual
    final=distort_normalized(estimate,radial,tangential,getattr(camera,'model',None))-distorted
    if not np.isfinite(estimate).all() or np.max(np.abs(final),initial=0.)>1e-8:
        raise ValueError('camera undistortion did not converge')
    return estimate*K[0,0]+K[:2,2]


def bearing_from_pixels(camera, pixels):
    """Map pixels to unit camera rays for pinhole or OpenMVG spherical cameras."""
    pixels=np.asarray(pixels,dtype=float).reshape(-1,2)
    if getattr(camera,'model',None)=='spherical':
        width,height=camera.image_shape;scale=max(width,height)
        lon=(pixels[:,0]-width/2.)/scale*2*np.pi
        lat=(pixels[:,1]-height/2.)/scale*2*np.pi
        return np.c_[np.cos(lat)*np.sin(lon),np.sin(lat),np.cos(lat)*np.cos(lon)]
    normalized=(undistort_pixels(camera,pixels)-np.asarray(camera)[:2,2])/camera[0,0]
    rays=np.c_[normalized,np.ones(len(normalized))]
    return rays/np.linalg.norm(rays,axis=1)[:,None]


def opencv_distortion(camera):
    coeff=radial_coefficients(camera)
    result=np.zeros(5)
    if getattr(camera,'model',None)=='fisheye':return result
    if len(coeff): result[0]=coeff[0]
    if len(coeff)==3: result[1]=coeff[1];result[4]=coeff[2]
    t1,t2=tangential_coefficients(camera);result[2:4]=[t1,t2]
    return result


def resection_errors(K, pose, xyz, pixels):
    """Pixel residuals; require positive ray distance for spherical cameras."""
    R, t = pose
    camera = np.asarray(xyz) @ R.T + np.asarray(t).reshape(3)
    errors = np.full(len(camera), np.inf)
    valid=np.isfinite(camera).all(axis=1)
    if getattr(K,'model',None)=='spherical':valid &= np.linalg.norm(camera,axis=1)>1e-8
    else:valid &= camera[:,2]>1e-8
    if np.any(valid):
        delta=project_camera(K,camera[valid])-pixels[valid]
        if getattr(K,'model',None)=='spherical':
            period=max(K.image_shape);delta[:,0]=(delta[:,0]+period/2.)%period-period/2.
        errors[valid]=np.linalg.norm(delta,axis=1)
    return errors


def fit_spherical_pose_dlt(xyz,bearings):
    """Linear calibrated pose hypothesis from 3D points and full-sphere rays."""
    rows=[];xyz=np.asarray(xyz,dtype=float);bearings=np.asarray(bearings,dtype=float)
    for X,b in zip(xyz,bearings):
        reference=np.array([0.,0.,1.]) if abs(b[2])<.9 else np.array([0.,1.,0.])
        e1=np.cross(b,reference);e1/=np.linalg.norm(e1);e2=np.cross(b,e1)
        Xh=np.r_[X,1.]
        rows.extend((np.outer(e1,Xh).ravel(),np.outer(e2,Xh).ravel()))
    A=np.asarray(rows)
    if np.linalg.matrix_rank(A,tol=1e-10)<11:raise np.linalg.LinAlgError('degenerate spherical pose sample')
    _,_,vt=np.linalg.svd(A,full_matrices=True);M=vt[-1].reshape(3,4)
    choices=[]
    for sign in (1.,-1.):
        N=sign*M[:,:3];u,_,v=np.linalg.svd(N);D=np.diag([1.,1.,np.linalg.det(u@v)])
        R=u@D@v;scale=np.trace(R.T@N)/3.
        if abs(scale)<1e-12:continue
        t=sign*M[:,3]/scale
        q=xyz@R.T+t;norm=np.linalg.norm(q,axis=1)
        score=float(np.mean(np.sum(q/np.maximum(norm[:,None],1e-12)*bearings,axis=1)))
        choices.append((score,R,t))
    if not choices:raise np.linalg.LinAlgError('invalid spherical pose sample')
    _,R,t=max(choices,key=lambda x:x[0]);return R,t


def spherical_resection(xyz,pixels,K,image_shape,iterations=2500):
    """Robust full-sphere PnP using bearing-space DLT hypotheses."""
    xyz=np.asarray(xyz,dtype=float).reshape(-1,3);pixels=np.asarray(pixels,dtype=float).reshape(-1,2);n=len(xyz)
    failure=(None,np.zeros(n,bool),float('inf'),float('inf'))
    if n<=6 or not np.isfinite(xyz).all() or not np.isfinite(pixels).all():return failure
    bearings=bearing_from_pixels(K,pixels);scale=max(image_shape)/(2*np.pi);area=float(np.prod(image_shape))
    rng=np.random.default_rng(2027+n);best=(float('inf'),None,None)
    log_combinations=nfa_log_combinations(n,6)
    def errors(pose):
        R,t=pose;q=xyz@R.T+t;norm=np.linalg.norm(q,axis=1)
        cosine=np.sum(q/np.maximum(norm[:,None],1e-12)*bearings,axis=1)
        return np.arccos(np.clip(cosine,-1.,1.))*scale
    for _ in range(iterations):
        sample=rng.choice(n,6,replace=False)
        if np.linalg.matrix_rank(xyz[sample]-xyz[sample].mean(axis=0),tol=1e-7)<3:continue
        try:pose=fit_spherical_pose_dlt(xyz[sample],bearings[sample]);d=np.sort(errors(pose))
        except np.linalg.LinAlgError:continue
        score,threshold=best_nfa_threshold(d,6,iterations,area,2.,np.pi,log_combinations);threshold=max(threshold,1e-3)
        if score<best[0]:best=(score,pose,threshold)
    if best[1] is None or best[0]>=0:return failure
    pose=best[1];mask=errors(pose)<=best[2]
    if mask.sum()<=6:return failure
    for _ in range(3):
        R,t=pose;x0=np.r_[Rotation.from_matrix(R).as_rotvec(),t]
        def residual(x):
            q=xyz[mask]@Rotation.from_rotvec(x[:3]).as_matrix().T+x[3:]
            q/=np.maximum(np.linalg.norm(q,axis=1)[:,None],1e-12)
            return (np.cross(q,bearings[mask])*scale).ravel()
        fit=least_squares(residual,x0,loss='soft_l1',f_scale=1.,max_nfev=100)
        candidate=(Rotation.from_rotvec(fit.x[:3]).as_matrix(),fit.x[3:]);d=errors(candidate)
        score,threshold=best_nfa_threshold(np.sort(d),6,iterations,area,2.,np.pi,log_combinations);threshold=max(threshold,1e-3)
        if score>=best[0]:break
        best=(score,candidate,threshold);pose=candidate;mask=d<=threshold
        if mask.sum()<=6:break
    d=errors(best[1]);mask=d<=best[2]
    return best[1],mask,best[0],best[2]


def ac_resection(xyz, pixels, K, image_shape, iterations=2500):
    """Six-point calibrated resection with pixel-area NFA and LM refinement.

    OpenCV supplies the EPnP hypothesis solver. Sampling, support selection,
    cheirality checks and NFA scoring are independent of a fixed pixel cutoff.
    Returns (pose, original-order mask, log10 NFA, threshold in pixels).
    """
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
    n = len(xyz)
    if len(pixels) != n:
        raise ValueError('3D points and image observations must have equal length')
    if iterations < 1 or min(image_shape[:2]) <= 0:
        raise ValueError('iterations and image dimensions must be positive')
    if getattr(K,'model',None)=='spherical':
        return spherical_resection(xyz,pixels,K,image_shape,iterations)
    failure = (None, np.zeros(n, bool), float('inf'), float('inf'))
    if n <= 6 or not np.isfinite(xyz).all() or not np.isfinite(pixels).all():
        return failure
    area = float(image_shape[0]) * float(image_shape[1])
    rng = np.random.default_rng(2012 + n)
    log_combinations=nfa_log_combinations(n,6)
    best_score, best_pose, best_threshold = float('inf'), None, None
    solve_K=np.asarray(K);solve_distortion=opencv_distortion(K);solve_pixels=pixels
    if getattr(K,'model',None)=='fisheye':
        solve_pixels=undistort_pixels(K,pixels)
        solve_distortion=np.zeros(5)

    def score_pose(pose):
        errors = resection_errors(K, pose, xyz, pixels)
        score, threshold = best_nfa_threshold(np.sort(errors), 6, iterations, area, 2., np.pi,log_combinations)
        return score, threshold, errors

    for _ in range(iterations):
        sample = rng.choice(n, 6, replace=False)
        centered = xyz[sample] - xyz[sample].mean(axis=0)
        singular = np.linalg.svd(centered, compute_uv=False)
        if singular[0] <= 1e-12 or singular[1] < singular[0] * 1e-6:
            continue
        try:
            ok, rvec, tvec = cv2.solvePnP(xyz[sample], solve_pixels[sample], solve_K, solve_distortion,
                                         flags=cv2.SOLVEPNP_EPNP)
            if not ok:
                continue
            pose = (cv2.Rodrigues(rvec)[0], tvec.ravel())
            score, threshold, _ = score_pose(pose)
            if score < best_score:
                best_score, best_pose, best_threshold = score, pose, threshold
        except (cv2.error, np.linalg.LinAlgError):
            continue
    if best_pose is None or best_score >= 0:
        return failure
    # Keep a refinement only when its independently rescored NFA improves.
    for _ in range(3):
        errors = resection_errors(K, best_pose, xyz, pixels)
        mask = np.isfinite(errors) & (errors <= best_threshold)
        if mask.sum() <= 6:
            return failure
        try:
            rvec = cv2.Rodrigues(best_pose[0])[0]
            tvec = best_pose[1].copy().reshape(3, 1)
            rvec, tvec = cv2.solvePnPRefineLM(xyz[mask], solve_pixels[mask], solve_K, solve_distortion, rvec, tvec)
            pose = (cv2.Rodrigues(rvec)[0], tvec.ravel())
            score, threshold, _ = score_pose(pose)
            if score >= best_score:
                break
            best_score, best_pose, best_threshold = score, pose, threshold
        except cv2.error:
            break
    errors = resection_errors(K, best_pose, xyz, pixels)
    mask = np.isfinite(errors) & (errors <= best_threshold)
    return best_pose, mask, best_score, best_threshold


def load_images(folder):
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.tif','.tiff'})
    if not paths: raise ValueError(f'no images in {folder}')
    images=[]
    for p in paths:
        im=cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None: raise ValueError(f'cannot decode {p}')
        images.append(im)
    return paths, images


class CameraSet:
    """Pinhole matrices grouped by OpenMVG intrinsic ID, with per-view binding."""
    def __init__(self, matrices, view_intrinsics, shapes, distortion=None, tangential=None, models=None):
        self.matrices={int(k):np.asarray(v,dtype=float).copy() for k,v in matrices.items()}
        self.distortion={k:np.asarray((distortion or {}).get(k,[]),dtype=float).copy() for k in self.matrices}
        self.tangential={k:np.asarray((tangential or {}).get(k,[0.,0.]),dtype=float).copy() for k in self.matrices}
        self.models={k:(models or {}).get(k,'pinhole_radial_k1' if len(self.distortion[k])==1 else 'pinhole_radial_k3' if len(self.distortion[k])==3 else 'pinhole') for k in self.matrices}
        for key,coeff in self.distortion.items():
            if coeff.ndim!=1 or len(coeff) not in (0,1,3,4) or not np.isfinite(coeff).all():
                raise ValueError('invalid radial distortion coefficients')
            if self.tangential[key].shape!=(2,) or not np.isfinite(self.tangential[key]).all():
                raise ValueError('invalid tangential distortion coefficients')
            if self.models[key] in ('pinhole_brown_t2','fisheye') and len(coeff)!=(3 if self.models[key]=='pinhole_brown_t2' else 4):
                raise ValueError('Brown T2 and fisheye models require three and four coefficients, respectively')
            if self.models[key] not in ('pinhole','pinhole_radial_k1','pinhole_radial_k3','pinhole_brown_t2','fisheye','spherical'):
                raise ValueError(f'unsupported camera model {self.models[key]!r}')
            if self.models[key] not in ('pinhole_brown_t2',) and np.any(self.tangential[key]):
                raise ValueError('tangential coefficients require Brown T2')
        self.view_intrinsics=dict(view_intrinsics)
        self.shapes={int(k):tuple(v) for k,v in shapes.items()}
        for intrinsic,K in self.matrices.items():
            if (K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0
                    or K[1,1]!=K[0,0] or not np.array_equal(K[2],[0.,0.,1.])
                    or K[0,1]!=0 or K[1,0]!=0):
                raise ValueError('invalid pinhole calibration')
        for view, intrinsic in self.view_intrinsics.items():
            if intrinsic not in self.matrices or view not in self.shapes:
                raise ValueError('missing intrinsic or image shape for view')
            if len(self.shapes[view])!=2 or min(self.shapes[view])<=0:
                raise ValueError('image dimensions must be positive')
        for intrinsic in self.matrices:
            sizes={self.shapes[v] for v,k in self.view_intrinsics.items() if k==intrinsic}
            if len(sizes)>1:
                raise ValueError('views sharing an intrinsic must have the same image dimensions')

    def camera(self, view):
        key=self.view_intrinsics[view]
        camera=RadialCamera(self.matrices[key],self.distortion[key],self.tangential[key],self.models[key])
        camera.image_shape=(self.shapes[view][1],self.shapes[view][0])
        return camera

    def copy(self):
        return CameraSet(self.matrices,self.view_intrinsics,self.shapes,self.distortion,self.tangential,self.models)


def view_camera(calibration, view):
    return calibration.camera(view) if isinstance(calibration,CameraSet) else calibration


def read_openmvg_intrinsics(path, image_paths, image_shapes):
    """Load each input view's supported OpenMVG calibration and preserve IDs."""
    if len(image_shapes)!=len(image_paths):
        raise ValueError('one image shape is required for every input image')
    scene=json.loads(Path(path).read_text())
    entries={int(e['key']):e['value'] for e in scene.get('intrinsics',[])}
    by_filename={}
    for view in scene.get('views',[]):
        data=view['value']['ptr_wrapper']['data']
        name=data['filename']
        if name in by_filename:
            raise ValueError(f'ambiguous duplicate calibration filename {name!r}')
        by_filename[name]=int(data['id_intrinsic'])
    if not entries:
        raise ValueError('no camera intrinsics in scene')
    type_names={}
    for value in entries.values():
        type_id=value.get('polymorphic_id',0)&2147483647
        if 'polymorphic_name' in value:type_names[type_id]=value['polymorphic_name']
    matrices={}; bindings={}; shapes={}; distortion={}; tangential={}; models={}
    for v,(image,shape) in enumerate(zip(image_paths,image_shapes)):
        intrinsic=by_filename.get(image.name)
        # A viewless single calibration is an explicit common-camera template.
        if intrinsic is None and not by_filename and len(entries)==1:
            intrinsic=next(iter(entries))
        if intrinsic not in entries:
            raise ValueError(f'missing calibration for image {image.name!r}')
        value=entries[intrinsic]
        model=value.get('polymorphic_name',type_names.get(value.get('polymorphic_id',0)&2147483647,'pinhole'))
        if model not in ('pinhole','pinhole_radial_k1','pinhole_radial_k3','pinhole_brown_t2','fisheye','spherical'):
            raise ValueError(f'unsupported OpenMVG camera model {model!r}')
        data=value['ptr_wrapper']['data']; h,w=shape
        if model=='spherical':data=data.get('value0',data)
        count={'pinhole':0,'pinhole_radial_k1':1,'pinhole_radial_k3':3,'pinhole_brown_t2':3,'fisheye':4,'spherical':0}[model]
        distortion[intrinsic]=([] if model=='spherical' else data.get('fisheye',[]) if model=='fisheye' else data.get(f'disto_k{count}',[]) if count else [])
        if model=='pinhole_brown_t2':
            values=data.get('disto_t2',[])
            if len(values)!=5:raise ValueError('Brown T2 requires five distortion coefficients')
            distortion[intrinsic]=values[:3]
            # Store tangential/model metadata after the camera group is created.
        elif len(distortion[intrinsic])!=count:
            raise ValueError('invalid radial distortion coefficient count')
        if (int(data['height']),int(data['width']))!=(h,w):
            raise ValueError(f'calibration dimensions do not match image {image.name!r}')
        if model=='spherical':
            scale=max(w,h);matrices[intrinsic]=camera_matrix(scale/(2*np.pi),shape,(w/2.,h/2.))
        else:matrices[intrinsic]=camera_matrix(float(data['focal_length']),shape,data['principal_point'])
        if model=='pinhole_brown_t2':
            tangential[intrinsic]=np.asarray(values[3:5],dtype=float);models[intrinsic]=model
        else:models[intrinsic]=model
        bindings[v]=intrinsic; shapes[v]=shape
    if len(bindings)!=len(image_paths):
        raise ValueError('one image shape is required for every input image')
    return CameraSet(matrices,bindings,shapes,distortion,tangential,models)


def read_openmvg_poses(path,image_paths):
    """Load fixed world-to-camera poses for input images from SfM_Data JSON."""
    scene=json.loads(Path(path).read_text())
    pose_values={int(entry['key']):entry['value'] for entry in scene.get('extrinsics',[])}
    view_by_name={}
    for entry in scene.get('views',[]):
        data=entry['value']['ptr_wrapper']['data']
        name=data['filename']
        if name in view_by_name:raise ValueError(f'ambiguous duplicate pose filename {name!r}')
        view_by_name[name]=int(data.get('id_pose',entry['key']))
    poses={}
    for view,image in enumerate(image_paths):
        pose_id=view_by_name.get(image.name)
        if pose_id not in pose_values:raise ValueError(f'missing known pose for image {image.name!r}')
        value=pose_values[pose_id]
        R=np.asarray(value['rotation'],dtype=float);center=np.asarray(value['center'],dtype=float)
        if R.shape!=(3,3) or center.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(center).all():
            raise ValueError(f'invalid known pose for image {image.name!r}')
        if not np.allclose(R@R.T,np.eye(3),atol=1e-5) or np.linalg.det(R)<0.999:
            raise ValueError(f'rotation is not a proper orthonormal matrix for image {image.name!r}')
        poses[view]=(R,-R@center)
    return poses


def extract(images, nfeatures):
    sift=cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=0.01)
    out=[]
    for im in images:
        kp,desc=sift.detectAndCompute(im,None)
        out.append((np.array([k.pt for k in kp],dtype=float),desc))
    return out


def match_all(features, ratio=0.6, candidate_pairs=None, matcher_type='auto', bf_pair_limit=2_000_000):
    pairs={}
    if candidate_pairs is None:
        candidate_pairs=itertools.combinations(range(len(features)),2)
    for i,j in candidate_pairs:
        d1,d2=features[i][1],features[j][1]
        if d1 is None or d2 is None or len(d1)<2 or len(d2)<2: continue
        use_flann=(matcher_type=='flann' or
                   (matcher_type=='auto' and len(d1)*len(d2)>bf_pair_limit))
        if use_flann:
            matcher=cv2.FlannBasedMatcher({'algorithm':1,'trees':5},{'checks':64})
        else:
            matcher=cv2.BFMatcher(cv2.NORM_L2)
        forward=matcher.knnMatch(d1,d2,k=2)
        reverse=matcher.knnMatch(d2,d1,k=2)
        fgood={m.queryIdx:m.trainIdx for neighbors in forward if len(neighbors)==2
               for m,n in [neighbors] if m.distance < ratio*n.distance}
        rgood={m.queryIdx:m.trainIdx for neighbors in reverse if len(neighbors)==2
               for m,n in [neighbors] if m.distance < ratio*n.distance}
        # Require ratio-tested matches in both directions. This rejects
        # ambiguous one-way matches before expensive geometric estimation.
        good=[(a,b) for a,b in fgood.items() if rgood.get(b)==a]
        pairs[i,j]=np.asarray(sorted(good),dtype=int).reshape(-1,2)
    return pairs


def select_seed_candidates(matches, limit):
    """Choose strong pairs across temporal baselines instead of only adjacent views."""
    ranked=sorted(matches,key=lambda pair:len(matches[pair]),reverse=True)
    if limit<=0 or len(ranked)<=limit: return ranked
    buckets=[[],[],[],[],[]]
    for pair in ranked:
        delta=abs(pair[1]-pair[0])
        bucket=0 if delta<=1 else 1 if delta<=3 else 2 if delta<=7 else 3 if delta<=15 else 4
        buckets[bucket].append(pair)
    quota=int(np.ceil(limit/len(buckets))); selected=[]
    for bucket in buckets:
        if not bucket: continue
        # Sample across the upper 90% of match-count ranks in each baseline
        # band. Taking only the strongest pairs repeatedly selects adjacent,
        # repetitive views and can omit all geometrically useful pairs.
        count=min(quota,len(bucket)); upper=max(0,int(np.ceil(.9*len(bucket)))-1)
        indices=np.unique(np.rint(np.linspace(0,upper,count)).astype(int))
        selected.extend(bucket[index] for index in indices)
    if len(selected)>limit:
        selected=selected[:limit]
    return selected


def filter_match_graph(features, matches, threshold=2.0, confidence=0.999, max_iterations=1000, cameras=None):
    """Filter every pair with the same AC geometry used to select seed models."""
    filtered={}
    for (a,b),pair_matches in matches.items():
        if len(pair_matches)<8: continue
        p1=features[a][0][pair_matches[:,0]].astype(np.float32)
        p2=features[b][0][pair_matches[:,1]].astype(np.float32)
        if isinstance(cameras,CameraSet) and cameras.models[cameras.view_intrinsics[a]]=='spherical':
            E,mask,_=ac_spherical_essential(p1,p2,cameras.shapes[a],max_iterations,cameras.shapes[b])
            if E is None:continue
        else:
            F,mask,_=ac_fundamental(p1,p2,max_iterations)
            if F is None:continue
            mask &= sampson(F,p1,p2)<=threshold
        inliers=pair_matches[mask]
        if len(inliers)>=8: filtered[a,b]=inliers
    return filtered


class TrackGraph:
    """Conflict-free match components and reconstructed landmarks with stable IDs."""

    def __init__(self, matches):
        parent = {}
        size = {}

        def find(obs):
            if obs not in parent:
                parent[obs] = obs
                size[obs] = 1
            root = obs
            while parent[root] != root:
                root = parent[root]
            while parent[obs] != obs:
                next_obs = parent[obs]
                parent[obs] = root
                obs = next_obs
            return root

        for (a, b), pair_matches in sorted(matches.items()):
            for x, y in pair_matches:
                u, v = find((a, int(x))), find((b, int(y)))
                if u == v:
                    continue
                if size[u] < size[v]:
                    u, v = v, u
                parent[v] = u
                size[u] += size[v]
        components = {}
        for obs in sorted(parent):
            components.setdefault(find(obs), []).append(obs)
        self.tracks = {}
        self.observation_track = {}
        self.by_view = {}
        self.conflicting_components = 0
        for component in sorted(components.values()):
            if len({v for v, _ in component}) != len(component):
                self.conflicting_components += 1
                continue
            if len(component) < 2:
                continue
            track_id = len(self.tracks)
            self.tracks[track_id] = dict(component)
            for view, feature in component:
                self.observation_track[view, feature] = track_id
                self.by_view.setdefault(view, []).append(track_id)
        self.landmarks = {}
        # Only geometrically validated observations enter BA and export.
        self.active = {}

    def set_landmark(self, track_id, xyz, observations):
        xyz = np.asarray(xyz, dtype=float)
        observations = dict(observations)
        if xyz.shape != (3,) or not np.isfinite(xyz).all() or len(observations) < 2:
            raise ValueError('a landmark requires finite XYZ and at least two observations')
        if any(self.tracks[track_id].get(v) != f for v, f in observations.items()):
            raise ValueError('observations must belong to the track')
        self.landmarks[track_id] = xyz.copy()
        self.active[track_id] = observations

    def correspondences(self, view):
        return [(self.tracks[t][view], t) for t in self.by_view.get(view, [])
                if t in self.landmarks]

    def points(self):
        return np.asarray(list(self.landmarks.values()), dtype=float).reshape(-1, 3)


def triangulate_track(K, poses, observations, features, thresholds, min_angle=1.):
    """Pair hypotheses, multi-view consensus, then normalized multi-view DLT."""
    views = sorted(v for v in observations if v in poses)
    if len(views) < 2:
        return None
    pixels = np.asarray([features[v][0][observations[v]] for v in views])
    centers = np.asarray([-poses[v][0].T @ poses[v][1] for v in views])
    limits = np.asarray([thresholds[v] for v in views])

    def support(xyz):
        errors = np.array([resection_errors(view_camera(K,v), poses[v], xyz[None], uv[None])[0]
                           for v, uv in zip(views, pixels)])
        return np.isfinite(errors) & (errors <= limits), errors

    def has_angle(xyz, mask):
        rays = xyz - centers[mask]
        norms = np.linalg.norm(rays, axis=1)
        if len(rays) < 2 or np.any(norms <= 1e-12):
            return False
        rays /= norms[:, None]
        angles = np.degrees(np.arccos(np.clip(rays @ rays.T, -1., 1.)))
        return np.max(angles) >= min_angle

    best = None
    for a, b in itertools.combinations(range(len(views)), 2):
        try:
            xyz = triangulate((view_camera(K,views[a]),view_camera(K,views[b])), (poses[views[a]], poses[views[b]]),
                              (pixels[a:a+1], pixels[b:b+1]))[0]
            if not np.isfinite(xyz).all():
                continue
            mask, errors = support(xyz)
            if not (mask[a] and mask[b]) or not has_angle(xyz, mask):
                continue
            score = (int(mask.sum()), -float(np.mean(errors[mask] / limits[mask])))
            if best is None or score > best[0]:
                best = score, xyz, mask
        except (cv2.error, np.linalg.LinAlgError):
            continue
    if best is None:
        return None
    _, xyz, mask = best
    # Refine with all consistent observations; never admit an observation
    # that has not passed positive-depth and its own camera's error cutoff.
    for _ in range(3):
        rows = []
        for index in np.flatnonzero(mask):
            v = views[index]
            R, t = poses[v]
            camera=view_camera(K,v);P=np.c_[R,t]
            if getattr(camera,'model',None)=='spherical':
                ray=bearing_from_pixels(camera,pixels[index:index+1])[0]
                rows.extend(skew(ray)@P)
            else:
                ray=np.linalg.solve(np.asarray(camera),np.r_[undistort_pixels(camera,pixels[index:index+1])[0],1.])
                rows.extend((ray[0]*P[2]-ray[2]*P[0],ray[1]*P[2]-ray[2]*P[1]))
        try:
            _, _, vt = np.linalg.svd(np.asarray(rows), full_matrices=False)
            if abs(vt[-1, 3]) < 1e-12:
                break
            refined = vt[-1, :3] / vt[-1, 3]
        except np.linalg.LinAlgError:
            break
        updated, errors = support(refined)
        if not has_angle(refined, updated):
            break
        score = (int(updated.sum()), -float(np.mean(errors[updated] / limits[updated])))
        if score < best[0]:
            break
        same = np.array_equal(updated, mask)
        best = score, refined, updated
        xyz, mask = refined, updated
        if same:
            break
    return xyz, {views[k]: observations[views[k]] for k in np.flatnonzero(mask)}


def grow_tracks(graph, K, poses, features, thresholds, view=None):
    """Extend known landmarks and triangulate unreconstructed visible tracks."""
    track_ids = sorted(graph.tracks) if view is None else graph.by_view.get(view, [])
    for track_id in track_ids:
        observations = graph.tracks[track_id]
        if track_id in graph.landmarks:
            xyz = graph.landmarks[track_id]
            for v, f in observations.items():
                if v not in poses or v in graph.active[track_id]:
                    continue
                error = resection_errors(view_camera(K,v), poses[v], xyz[None], features[v][0][f:f+1])[0]
                if error <= thresholds[v]:
                    graph.active[track_id][v] = f
        else:
            result = triangulate_track(K, poses, observations, features, thresholds)
            if result is not None:
                graph.set_landmark(track_id, *result)


def camera_matrix(focal, shape, principal_point=None):
    h,w=shape
    cx,cy=(w/2,h/2) if principal_point is None else principal_point
    return np.array([[focal,0,cx],[0,focal,cy],[0,0,1.]])


def skew(vector):
    x,y,z=vector
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def so3_right_jacobian(rotvec):
    theta=float(np.linalg.norm(rotvec)); W=skew(rotvec)
    if theta<1e-7:
        return np.eye(3)-0.5*W+(W@W)/6.
    return (np.eye(3)-(1.-np.cos(theta))/theta**2*W
            +(theta-np.sin(theta))/theta**3*(W@W))


def decompose(E, K, p1, p2):
    K1,K2=K if isinstance(K,tuple) else (K,K)
    a=np.linalg.solve(np.asarray(K1),np.c_[undistort_pixels(K1,p1),np.ones(len(p1))].T).T
    b=np.linalg.solve(np.asarray(K2),np.c_[undistort_pixels(K2,p2),np.ones(len(p2))].T).T
    _,R,t,mask=cv2.recoverPose(E,a[:,:2]/a[:,2:],b[:,:2]/b[:,2:],np.eye(3))
    return R,t.reshape(3),mask.ravel()>0


def bundle_adjust(K,poses,point_tracks,features,optimize_focal=True,max_nfev=150,optimize_distortion=False,optimize_principal_point=False):
    """Sparse robust BA over camera poses, points, and optional focal, radial distortion and principal point per intrinsic group."""
    spherical=bool(isinstance(K,CameraSet) and any(K.models[K.view_intrinsics[v]]=='spherical' for v in poses))
    if spherical:
        if any(K.models[K.view_intrinsics[v]]!='spherical' for v in poses):
            return poses,np.asarray(list(point_tracks.landmarks.values())),K,{'success':False,'reason':'mixed spherical and pinhole bundle adjustment is unsupported'}
        optimize_focal=False;optimize_distortion=False;optimize_principal_point=False
    groups={track_id:sorted(obs.items()) for track_id,obs in point_tracks.active.items()
            if len(obs)>=2}
    camera_ids=sorted(poses); variable_cameras=camera_ids[1:]
    point_keys=list(groups)
    initial_points=np.asarray([point_tracks.landmarks[k] for k in point_keys],dtype=float).reshape(-1,3)
    if not point_keys or not variable_cameras:
        return poses,initial_points,K,{'success':False,'reason':'insufficient observations'}
    cindex={v:i for i,v in enumerate(variable_cameras)}; pindex={k:i for i,k in enumerate(point_keys)}
    x0=[]
    for v in variable_cameras:
        R,t=poses[v]; x0.extend(Rotation.from_matrix(R).as_rotvec()); x0.extend(t)
    for key in point_keys: x0.extend(point_tracks.landmarks[key])
    point_offset=6*len(variable_cameras)
    focal_index=point_offset+3*len(point_keys)
    intrinsic_ids=sorted({K.view_intrinsics[v] for v in camera_ids}) if isinstance(K,CameraSet) else [0]
    intrinsic_slot={k:i for i,k in enumerate(intrinsic_ids)}
    initial_focals=np.array([K.matrices[k][0,0] for k in intrinsic_ids]) if isinstance(K,CameraSet) else np.array([K[0,0]])
    if optimize_focal: x0.extend(np.log(initial_focals))
    distortion_cols={}
    if optimize_distortion and isinstance(K,CameraSet):
        for key in intrinsic_ids:
            coeff=K.distortion[key]
            distortion_cols[key]=np.arange(len(x0),len(x0)+len(coeff))
            x0.extend(coeff)
    principal_cols={}
    if optimize_principal_point:
        for key in intrinsic_ids:
            principal_cols[key]=np.arange(len(x0),len(x0)+2)
            matrix=K.matrices[key] if isinstance(K,CameraSet) else K
            x0.extend(matrix[:2,2])
    tangential_cols={}
    if optimize_distortion and isinstance(K,CameraSet):
        for key in intrinsic_ids:
            if K.models[key]=='pinhole_brown_t2':
                tangential_cols[key]=np.arange(len(x0),len(x0)+2)
                x0.extend(K.tangential[key])
    # The first pose fixes six gauge freedoms; one baseline fixes scale.
    anchor=camera_ids[0]
    anchor_center=-poses[anchor][0].T@poses[anchor][1]
    scale_view=max(variable_cameras,key=lambda v:np.linalg.norm(-poses[v][0].T@poses[v][1]-anchor_center))
    baseline=float(np.linalg.norm(-poses[scale_view][0].T@poses[scale_view][1]-anchor_center))
    if baseline<=1e-10:
        return poses,initial_points,K,{'success':False,'reason':'zero camera baseline'}
    obs=[(key,o) for key in point_keys for o in groups[key]]
    camera_slot={view_id:index for index,view_id in enumerate(camera_ids)}
    obs_point=np.asarray([pindex[key] for key,_ in obs],dtype=int)
    obs_actual_view=np.asarray([observation[0] for _,observation in obs],dtype=int)
    obs_view=np.asarray([camera_slot[v] for v in obs_actual_view],dtype=int)
    obs_intrinsic=np.array([intrinsic_slot[K.view_intrinsics[v]] if isinstance(K,CameraSet) else 0
                            for v in obs_actual_view],dtype=int)
    obs_feature=np.asarray([observation[1] for _,observation in obs],dtype=int)
    obs_xy=np.asarray([features[v][0][kp] for v,kp in zip(obs_actual_view,obs_feature)])
    observation_count=len(obs); observation_rows=2*np.arange(observation_count)
    point_cols=point_offset+3*obs_point[:,None]+np.arange(3)[None,:]
    point_rows=np.stack((np.repeat(observation_rows[:,None],3,axis=1),
                         np.repeat((observation_rows+1)[:,None],3,axis=1)),axis=1).reshape(-1)
    point_cols=np.stack((point_cols,point_cols),axis=1).reshape(-1)
    variable_obs=np.asarray([v in cindex for v in obs_actual_view])
    moving_view=np.asarray([cindex.get(v,0) for v in obs_actual_view],dtype=int)
    camera_cols=6*moving_view[variable_obs,None]+np.arange(6)[None,:]
    camera_rows=np.stack((np.repeat(observation_rows[variable_obs,None],6,axis=1),
                          np.repeat((observation_rows[variable_obs]+1)[:,None],6,axis=1)),axis=1).reshape(-1)
    camera_cols=np.stack((camera_cols,camera_cols),axis=1).reshape(-1)
    if optimize_focal:
        focal_rows=np.repeat(np.arange(2*observation_count),1)
        focal_cols=np.repeat(focal_index+obs_intrinsic,2)
    def unpack(x):
        cp={camera_ids[0]:(poses[camera_ids[0]][0],poses[camera_ids[0]][1])}
        for v,ci in cindex.items(): cp[v]=(Rotation.from_rotvec(x[6*ci:6*ci+3]).as_matrix(),x[6*ci+3:6*ci+6])
        pts=x[point_offset:focal_index].reshape(-1,3)
        focals=np.exp(x[focal_index:focal_index+len(intrinsic_ids)]) if optimize_focal else initial_focals
        camera=K.copy()
        if isinstance(camera,CameraSet):
            for k,slot in intrinsic_slot.items():
                camera.matrices[k][0,0]=camera.matrices[k][1,1]=focals[slot]
                if k in distortion_cols:camera.distortion[k]=x[distortion_cols[k]].copy()
                if k in tangential_cols:camera.tangential[k]=x[tangential_cols[k]].copy()
                if k in principal_cols:camera.matrices[k][:2,2]=x[principal_cols[k]]
        else:
            camera[0,0]=camera[1,1]=focals[0]
            if 0 in principal_cols:camera[:2,2]=x[principal_cols[0]]
        return cp,pts,camera
    def residual(x):
        cp,pts,camera=unpack(x)
        rotations=np.asarray([cp[v][0] for v in camera_ids])
        translations=np.asarray([cp[v][1] for v in camera_ids])
        camera_points=np.einsum('nij,nj->ni',rotations[obs_view],pts[obs_point])+translations[obs_view]
        cameras=np.asarray([view_camera(camera,v) for v in camera_ids])[obs_view]
        valid=np.linalg.norm(camera_points,axis=1)>1e-8 if spherical else camera_points[:,2]>1e-8
        xy=camera_points[:,:2]/np.maximum(camera_points[:,2:],1e-8)
        predicted=np.empty_like(xy)
        for slot,v in enumerate(camera_ids):
            selected=obs_view==slot;view=view_camera(camera,v)
            predicted[selected]=project_camera(view,camera_points[selected])
        errors=predicted-obs_xy
        if spherical:
            for slot,v in enumerate(camera_ids):
                selected=obs_view==slot;period=max(view_camera(camera,v).image_shape)
                errors[selected,0]=(errors[selected,0]+period/2.)%period-period/2.
        errors[~valid]=1e3
        R,t=cp[scale_view]
        scale_error=(np.linalg.norm(-R.T@t-anchor_center)-baseline)/baseline
        return np.r_[errors.ravel(),scale_error]
    def jacobian(x):
        cp,pts,camera=unpack(x)
        rotations=np.asarray([cp[v][0] for v in camera_ids])
        translations=np.asarray([cp[v][1] for v in camera_ids])
        camera_points=np.einsum('nij,nj->ni',rotations[obs_view],pts[obs_point])+translations[obs_view]
        cameras=np.asarray([view_camera(camera,v) for v in camera_ids])[obs_view]
        Xc,Yc,Zc=camera_points.T; safe_z=np.maximum(Zc,1e-8)
        projection_jac=np.zeros((observation_count,2,3))
        projection_jac[:,0,0]=cameras[:,0,0]/safe_z
        projection_jac[:,0,2]=-cameras[:,0,0]*Xc/safe_z**2
        projection_jac[:,1,1]=cameras[:,1,1]/safe_z
        projection_jac[:,1,2]=-cameras[:,1,1]*Yc/safe_z**2
        xy=camera_points[:,:2]/safe_z[:,None];r2=np.sum(xy*xy,axis=1)
        radial_jac=np.zeros((observation_count,2,2))
        for slot,v in enumerate(camera_ids):
            selected=obs_view==slot;view=view_camera(camera,v);coeff=radial_coefficients(view)
            if getattr(view,'model',None)=='fisheye':
                r=np.sqrt(r2[selected]);theta=np.arctan(r);td=theta.copy();dtd=1./(1.+r*r)
                for j,k in enumerate(coeff):
                    td+=k*theta**(2*j+3);dtd+=k*(2*j+3)*theta**(2*j+2)/(1.+r*r)
                scale=np.divide(td,r,out=np.ones_like(r),where=r>1e-8)
                ds=np.divide(dtd*r-td,r*r,out=np.zeros_like(r),where=r>1e-8)
                radial_jac[selected]=scale[:,None,None]*np.eye(2)+np.divide(ds,r,out=np.zeros_like(r),where=r>1e-8)[:,None,None]*xy[selected,:,None]*xy[selected,None,:]
            else:
                factor=np.ones(np.sum(selected));slope=np.zeros(np.sum(selected))
                for j,k in enumerate(coeff):
                    factor+=k*r2[selected]**(j+1);slope+=(j+1)*k*r2[selected]**j
                radial_jac[selected]=factor[:,None,None]*np.eye(2)+2*slope[:,None,None]*xy[selected,:,None]*xy[selected,None,:]
        t1=np.asarray([tangential_coefficients(view_camera(camera,v))[0] for v in camera_ids])[obs_view]
        t2=np.asarray([tangential_coefficients(view_camera(camera,v))[1] for v in camera_ids])[obs_view]
        nx,ny=xy.T
        brown_jac=np.zeros((observation_count,2,2))
        brown_jac[:,0,0]=6*t2*nx+2*t1*ny; brown_jac[:,0,1]=2*t2*ny+2*t1*nx
        brown_jac[:,1,0]=2*t1*nx+2*t2*ny; brown_jac[:,1,1]=6*t1*ny+2*t2*nx
        local_jac=radial_jac+brown_jac
        projection_jac=np.einsum('nij,njk->nik',local_jac,projection_jac)
        invalid=(np.linalg.norm(camera_points,axis=1)<=1e-8) if spherical else (Zc<=1e-8)
        if spherical:
            for slot,v in enumerate(camera_ids):
                selected=obs_view==slot;camera_view=view_camera(camera,v);width,height=camera_view.image_shape
                px,py,pz=camera_points[selected].T;rho2=px*px+pz*pz;rho=np.sqrt(rho2);norm2=rho2+py*py;factor=max(width,height)/(2*np.pi)
                J=np.zeros((np.sum(selected),2,3));ok=rho>1e-10
                J[ok,0,0]=factor*pz[ok]/rho2[ok];J[ok,0,2]=-factor*px[ok]/rho2[ok]
                J[ok,1,0]=-factor*py[ok]*px[ok]/(rho[ok]*norm2[ok]);J[ok,1,1]=factor*rho[ok]/norm2[ok]
                J[ok,1,2]=-factor*py[ok]*pz[ok]/(rho[ok]*norm2[ok])
                projection_jac[selected]=J
        projection_jac[invalid]=0.
        point_jac=np.einsum('nij,njk->nik',projection_jac,rotations[obs_view])
        data_parts=[np.stack((point_jac[:,0,:],point_jac[:,1,:]),axis=1).ravel()]
        row_parts=[point_rows]; col_parts=[point_cols]
        if np.any(variable_obs):
            view_ids=obs_actual_view[variable_obs]; point_ids=obs_point[variable_obs]
            camera_R=rotations[obs_view[variable_obs]]
            world_points=pts[point_ids]
            rot_jacobians=[]
            for view_id in view_ids:
                rotvec=x[6*cindex[view_id]:6*cindex[view_id]+3]
                rot_jacobians.append(so3_right_jacobian(rotvec))
            right_jac=np.asarray(rot_jacobians)
            point_skew=np.asarray([skew(p) for p in world_points])
            rotation_jac=-np.einsum('nij,njk,nkl->nil',camera_R,point_skew,right_jac)
            camera_jac=np.concatenate((
                np.einsum('nij,njk->nik',projection_jac[variable_obs],rotation_jac),
                projection_jac[variable_obs]),axis=2)
            data_parts.append(np.stack((camera_jac[:,0,:],camera_jac[:,1,:]),axis=1).ravel())
            row_parts.append(camera_rows); col_parts.append(camera_cols)
        if optimize_focal:
            mapped=np.empty_like(xy)
            for slot,v in enumerate(camera_ids):
                selected=obs_view==slot;view=view_camera(camera,v)
                mapped[selected]=distort_normalized(xy[selected],radial_coefficients(view),
                                                    tangential_coefficients(view),getattr(view,'model',None))
            focal_jac=mapped*cameras[:,0,0,None]
            focal_jac[invalid]=0.
            data_parts.append(focal_jac.ravel()); row_parts.append(focal_rows); col_parts.append(focal_cols)
        for key,columns in distortion_cols.items():
            selected=np.flatnonzero(obs_intrinsic==intrinsic_slot[key])
            view=view_camera(camera,next(v for v in camera_ids if K.view_intrinsics[v]==key)) if isinstance(K,CameraSet) else camera
            for j,column in enumerate(columns):
                if getattr(view,'model',None)=='fisheye':
                    rr=np.sqrt(r2[selected]);theta=np.arctan(rr)
                    values=np.divide(xy[selected],rr[:,None],out=np.zeros_like(xy[selected]),where=rr[:,None]>1e-8)*theta[:,None]**(2*j+3)*cameras[selected,0,0,None]
                else:
                    values=xy[selected]*r2[selected,None]**(j+1)*cameras[selected,0,0,None]
                values[invalid[selected]]=0.
                data_parts.append(values.ravel())
                row_parts.append((2*selected[:,None]+np.arange(2)).ravel())
                col_parts.append(np.full(2*len(selected),column,dtype=int))
        for key,columns in principal_cols.items():
            selected=np.flatnonzero(obs_intrinsic==intrinsic_slot[key])
            data_parts.append(np.repeat((~invalid[selected]).astype(float),2))
            row_parts.append((2*selected[:,None]+np.arange(2)).ravel())
            col_parts.append(np.tile(columns,len(selected)))
        for key,columns in tangential_cols.items():
            selected=np.flatnonzero(obs_intrinsic==intrinsic_slot[key]);xx,yy=xy[selected].T;rr=r2[selected]
            derivs=(np.c_[2*xx*yy,rr+2*yy*yy],np.c_[rr+2*xx*xx,2*xx*yy])
            for j,column in enumerate(columns):
                values=derivs[j]*cameras[selected,0,0,None];values[invalid[selected]]=0.
                data_parts.append(values.ravel());row_parts.append((2*selected[:,None]+np.arange(2)).ravel())
                col_parts.append(np.full(2*len(selected),column,dtype=int))
        R,t=cp[scale_view]; center=-R.T@t
        direction=(center-anchor_center)/max(np.linalg.norm(center-anchor_center),1e-12)/baseline
        ci=cindex[scale_view]
        rotation_scale=direction@skew(center)@so3_right_jacobian(x[6*ci:6*ci+3])
        scale_jac=np.r_[rotation_scale,-direction@R.T]
        data_parts.append(scale_jac)
        row_parts.append(np.full(6,2*observation_count,dtype=int))
        col_parts.append(6*ci+np.arange(6))
        return coo_matrix((np.concatenate(data_parts),(np.concatenate(row_parts),
                          np.concatenate(col_parts))),shape=(2*observation_count+1,len(x0))).tocsr()
    try:
        lower=np.full(len(x0),-np.inf); upper=np.full(len(x0),np.inf)
        if optimize_focal:
            lower[focal_index:focal_index+len(intrinsic_ids)]=np.log(initial_focals*0.25)
            upper[focal_index:focal_index+len(intrinsic_ids)]=np.log(initial_focals*4.0)
        fit=least_squares(residual,np.asarray(x0),bounds=(lower,upper),jac=jacobian,loss='soft_l1',f_scale=1.,x_scale='jac',tr_options={'atol':1e-12,'btol':1e-12,'maxiter':3*len(x0)},max_nfev=max_nfev,verbose=0)
        cp,pts,optimized_K=unpack(fit.x)
        # Normalize the returned reconstruction exactly to the incoming scale.
        # This similarity preserves every reprojection and the anchor pose.
        fitted_baseline=float(np.linalg.norm(-cp[scale_view][0].T@cp[scale_view][1]-anchor_center))
        if fitted_baseline<=1e-10:
            raise ValueError('optimized camera baseline collapsed')
        scale=baseline/fitted_baseline
        pts=anchor_center+scale*(pts-anchor_center)
        for v in variable_cameras:
            R,t=cp[v]; center=-R.T@t
            cp[v]=(R,-R@(anchor_center+scale*(center-anchor_center)))
            poses[v]=cp[v]
        for key in point_keys:
            point_tracks.landmarks[key]=pts[pindex[key]].copy()
        K=optimized_K
        info={'success':bool(fit.success),'status':int(fit.status),'message':fit.message,
              'evaluations':int(fit.nfev),'cost':float(fit.cost),'optimality':float(fit.optimality),
              'scale_anchor_views':[anchor,scale_view],'baseline_before':baseline,
              'baseline_after':float(np.linalg.norm(-cp[scale_view][0].T@cp[scale_view][1]-anchor_center))}
    except (ValueError,np.linalg.LinAlgError) as error:
        info={'success':False,'reason':str(error)}
    return poses,np.asarray([point_tracks.landmarks[key] for key in point_keys]),K,info


def clean_structure(graph, K, poses, features, max_error=4., min_angle=1.):
    """Remove bad observations, then landmarks lacking support or parallax."""
    removed_observations=0; removed_landmarks=0
    for track_id in list(graph.landmarks):
        xyz=graph.landmarks[track_id]
        kept={}
        for v,f in graph.active[track_id].items():
            if v not in poses:
                continue
            error=resection_errors(view_camera(K,v),poses[v],xyz[None],features[v][0][f:f+1])[0]
            if np.isfinite(error) and error<=max_error:
                kept[v]=f
        original=len(graph.active[track_id])
        centers=np.asarray([-poses[v][0].T@poses[v][1] for v in kept]).reshape(-1,3)
        rays=xyz-centers
        norms=np.linalg.norm(rays,axis=1)
        angle=0.
        if len(kept)>=2 and np.all(norms>1e-12):
            rays/=norms[:,None]
            angle=float(np.degrees(np.arccos(np.clip(rays@rays.T,-1.,1.))).max())
        if len(kept)<2 or angle<min_angle:
            del graph.landmarks[track_id]; del graph.active[track_id]
            removed_landmarks+=1
            removed_observations+=original
        else:
            graph.active[track_id]=kept
            removed_observations+=original-len(kept)
    return {'removed_observations':removed_observations,'removed_landmarks':removed_landmarks}


def refine_known_structure(K,poses,graph,features,max_error=4.,max_nfev=150,max_rounds=3):
    """Optimize only structure, retaining supplied camera poses and calibration."""
    rounds=[]
    for _ in range(max_rounds):
        keys=list(graph.landmarks);slots={key:i for i,key in enumerate(keys)}
        if not keys:return {'success':False,'reason':'no triangulated landmarks','rounds':rounds}
        observations=[(slots[key],v,f) for key in keys for v,f in graph.active[key].items()]
        point_ids=np.asarray([i for i,_,_ in observations],dtype=int)
        view_ids=np.asarray([v for _,v,_ in observations],dtype=int)
        pixels=np.asarray([features[v][0][f] for _,v,f in observations])
        def residual(values):
            xyz=values.reshape(-1,3);errors=np.empty_like(pixels)
            for view in np.unique(view_ids):
                selected=view_ids==view;camera=view_camera(K,int(view));R,t=poses[int(view)]
                local=xyz[point_ids[selected]]@R.T+t
                error=project_camera(camera,local)-pixels[selected]
                if getattr(camera,'model',None)=='spherical':
                    period=max(camera.image_shape)
                    error[:,0]=(error[:,0]+period/2)%period-period/2
                errors[selected]=error
            return errors.ravel()
        rows=np.repeat(np.arange(2*len(observations)),3)
        columns=(3*np.repeat(point_ids,2)[:,None]+np.arange(3)).ravel()
        sparsity=coo_matrix((np.ones(len(rows)),(rows,columns)),shape=(2*len(observations),3*len(keys))).tocsr()
        fit=least_squares(residual,graph.points().ravel(),jac_sparsity=sparsity,loss='soft_l1',
                          f_scale=1.,x_scale='jac',max_nfev=max_nfev,
                          tr_options={'atol':1e-12,'btol':1e-12})
        for key,xyz in zip(keys,fit.x.reshape(-1,3)):graph.landmarks[key]=xyz.copy()
        cleanup=clean_structure(graph,K,poses,features,max_error)
        rounds.append({'optimization':{'success':bool(fit.success),'evaluations':int(fit.nfev),
                                      'cost':float(fit.cost),'message':str(fit.message)},'cleanup':cleanup})
        if not cleanup['removed_observations']:break
    return {'success':bool(rounds[-1]['optimization']['success'] and graph.landmarks
                          and not rounds[-1]['cleanup']['removed_observations']),
            'rounds':rounds,'landmarks':len(graph.landmarks)}


def refine_structure(K, poses, graph, features, optimize_focal=True, max_nfev=150,
                     max_error=4., max_rounds=3,optimize_distortion=False,optimize_principal_point=False):
    """Alternate robust BA and geometric cleanup with bounded work."""
    rounds=[]
    for _ in range(max_rounds):
        poses,_,K,info=bundle_adjust(K,poses,graph,features,optimize_focal,max_nfev,optimize_distortion,
                                     optimize_principal_point)
        cleanup=clean_structure(graph,K,poses,features,max_error)
        rounds.append({'optimization':info,'cleanup':cleanup})
        if not cleanup['removed_observations'] or not graph.landmarks:
            break
    return poses,K,{'success':bool(rounds and rounds[-1]['optimization'].get('success')
                                  and not rounds[-1]['cleanup']['removed_observations']),
                    'rounds':rounds,'landmarks':len(graph.landmarks)}


def triangulate(K, poses, uv):
    i,j=poses
    K1,K2=K if isinstance(K,tuple) else (K,K)
    if getattr(K1,'model',None)=='spherical' or getattr(K2,'model',None)=='spherical':
        b1=bearing_from_pixels(K1,uv[0]);b2=bearing_from_pixels(K2,uv[1])
        camera_points=triangulate_bearings(b1,b2,(j[0]@i[0].T,j[1]-j[0]@i[0].T@i[1]))
        return (camera_points-i[1])@i[0]
    P1=np.asarray(K1)@np.c_[i[0],i[1]]; P2=np.asarray(K2)@np.c_[j[0],j[1]]
    uv=(undistort_pixels(K1,uv[0]),undistort_pixels(K2,uv[1]))
    X=cv2.triangulatePoints(P1,P2,uv[0].T.astype(float),uv[1].T.astype(float))
    return (X[:3]/X[3]).T


def filter_triangulated(K, pose1, pose2, xyz, uv1, uv2, max_error=4.0):
    """Keep positive-depth points; max_error is a scalar or two pixel cutoffs."""
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    uv1, uv2 = np.asarray(uv1), np.asarray(uv2)
    R1, t1 = pose1; R2, t2 = pose2
    K1,K2=K if isinstance(K,tuple) else (K,K)
    e1=resection_errors(K1,pose1,xyz,uv1)
    e2=resection_errors(K2,pose2,xyz,uv2)
    camera1=xyz@R1.T+np.asarray(t1).reshape(3);camera2=xyz@R2.T+np.asarray(t2).reshape(3)
    if getattr(K1,'model',None)=='spherical':
        z1=np.sum(camera1*bearing_from_pixels(K1,uv1),axis=1)
    else:z1=camera1[:,2]
    if getattr(K2,'model',None)=='spherical':
        z2=np.sum(camera2*bearing_from_pixels(K2,uv2),axis=1)
    else:z2=camera2[:,2]
    limit1, limit2 = np.broadcast_to(np.asarray(max_error, dtype=float), (2,))
    return (np.isfinite(xyz).all(axis=1) & (z1 > 1e-8) & (z2 > 1e-8)
            & (e1 < limit1) & (e2 < limit2))


def sample_point_colors(image_paths, point_tracks, features):
    """Average source-image colors at each reconstructed track observation."""
    track_ids=list(point_tracks.landmarks)
    track_indices={track_id:index for index,track_id in enumerate(track_ids)}
    totals=np.zeros((len(track_ids),3),dtype=np.uint64)
    counts=np.zeros(len(track_ids),dtype=np.uint32)
    tracks_by_view=[[] for _ in image_paths]
    for track_id,observations in point_tracks.active.items():
        index=track_indices.get(track_id)
        if index is None:continue
        for view,feature_id in observations.items():
            if 0<=view<len(tracks_by_view):tracks_by_view[view].append((index,feature_id))
    for view,observations in enumerate(tracks_by_view):
        if not observations:continue
        image=cv2.imread(str(image_paths[view]),cv2.IMREAD_COLOR)
        if image is None:raise ValueError(f'cannot decode color image {image_paths[view]}')
        coords=np.asarray([features[view][0][feature_id] for _,feature_id in observations])
        pixels=np.rint(coords).astype(int)
        pixels[:,0]=np.clip(pixels[:,0],0,image.shape[1]-1)
        pixels[:,1]=np.clip(pixels[:,1],0,image.shape[0]-1)
        colors=image[pixels[:,1],pixels[:,0],::-1].astype(np.uint64)
        indices=np.asarray([index for index,_ in observations],dtype=int)
        np.add.at(totals,indices,colors)
        np.add.at(counts,indices,1)
    valid=counts>0
    totals[valid]=(totals[valid]+counts[valid,None]//2)//counts[valid,None]
    return np.clip(totals,0,255).astype(np.uint8)


def write_ply(path, xyz, colors=None):
    xyz=np.asarray(xyz,dtype=float).reshape(-1,3)
    if colors is None:colors=np.zeros((len(xyz),3),dtype=np.uint8)
    colors=np.asarray(colors,dtype=np.uint8).reshape(-1,3)
    if len(colors)!=len(xyz):raise ValueError('one RGB color is required for every point')
    with open(path,'w') as f:
        f.write('ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'%len(xyz))
        for p,c in zip(xyz,colors): f.write('%.8g %.8g %.8g %d %d %d\n'%(*p,*c))


def write_openmvg_json(path, image_root, paths, images, K, poses, point_tracks, features):
    """Write an OpenMVG SfM_Data 0.3 JSON scene for downstream tooling."""
    views=[]
    for view_id,(image_path,image) in enumerate(zip(paths,images)):
        h,w=image.shape[:2]
        views.append({'key':view_id,'value':{'polymorphic_id':1073741824,
            'ptr_wrapper':{'id':2147483649+view_id,'data':{'local_path':'',
            'filename':image_path.name,'width':w,'height':h,'id_view':view_id,
            'id_intrinsic':K.view_intrinsics[view_id] if isinstance(K,CameraSet) else 0,'id_pose':view_id}}}})
    structure=[]
    for landmark_id,xyz in point_tracks.landmarks.items():
        observations=sorted(point_tracks.active[landmark_id].items())
        observations=[(view_id,feat_id) for view_id,feat_id in observations if view_id in poses]
        if len(observations)<2: continue
        structure.append({'key':landmark_id,'value':{'X':xyz.tolist(),'observations':[
            {'key':view_id,'value':{'id_feat':feat_id,
             'x':features[view_id][0][feat_id].astype(float).tolist()}}
            for view_id,feat_id in observations]}})
    cameras=K if isinstance(K,CameraSet) else CameraSet({0:K},dict.fromkeys(range(len(images)),0),
                                                     {v:im.shape for v,im in enumerate(images)})
    intrinsics=[];type_ids={}
    for intrinsic,matrix in sorted(cameras.matrices.items()):
        view=next((v for v,k in cameras.view_intrinsics.items() if k==intrinsic),None)
        if view is None:
            h,w=next((shape for v,shape in cameras.shapes.items()
                      if cameras.view_intrinsics.get(v)==intrinsic),(1,1))
        else:h,w=cameras.shapes[view]
        coeff=cameras.distortion[intrinsic];model=cameras.models[intrinsic]
        # Preserve the historical API where callers replace radial arrays directly.
        if model not in ('pinhole_brown_t2','fisheye','spherical'):
            model='pinhole_radial_k1' if len(coeff)==1 else 'pinhole_radial_k3' if len(coeff)==3 else 'pinhole'
        new_type=model not in type_ids
        if new_type:type_ids[model]=len(type_ids)+1
        if model=='spherical':
            value={'polymorphic_id':type_ids[model]+(2147483648 if new_type else 0),
                   'ptr_wrapper':{'id':2147483649+len(intrinsics),
                                  'data':{'value0':{'width':w,'height':h}}}}
            if new_type:value['polymorphic_name']='spherical'
            intrinsics.append({'key':intrinsic,'value':value});continue
        value={'polymorphic_id':type_ids[model]+(2147483648 if new_type else 0),
               'ptr_wrapper':{'id':2147483649+len(intrinsics),'data':{
                   'width':w,'height':h,'focal_length':float(matrix[0,0]),
                   'principal_point':[float(matrix[0,2]),float(matrix[1,2])]}}}
        if new_type:value['polymorphic_name']=model
        if model=='pinhole_radial_k1':value['ptr_wrapper']['data']['disto_k1']=coeff.tolist()
        elif model=='pinhole_radial_k3':value['ptr_wrapper']['data']['disto_k3']=coeff.tolist()
        elif model=='pinhole_brown_t2':value['ptr_wrapper']['data']['disto_t2']=np.r_[coeff,cameras.tangential[intrinsic]].tolist()
        elif model=='fisheye':value['ptr_wrapper']['data']['fisheye']=coeff.tolist()
        intrinsics.append({'key':intrinsic,'value':value})
    data={'sfm_data_version':'0.3','root_path':str(Path(image_root).resolve()),
        'views':views,'intrinsics':intrinsics,
        'extrinsics':[{'key':view_id,'value':{'rotation':R.tolist(),
        'center':(-R.T@t).tolist()}} for view_id,(R,t) in sorted(poses.items())],
        'structure':structure,'control_points':[]}
    Path(path).write_text(json.dumps(data,indent=2)+'\n')


def main():
    total_start=time.perf_counter(); timings={}
    ap=argparse.ArgumentParser()
    ap.add_argument('images'); ap.add_argument('output'); ap.add_argument('--focal',type=float,default=None)
    ap.add_argument('--features',type=int,default=12000); ap.add_argument('--iterations',type=int,default=2500)
    ap.add_argument('--match-ratio',type=float,default=0.6)
    ap.add_argument('--geometric-threshold',type=float,default=2.0,
                    help='maximum pinhole Sampson error in pixels; spherical matching uses AC-NFA')
    ap.add_argument('--ba-interval',type=int,default=3,help='refine after every N new cameras; 0 disables intermediate BA')
    ap.add_argument('--ba-max-evaluations',type=int,default=150)
    ap.add_argument('--cleanup-error',type=float,default=4.,help='maximum observation residual after BA in pixels')
    ap.add_argument('--optimize-principal-point',action='store_true',help='optimize principal point independently for each used intrinsic group')
    ap.add_argument('--optimize-distortion',action='store_true',help='optimize radial and Brown tangential coefficients by intrinsic group')
    ap.add_argument('--fixed-focal',action='store_true',help='keep the supplied focal length fixed during bundle adjustment')
    ap.add_argument('--principal-point',type=float,nargs=2,metavar=('CX','CY'),
                    help='known principal point in pixels; defaults to the image center')
    ap.add_argument('--intrinsics-json',type=Path,
                    help='OpenMVG SfM_Data JSON containing per-view camera calibrations')
    ap.add_argument('--pair-window',type=int,default=10,
                    help='match each image against the next N sorted images; 0 uses exhaustive matching')
    ap.add_argument('--pair-list',type=Path,
                    help='text file containing one pair of image filenames per line; overrides --pair-window')
    ap.add_argument('--seed-pairs',type=int,default=128,
                    help='run AC F/H estimation on at most this many strongest match pairs; 0 uses all pairs')
    ap.add_argument('--matcher',choices=('auto','bf','flann'),default='auto',
                    help='nearest-neighbor backend; auto uses FLANN above two million descriptor pairs')
    args=ap.parse_args(); stage_start=time.perf_counter(); paths,images=load_images(args.images)
    timings['image_loading_seconds']=time.perf_counter()-stage_start
    if args.ba_interval<0 or args.ba_max_evaluations<1:
        ap.error('--ba-interval must be nonnegative and --ba-max-evaluations must be positive')
    if not np.isfinite(args.cleanup_error) or args.cleanup_error<=0:
        ap.error('--cleanup-error must be finite and positive')
    if args.features < 1 or args.iterations < 1:
        ap.error('--features and --iterations must be positive')
    if args.seed_pairs < 0:
        ap.error('--seed-pairs must be nonnegative')
    if args.pair_window < 0:
        ap.error('--pair-window must be nonnegative')
    if not 0.0 < args.match_ratio < 1.0:
        ap.error('--match-ratio must be between 0 and 1')
    if not np.isfinite(args.geometric_threshold) or args.geometric_threshold<=0:
        ap.error('--geometric-threshold must be positive and finite')
    if args.intrinsics_json and (args.focal is not None or args.principal_point is not None):
        ap.error('--intrinsics-json cannot be combined with --focal or --principal-point')
    if args.intrinsics_json:
        K=read_openmvg_intrinsics(args.intrinsics_json,paths,[im.shape for im in images])
        if 'spherical' in K.models.values() and any(model!='spherical' for model in K.models.values()):
            ap.error('spherical and pinhole camera groups cannot be mixed in one reconstruction')
    else:
        matrices={};bindings={};shape_ids={}
        for v,im in enumerate(images):
            shape=im.shape
            if shape not in shape_ids:
                intrinsic=len(shape_ids);shape_ids[shape]=intrinsic
                focal=args.focal if args.focal is not None else .9*shape[1]
                matrices[intrinsic]=camera_matrix(focal,shape,args.principal_point)
            bindings[v]=shape_ids[shape]
        K=CameraSet(matrices,bindings,{v:im.shape for v,im in enumerate(images)})
    stage_start=time.perf_counter(); feats=extract(images,args.features)
    timings['feature_extraction_seconds']=time.perf_counter()-stage_start
    print(f"FEATURES_DONE seconds={timings['feature_extraction_seconds']:.2f}",flush=True)
    if args.pair_list:
        path_to_id={p.name:i for i,p in enumerate(paths)}
        candidate_pairs=[]
        for line_no,line in enumerate(args.pair_list.read_text().splitlines(),1):
            fields=line.split()
            if not fields or fields[0].startswith('#'): continue
            if len(fields)!=2 or fields[0] not in path_to_id or fields[1] not in path_to_id:
                ap.error(f'invalid pair list entry at line {line_no}: expected two known image filenames')
            a,b=(path_to_id[fields[0]],path_to_id[fields[1]])
            if a==b: ap.error(f'pair list line {line_no} refers to the same image twice')
            candidate_pairs.append((min(a,b),max(a,b)))
        candidate_pairs=sorted(set(candidate_pairs))
    elif args.pair_window:
        candidate_pairs=[(i,j) for i in range(len(paths))
                         for j in range(i+1,min(len(paths),i+args.pair_window+1))]
    else:
        candidate_pairs=None
    stage_start=time.perf_counter(); matches=match_all(feats,args.match_ratio,candidate_pairs,args.matcher)
    timings['matching_seconds']=time.perf_counter()-stage_start
    print(f"MATCHING_DONE pairs={len(matches)} seconds={timings['matching_seconds']:.2f}",flush=True)
    raw_match_pairs=len(matches)
    spherical='spherical' in K.models.values()
    geometry_feats=[(bearing_from_pixels(view_camera(K,v),f[0]) if spherical
                     else undistort_pixels(view_camera(K,v),f[0]),f[1]) for v,f in enumerate(feats)]
    stage_start=time.perf_counter(); matches=filter_match_graph(geometry_feats,matches,args.geometric_threshold,
                                                               max_iterations=args.iterations if spherical else 1000,cameras=K)
    timings['geometric_filter_seconds']=time.perf_counter()-stage_start
    print(f"GEOMETRY_FILTER_DONE pairs={len(matches)}/{raw_match_pairs} seconds={timings['geometric_filter_seconds']:.2f}",flush=True)
    point_tracks=TrackGraph(matches)
    print(f"TRACKS_DONE tracks={len(point_tracks.tracks)} conflicts={point_tracks.conflicting_components}",flush=True)
    # Conflicting components must not influence seed scoring either.
    matches={pair:np.asarray([(int(x),int(y)) for x,y in ms
                              if (pair[0],int(x)) in point_tracks.observation_track],dtype=int).reshape(-1,2)
             for pair,ms in matches.items()}
    matches={pair:ms for pair,ms in matches.items() if len(ms)>=8}
    models={}; nfas={}; homographies={}
    seed_candidates=select_seed_candidates(matches,args.seed_pairs)
    stage_start=time.perf_counter()
    for pair in seed_candidates:
        m=matches[pair]
        if len(m)<8: continue
        p1=geometry_feats[pair[0]][0][m[:,0]]; p2=geometry_feats[pair[1]][0][m[:,1]]
        if spherical:
            F,mask,nfa=ac_spherical_essential(p1,p2,images[pair[0]].shape,args.iterations,images[pair[1]].shape)
            H=None;hmask=np.zeros(len(mask),dtype=bool);hnfa=float('inf')
        else:
            F,mask,nfa=ac_fundamental(p1,p2,args.iterations)
            H,hmask,hnfa=ac_homography(p1,p2,max(200,args.iterations//2)) if F is not None else (None,np.zeros(len(p1),bool),float('inf'))
        if F is not None and mask.sum()>=8:
            models[pair]=(F,mask);nfas[pair]=nfa
            homographies[pair]=(H,hmask,hnfa)
    timings['ac_model_estimation_seconds']=time.perf_counter()-stage_start
    print(f"AC_MODELS_DONE estimated_pairs={len(seed_candidates)} valid_pairs={len(models)} seconds={timings['ac_model_estimation_seconds']:.2f}",flush=True)
    if not models: raise RuntimeError('no pair has a valid AC fundamental matrix')
    # Prefer non-planar pairs that support many cheirality-consistent points
    # with useful triangulation angles. F/H support alone favors adjacent,
    # near-degenerate views in ordered image collections.
    stage_start=time.perf_counter(); seed_scores={}; seed_models={}
    for q,(F,fmask) in models.items():
        hmask=homographies[q][1]
        a,b=q; m=matches[q][fmask]
        p1=feats[a][0][m[:,0]]; p2=feats[b][0][m[:,1]]
        try:
            Ka,Kb=view_camera(K,a),view_camera(K,b)
            if spherical:
                Rq,tq,pm,_=decompose_bearing_essential(F,geometry_feats[a][0][m[:,0]],geometry_feats[b][0][m[:,1]])
            else:
                Rq,tq,pm=decompose(Kb.T@F@Ka,(Ka,Kb),p1,p2)
            relative_poses=((np.eye(3),np.zeros(3)),(Rq,tq))
            xyzq=triangulate((Ka,Kb),relative_poses,(p1[pm],p2[pm]))
            goodq=filter_triangulated((Ka,Kb),*relative_poses,xyzq,p1[pm],p2[pm])
            xyzq=xyzq[goodq]
            if len(xyzq)<8:
                seed_scores[q]=0.; continue
            c1=np.zeros(3); c2=-Rq.T@tq
            r1=xyzq-c1; r2=xyzq-c2
            cosine=np.sum(r1*r2,axis=1)/(np.linalg.norm(r1,axis=1)*np.linalg.norm(r2,axis=1)+1e-12)
            angles=np.degrees(np.arccos(np.clip(cosine,-1.,1.)))
            median_angle=float(np.median(angles))
            support=int(fmask.sum()); nonplanar=max(0.,1.-float((hmask&fmask).sum())/max(1,support))
            seed_scores[q]=len(xyzq)*nonplanar*np.sin(np.radians(np.clip(median_angle,0.,90.)))
            seed_models[q]=(Rq,tq,pm,goodq,median_angle)
        except (cv2.error,np.linalg.LinAlgError,ValueError):
            seed_scores[q]=0.
    if not seed_scores or max(seed_scores.values())<=0:
        raise RuntimeError('no pair provides enough cheirality-consistent triangulated points')
    timings['seed_selection_seconds']=time.perf_counter()-stage_start
    pair=max(models,key=lambda q:seed_scores[q])
    i,j=pair; m=matches[pair]; mask=models[pair][1]
    p1=feats[i][0][m[mask,0]]; p2=feats[j][0][m[mask,1]]
    Ki,Kj=view_camera(K,i),view_camera(K,j)
    E=models[pair][0] if spherical else Kj.T@models[pair][0]@Ki
    if pair in seed_models:
        R,t,pm,_,_=seed_models[pair]
    else:
        R,t,pm=decompose(E,(Ki,Kj),p1,p2)
        xyz=triangulate((Ki,Kj),((np.eye(3),np.zeros(3)),(R,t)),(p1[pm],p2[pm]))
        good=filter_triangulated((Ki,Kj),(np.eye(3),np.zeros(3)),(R,t),xyz,p1[pm],p2[pm])
    poses={i:(np.eye(3),np.zeros(3)),j:(R,t)}
    xyz=triangulate((Ki,Kj),(poses[i],poses[j]),(p1[pm],p2[pm]))
    good=filter_triangulated((Ki,Kj),poses[i],poses[j],xyz,p1[pm],p2[pm])
    xyz=xyz[good]
    seed_m=m[mask][pm][good]
    for point,match in zip(xyz,seed_m):
        track_id=point_tracks.observation_track.get((i,int(match[0])))
        if track_id is not None and point_tracks.tracks[track_id].get(j)==int(match[1]):
            point_tracks.set_landmark(track_id,point,{i:int(match[0]),j:int(match[1])})
    stage_start=time.perf_counter(); remaining=set(range(len(paths)))-set(poses)
    attempted=set(); resection_stats={}
    pose_thresholds={i:4.0,j:4.0}
    grow_tracks(point_tracks,K,poses,feats,pose_thresholds)
    refinement_history=[]; cameras_since_ba=0
    while remaining:
        candidates=[]
        for v in sorted(remaining-attempted):
            corr=point_tracks.correspondences(v)
            candidates.append((len(corr),v,corr))
        if not candidates: break
        count,v,corr=max(candidates,key=lambda z:z[0])
        if count<=6: break
        obj=np.array([point_tracks.landmarks[x[1]] for x in corr],np.float64); img=np.array([feats[v][0][x[0]] for x in corr],np.float64)
        pose,inliers,nfa,threshold=ac_resection(obj,img,view_camera(K,v),images[v].shape,args.iterations)
        attempted.add(v)
        if pose is None: continue
        poses[v]=pose
        pose_thresholds[v]=threshold
        resection_stats[paths[v].name]={'correspondences':count,'inliers':int(inliers.sum()),
                                      'nfa_log10':nfa,'threshold_px':threshold}
        ac_inliers=np.flatnonzero(inliers)
        for corr_index in ac_inliers:
            feature_id,track_id=corr[int(corr_index)]
            point_tracks.active[track_id][v]=int(feature_id)
        grow_tracks(point_tracks,K,poses,feats,pose_thresholds,view=v)
        remaining.remove(v)
        cameras_since_ba+=1
        if args.ba_interval and cameras_since_ba>=args.ba_interval:
            poses,K,refinement=refine_structure(K,poses,point_tracks,feats,not args.fixed_focal,
                                                args.ba_max_evaluations,args.cleanup_error,optimize_distortion=args.optimize_distortion,
                                                optimize_principal_point=args.optimize_principal_point)
            refinement_history.append({'cameras':len(poses),'result':refinement})
            cameras_since_ba=0
        attempted.clear()  # A larger reconstruction may now support previously failed views.
    timings['incremental_registration_seconds']=time.perf_counter()-stage_start
    print(f"REGISTRATION_DONE cameras={len(poses)}/{len(paths)} seconds={timings['incremental_registration_seconds']:.2f}",flush=True)
    stage_start=time.perf_counter(); poses,K,ba_info=refine_structure(K,poses,point_tracks,feats,
            not args.fixed_focal,args.ba_max_evaluations,args.cleanup_error,optimize_distortion=args.optimize_distortion,
                                                optimize_principal_point=args.optimize_principal_point)
    timings['bundle_adjustment_seconds']=time.perf_counter()-stage_start
    print(f"BA_DONE landmarks={len(point_tracks.landmarks)} seconds={timings['bundle_adjustment_seconds']:.2f}",flush=True)
    points=point_tracks.points()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    stage_start=time.perf_counter(); colors=sample_point_colors(paths,point_tracks,feats)
    write_ply(out/'cloud.ply',points,colors)
    write_openmvg_json(out/'sfm_data.json',args.images,paths,images,K,poses,point_tracks,feats)
    timings['export_seconds']=time.perf_counter()-stage_start
    residuals=[]
    for track_id,observations in point_tracks.active.items():
        X=point_tracks.landmarks[track_id]
        for view_id,feature_id in observations.items():
            error=resection_errors(view_camera(K,view_id),poses[view_id],X[None],feats[view_id][0][feature_id:feature_id+1])[0]
            if np.isfinite(error): residuals.append(float(error))
    status={'method':'standalone Python AC-SfM; OpenMVG-compatible JSON export',
        'images':[p.name for p in paths],'registered_cameras':len(poses),
        'candidate_image_pairs':(len(candidate_pairs) if candidate_pairs is not None else len(paths)*(len(paths)-1)//2),
        'matched_image_pairs':len(matches),
        'raw_matched_image_pairs':raw_match_pairs,
        'geometric_threshold_px':args.geometric_threshold,
        'seed_candidate_pairs':len(seed_candidates),
        'matcher_backend':args.matcher,'pair_window':args.pair_window,
        'registered_images':[paths[k].name for k in sorted(poses)],
        'unregistered_images':[p.name for k,p in enumerate(paths) if k not in poses],
        'landmarks':len(points),'focal_px':float(view_camera(K,0)[0,0]) if len(K.matrices)==1 and not spherical else None,
        'principal_point_px':view_camera(K,0)[:2,2].tolist() if len(K.matrices)==1 and not spherical else None,
        'camera_intrinsics':{str(k):{'focal_px':None if K.models[k]=='spherical' else float(m[0,0]),
                                  'principal_point_px':None if K.models[k]=='spherical' else m[:2,2].tolist(),
                                  'radial_coefficients':K.distortion[k].tolist(),
                                  'tangential_coefficients':K.tangential[k].tolist(),'model':K.models[k]}
                             for k,m in K.matrices.items()},
        'view_intrinsics':{paths[v].name:k for v,k in K.view_intrinsics.items()},
        'intrinsics_source':str(args.intrinsics_json) if args.intrinsics_json else 'command-line or image-size heuristic',
        'focal_optimized':not args.fixed_focal and not spherical,'initial_pair':[paths[i].name,paths[j].name],
        'initial_pair_ac_f_inliers':int(mask.sum()),
        'initial_pair_model':'spherical_essential' if spherical else 'fundamental',
        'initial_pair_ac_h_inliers':int(homographies[pair][1].sum()),
        'initial_pair_median_parallax_deg':float(seed_models[pair][4]) if pair in seed_models else None,
        'initial_pair_seed_score':float(seed_scores[pair]),
        'initial_pair_nfa_log10':float(nfas[pair]),
        'reprojection_rmse_px':float(np.sqrt(np.mean(np.square(residuals)))) if residuals else None,
        'reprojection_median_px':float(np.median(residuals)) if residuals else None,
        'bundle_adjustment':'SciPy sparse robust least_squares with analytic Jacobian',
        'bundle_adjustment_result':ba_info,
        'incremental_refinements':refinement_history,
        'ba_interval':args.ba_interval,'cleanup_error_px':args.cleanup_error,
        'distortion_optimized':args.optimize_distortion and not spherical,
        'principal_point_optimized':args.optimize_principal_point and not spherical,
        'resection_method':'six-point spherical bearing DLT with AC-NFA and angular LM refinement' if spherical else 'six-point EPnP with AC-NFA support selection and LM refinement',
        'resections':resection_stats,
        'tracks':{'valid_components':len(point_tracks.tracks),
                  'conflicting_components':point_tracks.conflicting_components,
                  'observations':sum(len(o) for o in point_tracks.active.values()),
                  'length_histogram':{str(n):sum(len(o)==n for o in point_tracks.active.values())
                                      for n in sorted({len(o) for o in point_tracks.active.values()})}},
        'timings_seconds':timings,
        'poses':{paths[k].name:{'R':v[0].tolist(),'t':v[1].tolist()} for k,v in poses.items()}}
    (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(f'Python SfM: {len(poses)}/{len(paths)} cameras, {len(points)} landmarks; seed={paths[i].name},{paths[j].name}')


if __name__=='__main__': main()

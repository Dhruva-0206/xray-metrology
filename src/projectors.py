"""Independent ray-driven forward models for stress testing.

The study projector rotates the image and sums columns. These models instead trace each ray
through the attenuation map with bilinear sampling, in parallel or divergent (fan) geometry, and
optionally add a polychromatic spectrum with beam hardening, scatter and detector crosstalk.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

N = 128
C = (N-1)/2
STEP = .25
# Effective spectrum (relative weight, attenuation relative to the monochromatic study value).
# Higher energies attenuate less, which hardens the beam along long paths.
SPECTRUM = (np.array([.25,.45,.30]),np.array([1.45,1.,.72]))


def _integrate(image,sy,sx,dy,dx,length):
    """Line integrals from start points (s) along unit directions (d) over length pixels."""
    s = np.arange(0,length,STEP)+STEP/2
    y = sy[...,None]+dy[...,None]*s
    x = sx[...,None]+dx[...,None]*s
    v = map_coordinates(image,[y.ravel(),x.ravel()],order=1,mode="constant",cval=0.)
    return v.reshape(y.shape).sum(-1)*STEP


def parallel(image,theta):
    """Detector coordinate t = x cos(theta) + y sin(theta), matching the study convention."""
    t = np.arange(N)-C
    out = np.empty((N,len(theta)))
    for k,a in enumerate(np.deg2rad(theta)):
        ex,ey = np.cos(a),np.sin(a)          # detector direction
        dx,dy = -ey,ex                       # ray direction
        L = 2*N
        sx = C+t*ex-dx*L/2
        sy = C+t*ey-dy*L/2
        out[:,k] = _integrate(image,sy,sx,np.full(N,dy),np.full(N,dx),L)
    return out


def fan(image,theta,source=320.,detector=640.):
    """Flat-detector fan beam. Bin pitch is chosen so one bin equals one pixel at the isocentre.

    The source sits at distance `source` from the rotation centre, opposite the detector side,
    and each view keeps the study's angle so the central ray is the parallel ray through C.
    """
    mag = detector/source
    t = (np.arange(N)-C)*mag                   # detector positions
    out = np.empty((N,len(theta)))
    for k,a in enumerate(np.deg2rad(theta)):
        ex,ey = np.cos(a),np.sin(a)
        nx,ny = -ey,ex                         # central ray direction
        px,py = C-nx*source,C-ny*source        # source position
        qx = px+nx*detector+t*ex
        qy = py+ny*detector+t*ey
        dx,dy = qx-px,qy-py
        norm = np.hypot(dx,dy)
        dx,dy = dx/norm,dy/norm
        # Start where rays enter the region around the image.
        start = source-N
        out[:,k] = _integrate(image,py+dy*start,px+dx*start,dy,dx,2*N)
    return out


def random_physics(rng):
    """Training-time nuisance draw: spectrum shape, scatter fraction and crosstalk."""
    w = rng.dirichlet([3,4,3])
    r = np.sort(rng.uniform([1.2,.9,.6],[1.7,1.1,.85]))[::-1]
    return dict(spectrum=(w,r),scatter=rng.uniform(0,.08),crosstalk=rng.uniform(0,1))


def expected(line,scale,blur,physics=False,scatter=.04,crosstalk=.6,spectrum=SPECTRUM):
    """Expected transmission per incident photon for a line-integral sinogram."""
    if physics:
        w,r = spectrum
        mu = (w[:,None,None]*np.exp(-scale*r[:,None,None]*line[None])).sum(0)
        primary = gaussian_filter1d(mu,blur,axis=0)
        # Smooth scatter proportional to the attenuated fraction in each view.
        lost = 1-primary.mean(0,keepdims=True)
        spread = gaussian_filter1d(np.broadcast_to(lost,primary.shape).copy(),20,axis=0)
        out = primary+scatter*spread
        return gaussian_filter1d(out,crosstalk,axis=0) if crosstalk>0 else out
    return gaussian_filter1d(np.exp(-scale*line),blur,axis=0)

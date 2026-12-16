"""Estimate opposing surfaces from an enhanced 128x128 crop alone."""
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.special import logsumexp

WIDTHS=(.6,1.6,3.2)
OFFSETS=(-.45,0.,.45)


def frame(a):
    # Two weighted centroids, initialized by the same coarse crop for all scenes.
    y,x=np.indices(a.shape,dtype=float)
    points=np.array([[63.5,47.5],[63.5,79.5]])
    w=np.clip((gaussian_filter(a,.6)-.2)/.6,0,1)
    for _ in range(5):
        dist=(y-points[:,0,None,None])**2+(x-points[:,1,None,None])**2
        region=dist.argmin(0)
        for i in (0,1):
            weights=w*(region==i)*(dist[i]<19**2)
            if weights.sum()<120:
                raise ValueError("Cannot localize two joints")
            points[i]=[np.average(y,weights=weights),np.average(x,weights=weights)]
    mid=points.mean(0)
    direction=points[1]-points[0]
    dy,dx=direction/np.linalg.norm(direction)
    return mid,dy,dx


def fit(a):
    if a.shape!=(128,128) or not np.isfinite(a).all():
        raise ValueError("Invalid crop")
    mid,dy,dx=frame(a)
    u=np.arange(-11,11.01,.25)
    v=np.r_[np.arange(-9,-3.5,.5),np.arange(4,9.1,.5)]
    p,q=np.meshgrid(u,v)
    samples=map_coordinates(a,[mid[0]+p*dy+q*dx,mid[1]+p*dx-q*dy],order=1)
    # Use edge flanks outside the estimated neck, never the class or true radii.
    valley=samples[:,20:-20].argmin(1)+20
    grid=np.arange(len(u))[None,:]
    l=np.where((grid<valley[:,None])&(samples>=.5),grid,-1).max(1)
    r=np.where((grid>valley[:,None])&(samples>=.5),grid,len(u)).min(1)
    valid=(l>=0)&(r<len(u))&(samples[np.arange(len(v)),valley]<.5)
    weak=valid.sum()<6
    if weak:
        # Fixed conservative fallback retained as an explicit diagnostic.
        center,gap,cl,cr=0.,1.,.04,.04
    else:
        rows=np.flatnonzero(valid)
        def crossing(i,step):
            a0=samples[rows,i]
            return u[i]+step*.25*(a0-.5)/np.maximum(a0-samples[rows,i+step],1e-8)
        def curve(z,sign):
            design=np.stack([np.ones(len(z)),sign*v[valid]**2],axis=1)
            coeff=np.linalg.lstsq(design,z,rcond=None)[0]
            keep=np.abs(design@coeff-z)<.75
            if keep.sum()>=5:
                coeff=np.linalg.lstsq(design[keep],z[keep],rcond=None)[0]
            curvature=np.clip(coeff[1],.012,.095)
            return np.median(z-sign*curvature*v[valid]**2),curvature
        left,cl=curve(crossing(l[valid],1),-1)
        right,cr=curve(crossing(r[valid],-1),1)
        center=np.clip((left+right)/2,-4,4)
        gap=np.clip(right-left,.25,9.)
    return np.array([*mid,dy,dx,center,gap,cl,cr,valid.sum(),weak],float)


def templates(a):
    return render_templates(a,fit(a))


def render_templates(a,pars):
    y0,x0,dy,dx,center,gap,cl,cr=pars[:8]
    y,x=np.indices(a.shape)
    u=(y-y0)*dy+(x-x0)*dx-center
    v=(y-y0)*dx-(x-x0)*dy
    patch=(abs(u)<8)&(abs(v)<4)
    U,V=u[patch],v[patch]
    result=np.broadcast_to(a,(12,*a.shape)).astype("f",copy=True)
    # For each assumed gap, a matched open shape and three bridge widths.
    for j,offset in enumerate(OFFSETS):
        g=max(.2,gap+offset)
        coverage=np.zeros((4,len(U)))
        for b in (-.375,-.125,.125,.375):
            for c in (-.375,-.125,.125,.375):
                s=U+b*dx+c*dy
                t=V-b*dy+c*dx
                body=(s<=-g/2-cl*t*t)|(s>=g/2+cr*t*t)
                coverage[0]+=body
                for k,width in enumerate(WIDTHS):
                    coverage[k+1]+=body|(abs(t)<=width/2)
        result[4*j:4*j+4,patch]=coverage/16
    return result,pars


def support(cost):
    """Equal prior class mass with uniform nuisance weights within each class."""
    c=np.asarray(cost).reshape(*cost.shape[:-1],3,4)
    open_nll=np.log(3)-logsumexp(-c[...,0],axis=-1)
    bridge_nll=np.log(9)-logsumexp(-c[...,1:],axis=(-2,-1))
    return open_nll-bridge_nll

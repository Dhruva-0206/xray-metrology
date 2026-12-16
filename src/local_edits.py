"""Matched local edits for a 2D prelocalized pair."""
import numpy as np

WIDTHS=(1.6,2.6,3.6)


def alternatives(image,centers):
    """Return unmodified, three split and three joined images."""
    a=np.asarray(image,dtype=np.float32)
    if a.shape!=(128,128) or not np.isfinite(a).all():
        raise ValueError("Invalid input image")
    direction=centers[1]-centers[0]
    length=np.linalg.norm(direction)
    if length<16:
        raise ValueError("Expected separated seed locations")
    dy,dx=direction/length
    y,x=np.indices(a.shape)-centers.mean(0)[:,None,None]
    u=x*dx+y*dy
    v=y*dx-x*dy
    axis=(abs(v)<=1.25)&(abs(u)<=5)
    bins=np.rint(u[axis]).astype(int)+5
    profile=np.bincount(bins,weights=a[axis],minlength=11)/np.maximum(
        1,np.bincount(bins,minlength=11))
    center=int(np.argmin(profile))-5
    # All hypotheses share the background. The open slot spans the target
    # joints, while the joining strip extends to both known seed centers.
    splits=[]; joins=[]
    for width in WIDTHS:
        slot=np.clip(width/2+.5-abs(u-center),0,1)*(abs(v)<22)
        link=np.clip(width/2+.5-abs(v),0,1)*(abs(u)<=length/2+1)
        splits.append(a*(1-slot))
        joins.append(a+(1-a)*link)
    return np.stack([a,*splits,*joins]).astype("f")


def evidence(cost):
    """Positive means the best joined alternative has lower cost."""
    if cost.shape[-1]!=6:
        raise ValueError("Expected 3+3 hypotheses")
    return cost[...,:3].min(-1)-cost[...,3:].min(-1)

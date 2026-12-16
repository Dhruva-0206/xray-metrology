"""Controlled development sensitivity study. No new model selection."""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from src.bridge_v2 import geometry
from src.fit_surfaces import fit, render_templates, support
from src.shape_mix import OUT as PREV, BANK, VISIBLE, AVAILABLE, forward, nll

OUT = PREV.parent/"localization_v2"
START = 80
STOP = 160


def adjusted(pars, axial=0., transverse=0., gap=0.):
    p = pars.copy()
    dy,dx = p[2:4]
    p[:2] += [axial*dy+transverse*dx,axial*dx-transverse*dy]
    p[5] = max(.25,p[5]+gap)
    return p


def variants(pars, blur):
    yield "reference",pars,1.,blur
    for sign,label in [(-1,"minus"),(1,"plus")]:
        for key in ("axial","transverse","gap"):
            yield key+"_"+label,adjusted(pars,**{key:sign}),1.,blur
        yield "outer_"+label,pars,1.+sign*.10,blur
    yield "clip_outer",pars,None,blur
    yield "blur_swap",pars,1.,.95 if blur<.5 else .35


def diagnostic(pars,g):
    # No bridge width, slot or class enters the template fit.
    p = pars.copy()
    p[:2] = g["origin_xy"][::-1]
    a = np.deg2rad(g["angle_deg"])
    p[2:5] = [np.sin(a),np.cos(a),0.]
    yield "known_pose",p.copy(),False
    p[5] = g["gap_px"]
    yield "known_pose_gap",p,False
    yield "known_outer",pars,True
    yield "known_both",p,True


def outside():
    y,x = np.indices((128,128))
    return (x-63.5)**2+(y-63.5)**2>20**2


def forecast(image,pars,blur,flux,external):
    lib,_ = render_templates(image,pars)
    cost = np.square(lib-image).sum((1,2)).reshape(3,4)
    initial = cost[:,0].min()-cost[:,1:].min()
    mask = outside()
    if not np.array_equal(lib[:,mask],np.broadcast_to(image[mask],lib[:,mask].shape)):
        raise ValueError("Template overlaps exterior")
    lib[:,mask] = external
    mu = forward(lib,blur,flux)
    root = np.sqrt(mu).reshape(3,4,128,120)
    score = ((root[:,1:]-root[:,:1])**2).sum(2).mean((0,1))
    return initial,mu,int(AVAILABLE[score[AVAILABLE].argmax()])


def run(n):
    g = geometry("development",n,10000+n)
    mask = outside()
    np.testing.assert_array_equal(g["clean"][0,mask],g["clean"][1,mask])
    result = []
    with np.load(BANK/f"{n}.npz") as z:
        blur = float(z["blur"])
        assert blur==g["blur"]
        for k,image in enumerate(z["images"]):
            p = fit(image)
            flux = (2000,20000)[k//2]
            ext = image[mask]
            trials = [(name,pars,b,np.clip(ext,0,1) if s is None else ext*s)
                      for name,pars,s,b in variants(p,blur)]
            trials.extend((name,pars,blur,g["clean"][0,mask] if exact else ext)
                          for name,pars,exact in diagnostic(p,g))
            ref = None
            bank = z["banks"][k]
            for name,pars,b,outer in trials:
                first,mu,j = forecast(image,pars,b,flux,outer)
                if ref is None:
                    ref = j
                current = nll(mu[:,:,VISIBLE],bank[:,VISIBLE])
                mix = float(support(current))
                def update(angle):
                    return float(support(current+nll(mu[:,:,angle],bank[:,angle])))-mix
                result.append(dict(scene=n,slot=k%2,flux=flux,variant=name,index=j,initial=first,
                                   mix=mix,selected=update(j),fixed=update(ref),weak=int(p[-1]),
                                   center_error=np.linalg.norm(p[:2]+p[4]*p[2:4]-g["origin_xy"][::-1]),
                                   gap_error=abs(p[5]-g["gap_px"]),
                                   outer_rmse=np.sqrt(np.mean((ext-g["clean"][0,mask])**2))))
    return result


def main():
    OUT.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool,(OUT/"features.csv").open("x",newline="") as f:
        for n,rows in enumerate(pool.map(run,range(START,STOP))):
            if n==0:
                w = csv.DictWriter(f,fieldnames=rows[0])
                w.writeheader()
            w.writerows(rows)
            if n%10==9:
                print(n+1,"scenes",flush=True)


if __name__=="__main__":
    main()

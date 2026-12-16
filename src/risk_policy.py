"""Capacity-constrained review. Predictions and budgets only, no labels."""
import numpy as np
from scipy.stats import rankdata

SHARES=(.75,.50,.25)
NAMES=("image","combined","miss_first","balanced","alarm_first",
       "image_miss_first","image_balanced","image_alarm_first")


def priority(x):
    if x.shape[-1]!=4 or not np.isfinite(x).all():
        raise ValueError("Expected finite strength, center cap, image and projection features")
    side=np.where(x[...,0]>=.5,1,-1)
    margin=rankdata(abs(x[...,0]-.5),axis=-1)
    im=rankdata(side*x[...,2],axis=-1)
    ct=rankdata(side*x[...,3],axis=-1)
    return margin+im,2*margin+im+ct


def allocate(x,quota,tie):
    """Select a fixed batch. Charge mandatory cases first and spill unused slots."""
    if not isinstance(quota,(int,np.integer)) or not 0<=quota<=x.shape[-2]:
        raise ValueError("Invalid batch quota")
    tie=np.broadcast_to(tie,x.shape[:-1])
    mandatory=x[...,1]<.5
    remaining=quota-mandatory.sum(-1,keepdims=True)
    if (remaining<0).any():
        raise ValueError("Mandatory reviews exceed budget")
    clear=(x[...,0]<.5)&~mandatory
    flagged=(x[...,0]>=.5)&~mandatory
    image,combined=priority(x)

    def position(score,eligible):
        order=np.lexsort((tie,score,~eligible),axis=-1)
        pos=np.empty_like(order)
        np.put_along_axis(pos,order,np.broadcast_to(np.arange(order.shape[-1]),order.shape),axis=-1)
        return pos

    result=[mandatory|(position(score,~mandatory)<remaining) for score in (image,combined)]
    # Geometry is the prior miss comparator. Counts are tested on the alarm queue.
    pass_rank=position(image,clear)
    for alarm_score in (combined,image):
        fail_rank=position(alarm_score,flagged)
        for share in SHARES:
            slots=np.floor(remaining*share+.5).astype(int)
            slots=np.clip(slots,np.maximum(0,remaining-flagged.sum(-1,keepdims=True)),
                          clear.sum(-1,keepdims=True))
            result.append(mandatory|(clear&(pass_rank<slots))|(flagged&(fail_rank<remaining-slots)))
    return np.stack(result,axis=-2)

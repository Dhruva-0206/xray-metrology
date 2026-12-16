"""Paired horizon experiment, with a separate output tree."""
from train_bridge import main, OUT

if __name__=="__main__":
    main(seeds=(42,),out=OUT.parent/"horizon_v1",epochs=20,patience=4)

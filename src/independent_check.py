from src.independent_prepare import OUT, locked
from src.calibration_check import main

if __name__=="__main__":
    _,_,keys = locked()
    main(OUT,"test",keys)
    (OUT/"verified").touch(exist_ok=False)

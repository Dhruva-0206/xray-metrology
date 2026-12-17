"""Verify the selected 15-view method against stored checkpoint calls."""
import json

from src.acquisition_cost import HASH, OUT, DOMAINS
from src.integrated import SETS, VISIBLE, inspect, load, locked, decide
from src.integrated_bank import BASE, network, simulate

SELECTION = BASE/"docs/acquisition_selection.json"


def selected_detector():
    choice = json.loads(SELECTION.read_text())
    if choice["selected"]!="initial_15" or choice["integrated_sha256"]!=HASH:
        raise ValueError("Unexpected acquisition selection")
    models,record = locked(HASH)
    net = network()

    def run(read,flux,blur):
        return inspect(read,flux,blur,net,models,record,max_views=15)

    return run,models,record


def main():
    if json.loads((OUT/"selection.json").read_text())!=json.loads(SELECTION.read_text()):
        raise ValueError("Selection did not reproduce")
    run,models,record = selected_detector()
    for group in DOMAINS:
        x,_,_ = load(group)
        first,n = SETS[group]
        for scene in (0,n//2,n-1):
            _,bank,blur,_ = simulate((group,first+scene,scene))
            for k in range(4):
                seen = []

                def read(j):
                    seen.append(j)
                    if j not in VISIBLE:
                        raise ValueError("Hidden view requested")
                    return bank[k,:,j]

                history,path = run(read,(2000,20000)[k//2],blur)
                score = models[0].decision_function(x[scene,k,0,0][None])[0]
                expected = decide(score,0,record,.95)[0]
                if seen!=list(VISIBLE) or path!=seen or history[-1][:2]!=(15,expected):
                    raise ValueError("Live 15-view disagreement")
        print(group,"12 traces passed")


if __name__=="__main__":
    main()

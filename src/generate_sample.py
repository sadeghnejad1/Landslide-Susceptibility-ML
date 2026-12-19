"""Regenerate the bundled artificial classification dataset exactly."""
import csv
import math
import random
from pathlib import Path
SEED=71
BASE=Path(__file__).resolve().parents[1]
def generate(path:Path)->None:
    """Write 288 synthetic grouped records using a fixed random seed."""
    rng=random.Random(SEED)
    with path.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow(["group","slope_deg","rain_mm","ndvi","wetness","label"])
        for group in range(12):
            for _ in range(24):
                slope=rng.uniform(2,50);rain=rng.uniform(0,150);vegetation=rng.uniform(.05,.95);wetness=rng.uniform(0,1)
                logit=(slope-23)*.12+(rain-65)*.017-(vegetation-.5)*2+(wetness-.5)*2+rng.uniform(-1,1)
                label=int(rng.random()<1/(1+math.exp(-logit)))
                writer.writerow([group,round(slope,3),round(rain,3),round(vegetation,3),round(wetness,3),label])
if __name__=="__main__":
    generate(BASE/"data"/"synthetic.csv")

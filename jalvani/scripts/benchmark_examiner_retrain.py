"""Retrain the examiner workflow on the project's older labeled GWSD dataset."""
import json
from pathlib import Path
import subprocess
import sys
import uuid

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.core import DATA, ROOT, save
from backend.examiner_data import group, normalize
from scripts.evaluate_indic_transfer import screened

def main():
    frame=pd.read_json(DATA/"GWSD-audited-v1.json",orient="table")
    frame=frame[frame.language.isin(("Hindi","Bengali"))].copy()
    frame["source_group_id"]=frame.guid
    frame["text"]=frame.text.map(normalize)
    checked=group(frame.drop(columns="guid"))
    priority=checked.groupby("guid").split.agg(lambda v:"test" if "test" in set(v) else "validation" if "validation" in set(v) else "train")
    supported=checked[checked.split==checked.guid.map(priority)]
    comparable,audit=screened()
    supported=supported[(supported.split!="test") | supported.source_group_id.isin(comparable.guid)]
    scratch=ROOT/"logs"/("examiner-gwsd-"+uuid.uuid4().hex[:8])
    scratch.mkdir()
    for split,rows in supported.groupby("split"):
        rows[["text","label","language","source_group_id"]].to_csv(scratch/(split+".csv"),index=False,encoding="utf-8")
    path=scratch/"retrained"
    cli=[sys.executable,"-u",str(ROOT/"scripts/examiner.py")]
    subprocess.run([*cli,"train","--train",str(scratch/"train.csv"),"--validation",str(scratch/"validation.csv"),
                    "--workspace",str(path),"--models","indicbert","muril","--epochs","3","--length","112",
                    "--batch","8","--accumulation","2","--device","cuda"],check=True)
    target=scratch/"test-metrics.json"
    subprocess.run([*cli,"score","--test",str(scratch/"test.csv"),"--workspace",str(path),"--output",str(target)],check=True)
    selection=json.loads((path/"selection.json").read_text(encoding="utf-8"))
    result=dict(source="GWSD-audited-v1.json",rows_before=frame.split.value_counts().to_dict(),
                rows_used=supported.split.value_counts().to_dict(),transfer_audit=audit,selection=selection,
                test=json.loads(target.read_text(encoding="utf-8")),workspace=str(path),
                config=dict(models=["indicbert","muril"],epochs=3,length=112,batch=8,accumulation=2))
    save(ROOT/"research/examiner-gwsd-retrain.json",result)
if __name__=="__main__":
    main()

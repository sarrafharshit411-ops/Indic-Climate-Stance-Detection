import argparse
from core import *
from inference import load_model
def evaluate(r):
    d=dataset(r['dataset'])
    validate(d)
    restored=load_model(r)
    for split in ['validation','test']:
        subset=d[d.split==split]
        pred=restored.predict(subset.text)
        r[split]=classification_report(subset.label,pred,labels=LABELS,output_dict=True,zero_division=0)
        r[split]['accuracy']=accuracy_score(subset.label,pred)
        r[split]['confusion']=confusion_matrix(subset.label,pred,labels=LABELS).tolist()
    r['status']='READY'
    save(RUNS/(r['id']+'.json'),r)
if __name__=='__main__':
    for path in RUNS.glob('*.json'):
        record=json.loads(path.read_text())
        if record['status']=='TRAINED': evaluate(record)


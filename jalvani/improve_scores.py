"""Run from the project root. Tune only on validation, then score the saved winner."""
from backend.core import *
from backend.semantic import BASE, SemanticStance
from huggingface_hub import snapshot_download
from sklearn.svm import SVC
from sklearn.metrics import f1_score

def run(name='GWSD-overlap-filtered.json',language='All'):
    if name not in [p.name for p in DATA.glob('*.json')]+[BUILTIN]: raise ValueError('Unknown dataset')
    d=dataset(name)
    validate(d)
    if language!='All':
        d=d[d.language==language]
        validate(d)
    uid=uuid.uuid4().hex
    path=RUNS/(uid+'.json')
    record=dict(id=uid,model='Multilingual MiniLM + SVM',dataset=name,language=language,start=time.time(),status='TRAINING',seed=42,candidates=[])
    save(path,record)
    try:
        snapshot=snapshot_download(BASE,revision='e8f8c211226b894fcb81acc59f3b34ba3efd5f42',allow_patterns=['model.safetensors','config.json','tokenizer.json','tokenizer_config.json','sentencepiece.bpe.model'])
        encoder=SemanticStance(Path(snapshot).name,None)
        record['encoder']=BASE
        record['revision']=encoder.revision
        tr=d[d.split=='train']
        val=d[d.split=='validation']
        x=encoder.encode(tr.text)
        v=encoder.encode(val.text)
        best=-1
        for kernel in ['linear','rbf']:
            for c in [.3,1,4,16]:
                for weight in [None,'balanced']:
                    config=dict(kernel=kernel,C=c,class_weight=weight)
                    clf=SVC(**config).fit(x,tr.label)
                    score=f1_score(val.label,clf.predict(v),labels=LABELS,average='macro')
                    record['candidates'].append(dict(**config,validation_macro_f1=score))
                    if score>best:
                        best=score
                        encoder.classifier=clf
                        record['config']=config
        checkpoint=STORAGE/'models'/(uid+'.joblib')
        joblib.dump(encoder,checkpoint)
        restored=joblib.load(checkpoint)
        for split in ['validation','test']:
            subset=d[d.split==split]
            pred=restored.predict(subset.text)
            report=classification_report(subset.label,pred,labels=LABELS,output_dict=True,zero_division=0)
            report['confusion']=confusion_matrix(subset.label,pred,labels=LABELS).tolist()
            report['language_macro_f1']={lang:f1_score(subset.label[subset.language==lang],pred[subset.language==lang],labels=LABELS,average='macro') for lang in subset.language.unique()}
            record[split]=report
        record.update(checkpoint=str(checkpoint),status='READY')
    except Exception:
        record.update(status='FAILED',error=traceback.format_exc())
    record['seconds']=time.time()-record['start']
    save(path,record)
    print(json.dumps(record,indent=2))
    if record['status']!='READY': raise SystemExit(1)
if __name__=='__main__': run(*sys.argv[1:])



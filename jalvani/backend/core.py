from pathlib import Path
import os, json, zipfile, uuid, time, sys, traceback
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

ROOT = Path(__file__).resolve().parents[1]
STORAGE = Path(os.environ.get('GWSD_STORAGE',ROOT))
DATA = STORAGE / 'datasets'
RUNS = STORAGE / 'experiments'
LABELS = ['AGREE','DISAGREE','NEUTRAL']
ALIASES = dict.fromkeys('agree agrees favor favour'.split(),'AGREE') | dict.fromkeys('against disagree disagrees'.split(),'DISAGREE') | dict.fromkeys(['neutral','none'],'NEUTRAL')
KINDS = ['Logistic regression','Word SVM','Word + character SVM','Balanced word + character SVM']
LANGS = ['English','Hindi','Bengali']
BUILTIN = 'GWSD multilingual archive'

def dataset(name):
    if name != BUILTIN:
        return pd.read_json(DATA / name,orient='table')
    with zipfile.ZipFile(next(DATA.glob('*All_Languages*.zip'))) as archive:
        parts = []
        for split in ['train','validation','test']:
            wide = pd.read_csv(archive.open(f'Multilingual/{split}.csv'),keep_default_na=False)
            for lang,col in zip(LANGS,['sentence','text_hindi','text_bengali']):
                parts.append(pd.DataFrame(dict(text=wide[col],label=wide.majority_label.map(ALIASES),language=lang,split=split,guid=wide.guid)))
    return pd.concat(parts,ignore_index=True)

def validate(d, splits=("train","validation","test")):
    if d.text.isna().any() or d.text.str.strip().eq('').any() or not d.label.isin(LABELS).all():
        raise ValueError('Empty text or unrecognized label.')
    if set(d.split)!=set(splits):
        raise ValueError(f'Expected splits: {list(splits)}')
    for key in ['text','guid']:
        if key in d and d.groupby(d[key].astype(str).str.strip().str.casefold()).split.nunique().max()>1:
            raise ValueError(f'Overlapping {key} across splits. Review the dataset.')

def save(path,record):
    if isinstance(record,dict) and record.get('status') in {'TRAINING','RUNNING'} and 'worker_pid' not in record:
        import psutil
        process=psutil.Process()
        record.update(worker_pid=process.pid,worker_started=process.create_time())
        if os.environ.get('GWSD_WORKER_LOG'):record['worker_log']=os.environ['GWSD_WORKER_LOG']
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(record,indent=2),encoding='utf8')
    for attempt in range(12):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt==11: raise
            time.sleep(min(.05*2**attempt,.5))

def train(name,kind,language,seed,c,word_max=2,char_max=5,lowercase=True):
    uid=uuid.uuid4().hex
    path=RUNS / (uid+'.json')
    r=dict(id=uid,dataset=name,model=kind,language=language,seed=seed,C=c,word_max=word_max,char_max=char_max,lowercase=lowercase,start=time.time(),status='TRAINING')
    save(path,r)
    try:
        d=dataset(name)
        validate(d)
        if language!='All': d=d[d.language==language]
        validate(d)
        fit=d[d.split=='train']
        if set(fit.label)!=set(LABELS): raise ValueError('The training split needs examples of all three stances.')
        word=TfidfVectorizer(ngram_range=(1,word_max),lowercase=lowercase,token_pattern=r'(?u)\S+',sublinear_tf=True)
        features=word if kind in KINDS[:2] else FeatureUnion([('word',word),('char',TfidfVectorizer(analyzer='char',ngram_range=(3,char_max),lowercase=lowercase,max_features=80000))])
        clf=LogisticRegression(C=c,max_iter=500,random_state=seed) if kind==KINDS[0] else LinearSVC(C=c,class_weight='balanced' if kind==KINDS[3] else None,random_state=seed)
        model=Pipeline([('features',features),('classifier',clf)]).fit(fit.text,fit.label)
        checkpoint=STORAGE/'models'/(uid+'.joblib')
        joblib.dump(model,checkpoint)
        model=joblib.load(checkpoint)
        for split in ['validation','test']:
            subset=d[d.split==split]
            pred=model.predict(subset.text)
            r[split]=classification_report(subset.label,pred,labels=LABELS,output_dict=True,zero_division=0)
            r[split]['accuracy']=accuracy_score(subset.label,pred)
            r[split]['language_macro_f1']={lang:classification_report(subset.label[subset.language==lang],pred[(subset.language==lang).to_numpy()],labels=LABELS,output_dict=True,zero_division=0)['macro avg']['f1-score'] for lang in subset.language.unique()}
            r[split]['confusion']=confusion_matrix(subset.label,pred,labels=LABELS).tolist()
        r.update(status='READY',checkpoint=str(checkpoint))
    except Exception:
        r.update(status='FAILED',error=traceback.format_exc())
    r['seconds']=time.time()-r['start']
    save(path,r)
    return r

if __name__=='__main__':
    print(train(*json.loads(sys.argv[1]))['status'])





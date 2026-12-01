from .core import *
from .quality import VERSION,validate_for_training
from sklearn.naive_bayes import MultinomialNB,ComplementNB
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
import hashlib
CLASSIC=['Logistic Regression','Linear SVM','Multinomial NB','Complement NB','Extra Trees']
PRIMARY=['XLM-R weighted','MuRIL weighted']
def report(y,pred):
    result=classification_report(y,pred,labels=LABELS,output_dict=True,zero_division=0)
    result['accuracy']=accuracy_score(y,pred)
    result['confusion']=confusion_matrix(y,pred,labels=LABELS).tolist()
    return result
def classic(name,data_name,trial,language="All",request_id=None):
    d=validate_for_training(data_name)
    if language!='All':
        d=d[d.language==language]
        validate(d)
    seed=42
    fit=d[d.split=='train']
    val=d[d.split=='validation']
    uid=uuid.uuid4().hex
    path=RUNS/(uid+'.json')
    char=bool(trial%2)
    cfg=dict(seed=seed,trial=trial,word_ngram=2 if trial<2 else 3,char_ngram=[3,5] if char else None,min_df=1 if trial==0 else 2,alpha=[1,.3,.1][trial],C=[1,2,.5][trial],balanced=trial!=0)
    r=dict(id=uid,request_id=request_id,model=name,dataset=data_name,language=language,family='classical-lab',start=time.time(),status='TRAINING',config=cfg,dataset_sha256=hashlib.sha256((DATA/data_name).read_bytes()).hexdigest())
    save(path,r)
    try:
        word=TfidfVectorizer(ngram_range=(1,cfg['word_ngram']),token_pattern=r'(?u)\S+',min_df=cfg['min_df'],max_features=60000,sublinear_tf=True)
        features=FeatureUnion([('word',word),('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=50000,sublinear_tf=True))]) if char else word
        weight='balanced' if cfg['balanced'] else None
        estimators={'Logistic Regression':LogisticRegression(C=cfg['C'],class_weight=weight,max_iter=500,random_state=seed),'Linear SVM':LinearSVC(C=cfg['C'],class_weight=weight,random_state=seed),'Multinomial NB':MultinomialNB(alpha=cfg['alpha']),'Complement NB':ComplementNB(alpha=cfg['alpha']),'Extra Trees':ExtraTreesClassifier(n_estimators=100,min_samples_leaf=1+int(trial==2),class_weight=weight,n_jobs=3,random_state=seed)}
        model=Pipeline([('features',features),('classifier',estimators[name])]).fit(fit.text,fit.label)
        dest=STORAGE/'models'/(uid+'.joblib')
        joblib.dump(model,dest,compress=2)
        restored=joblib.load(dest)
        from .diagnostics import diagnostics
        pred=restored.predict(val.text)
        confidence=restored.predict_proba(val.text).max(1) if hasattr(restored,'predict_proba') else None
        r.update(checkpoint=str(dest),validation=diagnostics(r,val,pred,confidence),status='READY')
    except Exception:
        r.update(status='FAILED',error=traceback.format_exc())
    r['seconds']=time.time()-r['start']
    save(path,r)
    return r['status']=='READY'


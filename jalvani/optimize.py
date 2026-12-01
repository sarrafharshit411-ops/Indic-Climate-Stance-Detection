"""Bounded validation-only model search. Stop requests take effect between trials."""
import argparse
from backend.bench import *
def run(models,data_name,limit,minutes,target,patience=2):
    job=uuid.uuid4().hex
    root=STORAGE/'logs'
    path=root/('search-'+job+'.json')
    state=dict(id=job,start=time.time(),status='RUNNING',models=models,dataset=data_name,trials=[],target=target,max_experiments=limit,minutes=minutes)
    save(path,state)
    best={}; misses={}; leaders={}
    try:
        for trial in range(3):
            for name in models:
                if len(state['trials'])>=limit or time.time()-state['start']>=minutes*60 or (root/(job+'.stop')).exists(): return
                if best.get(name,0)>=target or misses.get(name,0)>=patience: continue
                request_id=uuid.uuid4().hex
                before=set(RUNS.glob('*.json'))
                if name in CLASSIC: classic(name,data_name,trial,request_id=request_id)
                else:
                    from train_replacements import train_one
                    variants=[dict(lr=2e-5,weight_power=1),dict(lr=3e-5,weight_power=.5,scheduler='cosine',length=192,weight_decay=.02),dict(lr=1e-5,weight_power=0,loss='focal',sampling='weighted',warmup=.06)]
                    cfg=variants[trial].copy()
                    rationale='Initial inverse-frequency baseline'
                    if trial and name in leaders:
                        minority=leaders[name]['validation']['DISAGREE']
                        if minority['recall']<minority['precision']:
                            cfg['weight_power']=min(1.,cfg['weight_power']+.25)
                            rationale='Increase minority weighting because DISAGREE recall trails precision'
                        else:
                            rationale='Use conservative weighting because DISAGREE precision trails recall'
                    train_one(name,data_name,options=dict(epochs=4,patience=2,validation_only=True,request_id=request_id,search_id=job,search_rationale=rationale,deadline=state['start']+minutes*60,**cfg))
                matches=[json.loads(p.read_text()) for p in set(RUNS.glob('*.json'))-before]
                r=next(r for r in matches if r.get('request_id')==request_id or r.get('config',{}).get('request_id')==request_id)
                if name in PRIMARY and r['status']=='FAILED' and 'out of memory' in r.get('error','').lower() and len(state['trials'])+1<limit:
                    state['trials'].append(dict(model=name,trial=trial,id=r['id'],status='FAILED',validation_macro_f1=None))
                    before_retry=set(RUNS.glob('*.json'))
                    train_one(name,data_name,options=dict(epochs=4,patience=2,validation_only=True,batch=2,accumulation=8,request_id=request_id,search_id=job,deadline=state['start']+minutes*60,**variants[trial]))
                    r=next(json.loads(p.read_text()) for p in set(RUNS.glob('*.json'))-before_retry if json.loads(p.read_text()).get('config',{}).get('request_id')==request_id)
                score=r.get('validation',{}).get('macro avg',{}).get('f1-score',0)
                if r['status']=='READY' and score>best.get(name,-1):leaders[name]=r
                misses[name]=0 if score>best.get(name,-1) else misses.get(name,0)+1
                best[name]=max(score,best.get(name,0))
                state['trials'].append(dict(model=name,trial=trial,id=r['id'],status=r['status'],validation_macro_f1=score if r['status']=='READY' else None))
                save(path,state)
    except Exception:
        state.update(status='FAILED',error=traceback.format_exc())
        raise
    finally:
        from backend.registry import update_best
        update_best()
        if state['status']=='RUNNING':state['status']='STOPPED' if (root/(job+'.stop')).exists() else 'FINISHED'
        state['end']=time.time()
        save(path,state)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',nargs='+',choices=CLASSIC+PRIMARY,default=CLASSIC+PRIMARY)
    p.add_argument('--dataset',default=VERSION)
    p.add_argument('--limit',type=int,default=21)
    p.add_argument('--minutes',type=float,default=90)
    p.add_argument('--target',type=float,default=.70)
    a=p.parse_args();run(a.models,a.dataset,a.limit,a.minutes,a.target)


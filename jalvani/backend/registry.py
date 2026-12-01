from .bench import CLASSIC,PRIMARY,VERSION
from .core import *
from .inference import load_model
import threading
from .ensemble import ENSEMBLE_NAME,TUNED_ENSEMBLE_NAME

FAMILIES=CLASSIC+PRIMARY+['Qwen LoRA']
def category(name):
    return 'Traditional ML' if name in CLASSIC else 'LLM' if name=='Qwen LoRA' else 'Transformer'
def records():
    rows=sorted((json.loads(p.read_text()) for p in RUNS.glob('*.json')),key=lambda r:r['start'],reverse=True)
    import psutil
    for r in rows:
        if r['status']=='TRAINING' and r.get('worker_pid'):
            try:alive=abs(psutil.Process(r['worker_pid']).create_time()-r['worker_started'])<1
            except psutil.NoSuchProcess:alive=False
            if not alive:
                r.update(status='INTERRUPTED',error='The recorded training worker exited before completing the run.')
                save(RUNS/(r['id']+'.json'),r)
    published=STORAGE/'research'/'results.json'
    if published.exists():
        data=json.loads(published.read_text())
        for r in rows:
            if r['id']==data['winner']['id']:r['test']=data['winner_test']
    return rows
def score(r):return r['validation']['macro avg']['f1-score']
def candidates(rows=None,data_name=VERSION):
    chosen={}
    for r in records() if rows is None else rows:
        if r.get('language','All')!='All' or r['status']!='READY' or r['model'] not in FAMILIES+[ENSEMBLE_NAME,TUNED_ENSEMBLE_NAME] or not Path(r.get('checkpoint','')).exists(): continue
        if r['dataset']!=data_name and r['model']!='Qwen LoRA':continue
        if r['model'] not in chosen or (r['dataset']==data_name,score(r))>(chosen[r['model']]['dataset']==data_name,score(chosen[r['model']])):chosen[r['model']]=r
    return sorted(chosen.values(),key=lambda r:(r['dataset']==data_name,score(r)),reverse=True)
def best_record(rows=None):
    available=[r for r in candidates(rows) if r['dataset']==VERSION]
    return available[0] if available else None
def size(path):
    p=Path(path)
    return p.stat().st_size if p.is_file() else sum(x.stat().st_size for x in p.rglob('*') if x.is_file())
def resolve(uid):
    if len(uid)!=32 or not all(x in '0123456789abcdef' for x in uid):raise ValueError('Unknown model ID')
    p=RUNS/(uid+'.json')
    if not p.exists():raise ValueError('Unknown model ID')
    return json.loads(p.read_text())
def delete_artifact(uid):
    import shutil
    r=resolve(uid)
    if r['status']!='READY':raise ValueError('Select a ready artifact.')
    if any(row.get('family')=='stance-ensemble' and row['status']=='READY' and uid in row['config']['members'] for row in records()):
        raise ValueError('An active ensemble depends on this checkpoint.')
    winner=best_record()
    if winner and winner['id']==uid:raise ValueError('The current best model is protected.')
    path=Path(r['checkpoint']).resolve()
    if path.parent!=(STORAGE/'models').resolve() or path.stem!=uid:raise ValueError('Artifact path mismatch.')
    if path.is_dir():shutil.rmtree(path)
    else:path.unlink()
    if r.get('family')=='stance-ensemble' and r.get('config',{}).get('specialist')==uid+'-specialist.joblib':
        path.with_name(uid+'-specialist.joblib').unlink(missing_ok=True)
    r['status']='DELETED'
    save(RUNS/(uid+'.json'),r)


def available(rows=None):
    rows=records() if rows is None else rows
    output=candidates(rows)
    known={r['id'] for r in output}
    for r in rows:
        if r['id'] in known or (r['dataset']==VERSION and r.get('language','All')=='All') or r['status']!='READY':continue
        if r.get('family')=='classical-lab' or r.get('config',{}).get('validation_only'):
            if Path(r['checkpoint']).exists():output.append(r)
    return output
def update_best():
    import sqlite3
    dest=STORAGE/'models'/'GWSD AI - Best Model.json'
    with sqlite3.connect(STORAGE/'logs'/'selection.sqlite',timeout=30,isolation_level=None) as db:
        db.execute('BEGIN IMMEDIATE')
        winner=best_record()
        if winner:
            old=json.loads(dest.read_text(encoding='utf8')) if dest.exists() else {}
            if old.get('id')!=winner['id']:
                save(dest,dict(name='GWSD AI — Best Model',model=winner['model'],id=winner['id'],dataset=winner['dataset'],dataset_sha256=winner.get('dataset_sha256'),checkpoint=winner['checkpoint'],config=winner['config'],training_start=winner['start'],validation=winner['validation']))
        db.commit()
    return winner

def tensor_mebibytes(record):
    import struct
    path=Path(record['checkpoint'])
    if not path.is_dir():return None
    files=list(path.rglob('*.safetensors'))
    if record['model']=='Qwen LoRA':
        from huggingface_hub import try_to_load_from_cache
        cached=try_to_load_from_cache('Qwen/Qwen2.5-0.5B-Instruct','model.safetensors')
        if isinstance(cached,str):files.append(Path(cached))
        else:return None
    total=0
    for file in files:
        with file.open('rb') as stream:
            length=struct.unpack('<Q',stream.read(8))[0]
            header=json.loads(stream.read(length))
        total+=sum(t['data_offsets'][1]-t['data_offsets'][0] for k,t in header.items() if k!='__metadata__')
    return round(total/2**20,1) if files else None

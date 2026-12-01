from fastapi import FastAPI, HTTPException, BackgroundTasks, Request as HTTPRequest, Response
from pydantic import BaseModel, Field
from .core import *
from .inference import load_model,predict_one
from .active import active_runs
from .registry import available as registry_available,FAMILIES,VERSION
from . import jobs as workers
from .quality import audit,clean_copy
from .runtime import runtime

app=FastAPI(title='GWSD AI')
def datasets():
    return [BUILTIN,*[p.name for p in DATA.glob('*.json')]]
def records():
    from .registry import records as read_records
    return read_records()
@app.get('/health')
def health(): return {'status':'ok'}
@app.get('/datasets')
def list_data(): return datasets()
@app.get('/datasets/{name}')
def details(name:str):
    if name not in datasets(): raise HTTPException(404,'Unknown dataset')
    d=dataset(name)
    return {'preview':d.head(20).to_dict('records'),'distribution':d.groupby(['split','label','language']).size().reset_index(name='count').to_dict('records')}
@app.get('/experiments')
def experiments(): return records()
@app.get('/models')
def models(): return registry_available(records()) if (DATA/VERSION).exists() else active_runs(records())
from typing import Literal
class TrainingOptions(BaseModel):
    epochs:int=Field(4,ge=1,le=12)
    batch:int=Field(8,ge=1,le=16)
    accumulation:int=Field(2,ge=1,le=16)
    length:int=Field(128,ge=16,le=256)
    lr:float=Field(.00002,ge=.000001,le=.001)
    weight_power:float=Field(1,ge=0,le=1.5)
    loss:Literal['cross entropy','focal']='cross entropy'
    sampling:Literal['standard','weighted','oversample','balanced']='standard'
    device:Literal['auto','cuda','cpu']='auto'
    trial:int=Field(0,ge=0,le=2)
    four_bit:bool=False

class Request(BaseModel):
    options:TrainingOptions|None=None
    dataset:str
    model:str
    language:str='All'
    seed:int=42
    C:float=Field(default=1,gt=0)
@app.post('/train',status_code=202)
def training(config:Request,jobs:BackgroundTasks):
    if (DATA/VERSION).exists():
        if config.model not in FAMILIES or config.dataset not in datasets() or config.dataset==BUILTIN or config.language not in ['All',*LANGS] or (config.model=='Qwen LoRA' and config.language!='All'):raise HTTPException(422,'Invalid model or dataset')
        try:pid=workers.launch('lab_train.py',[config.model,config.dataset,json.dumps((config.options.model_dump() if config.options else {})|{'language':config.language})])
        except ValueError as exc:raise HTTPException(409,str(exc)) from exc
        return {'status':'accepted','pid':pid}
    catalog=STORAGE/'models'/'active-families.json'
    if catalog.exists():
        if config.model not in json.loads(catalog.read_text()) or config.dataset not in datasets() or config.language!='All':
            raise HTTPException(422,'Choose an active replacement model, a known dataset and All languages.')
        if any(r['status']=='TRAINING' for r in records()): raise HTTPException(409,'Another training run is active.')
        from train_replacements import train_one
        jobs.add_task(train_one,config.model,config.dataset)
        return {'status':'accepted'}
    if config.dataset not in datasets() or config.model not in KINDS or config.language not in ['All',*LANGS]:
        raise HTTPException(422,'Unknown dataset, language or estimator')
    jobs.add_task(train,config.dataset,config.model,config.language,config.seed,config.C)
    return {'status':'accepted'}
class Input(BaseModel):
    text:str=Field(min_length=1,max_length=50000)
    model_ids:list[str]
    language:Literal['Auto','English','Hindi','Bengali']='Auto'
@app.post('/predict')
def predict(data:Input):
    available={r['id']:r for r in models()}
    if not data.text.strip() or not data.model_ids or set(data.model_ids)-available.keys(): raise HTTPException(422,'Provide text and ready checkpoint IDs')
    out=[]
    for uid in data.model_ids:
        if (DATA/VERSION).exists():
            result=runtime.analyze(uid,data.text,data.language)
            out.append(dict(id=uid,label=result['stance'],language=result['language'],milliseconds=result['milliseconds'],probabilities=result['probabilities']))
            continue
        m=load_model(available[uid])
        start=time.perf_counter()
        label,probabilities=predict_one(m,data.text)
        out.append(dict(id=uid,label=label,milliseconds=(time.perf_counter()-start)*1000,probabilities=probabilities))
    return out


class DatasetUpload(BaseModel):
    name:str=Field(pattern=r'^[\w -]{1,64}$')
    rows:list[dict]=Field(min_length=1)
    mapping:dict[str,str]={}
    create_split:bool=False
    seed:int=42

@app.post('/datasets',status_code=201)
def upload(data:DatasetUpload):
    from sklearn.model_selection import train_test_split
    d=pd.DataFrame(data.rows)
    if not {'text','label'}<=set(d): raise HTTPException(422,'Rows require text and label.')
    d['text']=d.text.fillna('').astype(str)
    d['label']=d.label.astype(str).str.lower().str.strip().map(ALIASES|data.mapping)
    if 'language' not in d: d['language']='Unspecified'
    try:
        if 'split' not in d:
            if not data.create_split: raise ValueError('Provide splits or explicitly request split creation.')
            a,b=train_test_split(d.index,test_size=.2,stratify=d.label,random_state=data.seed)
            v,t=train_test_split(b,test_size=.5,stratify=d.loc[b,'label'],random_state=data.seed)
            for ids,s in [(a,'train'),(v,'validation'),(t,'test')]: d.loc[ids,'split']=s
        validate(d)
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc
    name=data.name+'-'+uuid.uuid4().hex[:8]+'.json'
    d.to_json(DATA/name,orient='table',force_ascii=False)
    return {'dataset':name}

@app.get('/experiments/{uid}')
def detail(uid:str):
    for record in records():
        if record['id']==uid: return record
    raise HTTPException(404,'Unknown experiment')

@app.get('/models/{uid}/evaluation')
def evaluation(uid:str):
    r=detail(uid)
    if r['status']!='READY': raise HTTPException(409,'No verified evaluation')
    return {'validation':r['validation'],'test':r.get('test')}


@app.get('/system')
def hardware():return workers.system()

@app.get('/datasets/{name}/audit')
def inspection(name:str):
    if name not in datasets():raise HTTPException(404,'Unknown dataset')
    return audit(dataset(name))

class Cleaning(BaseModel):
    whitespace:bool=True
    remove_empty:bool=True
    remove_invalid:bool=True
    deduplicate:bool=False
    near:bool=False
@app.post('/datasets/{name}/clean')
def cleaning(name:str,config:Cleaning):
    try:return {'dataset':clean_copy(name,**config.model_dump())}
    except ValueError as e:raise HTTPException(422,str(e)) from e

class Search(BaseModel):
    models:list[str]
    dataset:str=VERSION
    limit:int=Field(6,ge=1,le=50)
    minutes:float=Field(60,gt=0,le=1440)
    target:float=Field(.7,gt=0,le=1)
@app.post('/optimization',status_code=202)
def optimize(cfg:Search):
    try:return {'pid':workers.search(cfg.models,cfg.dataset,cfg.limit,cfg.minutes,cfg.target)}
    except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/optimization')
def searches():return [json.loads(p.read_text()) for p in (STORAGE/'logs').glob('search-*.json')]
@app.post('/jobs/{uid}/stop')
def cancel(uid:str):
    try:workers.stop(uid);return {'status':'stop requested'}
    except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/models/{uid}/load')
def load(uid:str):
    if uid not in {r['id'] for r in models()}:raise HTTPException(404,'Unknown active model')
    runtime.load(uid);return {'loaded':uid}
@app.post('/runtime/unload')
def unload():runtime.unload();return {'loaded':None}
@app.get('/best')
def best():
    from .registry import best_record
    r=best_record()
    if not r:raise HTTPException(404,'No eligible model')
    return r
@app.post('/downloads/{name}',status_code=202)
def download(name:str,tasks:BackgroundTasks):
    if name not in workers.REPOS:raise HTTPException(404,'Unknown model')
    tasks.add_task(workers.download,name);return {'status':'accepted'}
class Prompt(BaseModel):
    text:str=Field(min_length=1,max_length=4000)
    language:str='English'
    instruction:str=''
    few_shot:bool=False
@app.post('/llm/classify')
def classify(prompt:Prompt):
    from .llmlab import lab
    try:
        runtime.unload()
        return lab.classify(prompt.text,prompt.language,prompt.instruction,prompt.few_shot)
    except ValueError as e:raise HTTPException(422,str(e)) from e

@app.delete('/models/{uid}')
def remove_checkpoint(uid:str,confirm:bool=False):
    if not confirm:raise HTTPException(422,'Confirmation required')
    from .registry import delete_artifact
    try:
        if runtime.uid==uid:runtime.unload()
        delete_artifact(uid)
        return {'status':'deleted'}
    except ValueError as e:raise HTTPException(409,str(e)) from e

@app.get('/downloads')
def downloads():return [json.loads(p.read_text()) for p in (STORAGE/'logs').glob('download-*.json')]

@app.get('/experiments/{uid}/errors')
def errors(uid:str):
    if len(uid)!=32 or not all(c in '0123456789abcdef' for c in uid):raise HTTPException(404,'Unknown experiment')
    path=STORAGE/'research'/(uid+'-errors.json')
    if not path.exists():raise HTTPException(404,'No validation error report for this run')
    return json.loads(path.read_text())

@app.get('/registry')
def registry():
    from .registry import category,size
    return [dict(id=r['id'],name=r['model'],category=category(r['model']),dataset=r['dataset'],language=r['language'],trained=True,loaded=runtime.uid==r['id'],status=r['status'],size_bytes=size(r['checkpoint']),checkpoint=r['checkpoint'],validation_macro_f1=r['validation']['macro avg']['f1-score'],configuration=r.get('config',{})) for r in models()]
@app.get('/jobs/{uid}/log')
def job_log(uid:str):
    r=detail(uid)
    return {k:r[k] for k in ['id','status','start','seconds','progress','epochs','error'] if k in r}

@app.get('/comparison')
def comparison(dataset_name:str=VERSION):
    from .registry import candidates,category
    pool=[r for r in candidates(data_name=dataset_name) if r['dataset']==dataset_name]
    return [dict(id=r['id'],model=r['model'],category=category(r['model']),language=r['language'],dataset=dataset_name,validation=r['validation'],seconds=r['seconds']) for r in pool]

@app.get('/runtime')
def runtime_status():
    from .llmlab import lab
    return {'loaded_model':runtime.uid,'base_llm_loaded':lab.model is not None}

@app.post("/api/evaluation/predict-csv", response_class=Response)
async def evaluation_csv(request: HTTPRequest, model_id: str | None = None,
                         label_format: Literal["Submission", "Original"] = "Submission"):
    import csv
    from starlette.concurrency import run_in_threadpool
    from .submission import MAX_BYTES, export, predictor
    if model_id is not None and model_id not in {item["id"] for item in models()}:
        raise HTTPException(422, "Choose a ready model ID.")
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "CSV exceeds 8 MiB.")
        payload.extend(chunk)
    try:
        result = await run_in_threadpool(export, bytes(payload), predictor(model_id), label_format)
    except (ValueError, csv.Error) as exc:
        raise HTTPException(422, str(exc)) from exc
    return Response(result, media_type="text/csv")

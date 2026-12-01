from .bench import *
from .llmlab import BASE
import subprocess,os,sys,threading
import psutil
from huggingface_hub import snapshot_download

def launch(script,args):
    log=STORAGE/'logs'/(uuid.uuid4().hex+'.log')
    if script=='lab_train.py' and args[0] not in CLASSIC:
        active=[json.loads(p.read_text()) for p in RUNS.glob('*.json')]
        if any(r['status']=='TRAINING' and r['model'] not in CLASSIC for r in active):raise ValueError('A GPU training job is active. Retry when it finishes.')
    with log.open('w',encoding='utf8') as stream:
        return subprocess.Popen([sys.executable,str(ROOT/script),*args],cwd=ROOT,env=os.environ|{'GWSD_WORKER_LOG':log.name},stdout=stream,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).pid
def search(names,data,limit,minutes,target):
    if not names or set(names)-set(CLASSIC+PRIMARY):raise ValueError('Choose eligible model families.')
    if data not in [p.name for p in DATA.glob('*.json')]:raise ValueError('Choose a validated saved dataset.')
    if any(n in PRIMARY for n in names):
        from .registry import records
        if any(r['status']=='TRAINING' and r['model'] not in CLASSIC for r in records()):raise ValueError('A GPU worker is active.')
    if not (1<=limit<=50 and 0<minutes<=1440 and 0<target<=1):raise ValueError('Invalid search limits.')
    return launch('optimize.py',['--models',*names,'--dataset',data,'--limit',str(limit),'--minutes',str(minutes),'--target',str(target)])
def stop(uid):
    if len(uid)!=32 or not all(c in '0123456789abcdef' for c in uid):raise ValueError('Unknown job')
    if (STORAGE/'logs'/('search-'+uid+'.json')).exists(): root=STORAGE/'logs'
    elif (RUNS/(uid+'.json')).exists():root=RUNS
    else:raise ValueError('Unknown job')
    (root/(uid+'.stop')).touch()
def system():
    disk=psutil.disk_usage(str(ROOT));vm=psutil.virtual_memory()
    data=dict(cpu_count=psutil.cpu_count(),cpu_usage=psutil.cpu_percent(),ram_total_gib=round(vm.total/2**30,2),ram_free_gib=round(vm.available/2**30,2),disk_free_gib=round(disk.free/2**30,2),dataset_directory=str(DATA),model_directory=str(STORAGE/'models'))
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True,timeout=3)
        data['gpu']=result.stdout.strip() or result.stderr.strip()
    except (OSError,subprocess.TimeoutExpired):data['gpu']='Unavailable'
    return data
REPOS={'XLM-R weighted':'FacebookAI/xlm-roberta-base','MuRIL weighted':'google/muril-base-cased','Qwen LoRA':BASE}
def download(name):
    if name not in REPOS: raise ValueError('Unknown base checkpoint')
    from huggingface_hub import HfApi
    repo=REPOS[name]
    path=STORAGE/'logs'/('download-'+name+'.json')
    state=dict(model=name,repo=repo,status='DOWNLOADING',start=time.time(),bytes=0,total=None)
    lock=path.with_suffix('.lock')
    from .worker_lock import file_slot
    slot=file_slot(lock)
    try:slot.__enter__()
    except BlockingIOError:return
    try:
        save(path,state)
        info=HfApi().model_info(repo,files_metadata=True)
        files=[s for s in info.siblings if s.rfilename in ['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','sentencepiece.bpe.model','generation_config.json'] or ('/' not in s.rfilename and s.rfilename.endswith('.safetensors'))]
        if not any(f.rfilename.endswith('.safetensors') for f in files):files+=[s for s in info.siblings if s.rfilename=='pytorch_model.bin']
        state['total']=sum(f.size or 0 for f in files)
        from huggingface_hub import hf_hub_download,try_to_load_from_cache
        from tqdm.auto import tqdm
        completed=0
        transferred=0
        for f in files:
            state['file']=f.rfilename
            cached=try_to_load_from_cache(repo,f.rfilename,revision=info.sha)
            cached_ok=isinstance(cached,str) and Path(cached).stat().st_size==f.size
            class Progress(tqdm):
                def update(self,n=1):
                    result=super().update(n)
                    now=time.time()
                    if now-getattr(self,'_published',0)>=1:
                        self._published=now
                        state.update(bytes=completed+min(int(self.n),f.size or 0),elapsed=now-state['start'],network_bytes=transferred+max(0,int(self.n)-int(self.initial or 0)))
                        save(path,state)
                    return result
            local=hf_hub_download(repo,f.rfilename,revision=info.sha,tqdm_class=Progress)
            actual=Path(local).stat().st_size
            if f.size is not None and actual!=f.size:raise IOError('Incomplete cached file '+f.rfilename)
            if not cached_ok:transferred=state.get('network_bytes',transferred)
            completed+=actual
            state['bytes']=completed
            state['elapsed']=time.time()-state['start'];save(path,state)
        state.update(status='VERIFIED',revision=info.sha)
    except Exception:state.update(status='FAILED',error=traceback.format_exc())
    finally:
        save(path,state)
        slot.__exit__(None,None,None)
if __name__=='__main__':download(sys.argv[1])


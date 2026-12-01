import json,sys
from pathlib import Path
import streamlit as st
import pandas as pd
from backend.registry import *
from backend.quality import VERSION,audit,normalize
from backend import jobs
from backend.runtime import runtime
from backend.llmlab import lab
from backend.history import record

def data_names():
    names=sorted(p.name for p in DATA.glob('*.json'))
    return sorted(names,key=lambda n:n!=VERSION)
def train_ui():
    category_name=st.selectbox('Model category',['Traditional ML','Transformer','LLM'])
    model=st.selectbox('Estimator',[n for n in FAMILIES if category(n)==category_name])
    data=st.selectbox('Dataset',data_names())
    cfg={}
    if model!='Qwen LoRA':cfg['language']=st.selectbox('Training language',['All',*LANGS])
    if model in CLASSIC:
        cfg['trial']=st.selectbox('Feature configuration',[0,1,2],format_func=lambda i:['Word unigrams and bigrams','Word and character n-grams','Word up to trigrams'][i])
    elif model in PRIMARY:
        cfg['device']=st.selectbox('Training device',['auto','cuda','cpu'])
        c=st.columns(3)
        cfg['epochs']=c[0].number_input('Maximum epochs',1,12,4)
        cfg['lr']=c[1].number_input('Learning rate',min_value=.000001,value=.00002,format='%.6f')
        cfg['length']=c[2].selectbox('Maximum tokens',[96,128,192,256],index=1)
        loss=st.selectbox('Loss',['Weighted cross entropy','Cross entropy','Focal'])
        cfg['loss']='focal' if loss=='Focal' else 'cross entropy'
        cfg['weight_power']=st.slider('Class-weight exponent',0.,1.5,1. if loss=='Weighted cross entropy' else 0.)
        cfg['sampling']=st.selectbox('Training sampler',['standard','weighted','oversample','balanced'])
        cfg['patience']=st.number_input('Early stopping patience',1,6,2)
        cfg['batch']=st.selectbox('Batch size',[2,4,8],index=2)
        cfg['accumulation']=st.selectbox('Gradient accumulation',[1,2,4,8],index=1)
    else:
        st.caption('Qwen2.5-0.5B-Instruct · LoRA rank 8 · one epoch · response-only loss')
        from os import environ
        import importlib.util
        quant=(Path(environ.get('LOCALAPPDATA',''))/'GWSD-AI/quant/bitsandbytes').is_dir() or importlib.util.find_spec('bitsandbytes') is not None
        cfg['four_bit']=st.checkbox('4-bit NF4 QLoRA',disabled=not quant)
    st.caption('Overall model selection compares all-language runs on the audited dataset.')
    if st.button('Start training'):
        jobs.launch('lab_train.py',[model,data,json.dumps(cfg)])
        st.success('Training worker launched. Refresh to inspect progress.')
    training_progress()

@st.fragment(run_every=8)
def training_progress():
    running=[r for r in records() if r['status']=='TRAINING']
    if running:
        r=st.selectbox('Running experiment',running,format_func=lambda x:x['model']+' · '+x['id'][:8])
        pr=r.get('progress') or {}
        if pr.get('batches'):st.progress(min(1.,pr['batch']/pr['batches']),text=f"Epoch {pr['epoch']} · {pr['stage']} · {pr['batch']} / {pr['batches']} batches")
        else:st.caption('Initializing training and tokenizer')
        if r.get('epochs'):st.dataframe(r['epochs'])
        if r.get('worker_log'):
            log=STORAGE/'logs'/Path(r['worker_log']).name
            if log.exists():
                with st.expander('Worker log'):st.code(log.read_text(encoding='utf8',errors='replace')[-3000:])
        if r['model'] in PRIMARY+['Qwen LoRA'] and st.button('Stop training'):jobs.stop(r['id']);st.success('Stop requested at the next batch checkpoint.')
def optimization():
    names=st.multiselect('Eligible models',CLASSIC+PRIMARY,default=CLASSIC[:2])
    data=st.selectbox('Dataset',data_names())
    cols=st.columns(3)
    count=cols[0].number_input('Maximum experiments',1,50,6)
    minutes=cols[1].number_input('Minutes (checked between trials)',1,1440,60)
    target=cols[2].number_input('Target validation macro-F1',.01,1.,.70)
    if st.button('Start optimization',disabled=not names):
        jobs.search(names,data,count,minutes,target);st.success('Optimization worker launched.')
    search_history()

@st.fragment(run_every=10)
def search_history():
    searches=[json.loads(p.read_text()) for p in (STORAGE/'logs').glob('search-*.json')]
    if searches:
        item=st.selectbox('Search history',sorted(searches,key=lambda s:-s['start']),format_func=lambda s:s['id'][:8]+' · '+s['status'])
        st.write('Families',', '.join(item['models']))
        if item['trials']:
            frame=pd.DataFrame(item['trials']);st.dataframe(frame,hide_index=True)
            st.line_chart(frame.validation_macro_f1.cummax().rename('Best validation macro-F1'))
        if item['status']=='RUNNING' and st.button('Stop after current trial'):jobs.stop(item['id']);st.success('Stop requested.')
        if item.get('error'):st.error(item['error'])
def analytics():
    result=ROOT/'research'/'results.json'
    if not result.exists():st.info('Validation reports are generated after the search finishes.');return
    data=json.loads(result.read_text())
    m=st.selectbox('Validation report',data['models'],format_func=lambda x:x['model'])
    v=m['validation']
    st.dataframe(pd.DataFrame({lang:metrics['macro avg'] for lang,metrics in v['language_reports'].items()}).T)
    lang=st.selectbox('Confusion matrix',['All',*v['language_reports']])
    metric=v if lang=='All' else v['language_reports'][lang]
    st.dataframe(pd.DataFrame(metric['confusion'],index=LABELS,columns=LABELS))
    errors=pd.DataFrame(json.loads((ROOT/'research'/(m['id']+'-errors.json')).read_text()))
    if not errors.empty:
        if lang!='All':errors=errors[errors.language==lang]
        stances=st.multiselect('Observed stance',LABELS,default=LABELS)
        errors=errors[errors.observed.isin(stances)]
        st.dataframe(errors,hide_index=True)
        if not errors.empty:
            from backend.review import TAGS,save_review,reviews
            with st.expander('Review an error'):
                item=st.selectbox('Validation example',errors.to_dict('records'),format_func=lambda x:str(x['guid'])+' · '+x['language']+' · '+x['text'][:64])
                st.write(item['text'])
                tag=st.selectbox('Review category',TAGS)
                note=st.text_input('Reviewer note')
                if st.button('Save error review'):
                    save_review(m['id'],item['guid'],item['language'],tag,note);st.success('Review saved.')
                notes=reviews(m['id'])
                if notes:st.dataframe(notes,hide_index=True)
def predict_ui(ready,multi):
    st.info('Climate change and global warming is a serious concern.')
    example=st.selectbox('Example',['','Climate change is a serious threat.','जलवायु परिवर्तन गंभीर है।','জলবায়ু পরিবর্তন গুরুতর।'])
    def apply(value):st.session_state['live-text']=value
    c1,c2=st.columns(2)
    c1.button('Use example',on_click=apply,args=(example,),disabled=not example)
    c2.button('Clear text',on_click=apply,args=('',))
    text=st.text_area('Text to analyze',key='live-text')
    st.caption(f'{len(text)} characters')
    lang=st.selectbox('Language',['Auto (script heuristic)',*LANGS])
    winner_id=ready[0]['id'] if ready else None
    fmt=lambda r:('GWSD AI — Best Model · ' if r['id']==winner_id else '')+r['model']+' · '+r['id'][:8]
    if not ready:st.info('Train a model before running predictions.');return
    selected=st.multiselect('Checkpoints',ready,default=ready[:2],format_func=fmt) if multi else [st.selectbox('Checkpoint',ready,format_func=fmt)]
    explain=st.checkbox('Explain feature contributions or word removal effects')
    if st.button('Analyze',disabled=not selected):
        if not text.strip():raise ValueError('Enter text to analyze.')
        if lang.startswith('Auto'):lang='Bengali' if any('\u0980'<=c<='\u09ff' for c in text) else 'Hindi' if any('\u0900'<=c<='\u097f' for c in text) else 'English'
        results=[]
        with st.spinner('Running selected checkpoints'):
            for r in selected:
                output=runtime.analyze(r['id'],text,lang,explain)
                record(r['model'],lang,output['stance'],output['milliseconds'])
                results.append(output)
        st.dataframe([{k:r[k] for k in ['model','stance','confidence','milliseconds','language']} for r in results],hide_index=True)
        if multi:st.bar_chart(pd.Series([r['stance'] for r in results]).value_counts().rename('Model votes'))
        for r in results:
            if r['probabilities']:st.bar_chart(pd.Series(r['probabilities'],name=r['model']))
            if r['signals']:st.caption(r['model']+' · '+r['signal_method']);st.dataframe(r['signals'])
def registry_controls(ready):
    with st.expander('All run statuses'):
        rows=records()
        include=st.checkbox('Include historical model families')
        if not include:rows=[r for r in rows if r['model'] in FAMILIES]
        statuses=sorted({r['status'] for r in rows})
        selected=st.multiselect('Run status',statuses,default=statuses)
        st.dataframe([dict(model=r['model'],status=r['status'],dataset=r['dataset'],version=r['id'][:8],language=r['language'],validation_F1=score(r) if 'validation' in r else None) for r in rows if r['status'] in selected],hide_index=True)

    cats=st.multiselect('Categories',list(dict.fromkeys(category(r['model']) for r in ready)),default=list(dict.fromkeys(category(r['model']) for r in ready)))
    pool=[r for r in ready if category(r['model']) in cats]
    memory=st.selectbox('Memory status',['Any','Loaded','Unloaded'])
    if memory!='Any':pool=[r for r in pool if (runtime.uid==r['id'])==(memory=='Loaded')]
    if not pool:st.caption('No checkpoints match these filters.')
    if pool:
        r=st.selectbox('Local checkpoint',pool,format_func=lambda x:x['model'])
        st.write(dict(version=r['id'],checkpoint=r['checkpoint'],size_MiB=round(size(r['checkpoint'])/2**20,1),loaded=runtime.uid==r['id'],dataset=r['dataset']))
        payload=tensor_mebibytes(r)
        if payload:st.caption(f'Uncompressed tensor payload: {payload:,.1f} MiB. Runtime memory also includes activations and allocator overhead.')
        c=st.columns(2)
        if c[0].button('Load checkpoint'):runtime.load(r['id']);st.success('Checkpoint loaded.')
        if c[1].button('Unload checkpoint'):runtime.unload();st.success('Inference memory released.')
        confirm=st.checkbox('Confirm deletion of selected local checkpoint',key='delete-model-'+r['id'])
        if st.button('Delete checkpoint',disabled=not confirm):
            if runtime.uid==r['id']:runtime.unload()
            delete_artifact(r['id']);st.rerun()
    base=st.selectbox('Download pretrained base',list(jobs.REPOS))
    if st.button('Download or verify base'):
        import subprocess
        subprocess.Popen([sys.executable,'-m','backend.jobs',base],cwd=ROOT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        st.success('Download worker launched.')
    progress=STORAGE/'logs'/('download-'+base+'.json')
    if progress.exists():
        d=json.loads(progress.read_text());st.write(d['status'])
        if d.get('total'):
            st.progress(min(1.,d['bytes']/d['total']))
            if d.get('elapsed') and d.get('network_bytes') and d['status']=='DOWNLOADING':
                rate=d['network_bytes']/d['elapsed']
                st.caption(f'{rate/2**20:.1f} MiB/s transferred · estimated remaining {(d["total"]-d["bytes"])/rate:.0f} s')
        if d.get('error'):st.error(d['error'])
def llm_ui(ready):
    adapter=next((r for r in ready if r['model']=='Qwen LoRA'),None)
    selected=st.selectbox('Variant',['Qwen base']+(['Qwen LoRA'] if adapter else []))
    st.caption('Qwen2.5-0.5B-Instruct · bfloat16 on supported CUDA · LoRA training available in Training Center. Optional NF4 QLoRA appears in Training Center when the quantization dependency is installed.')
    base=selected=='Qwen base'
    few=st.checkbox('Include three labeled examples',disabled=not base)
    instruction=st.text_input('Additional prompt instruction',disabled=not base)
    text=st.text_area('Text')
    lang=st.selectbox('Language',LANGS)
    if st.button('Classify with LLM'):
        with st.spinner('Running language model'):
            if base:
                runtime.unload()
                output=lab.classify(text,lang,instruction,few)
            else:
                lab.unload();output=runtime.analyze(adapter['id'],text,lang)
        st.json(output)
        if base:st.caption('The reason is generated by the model.')
    if adapter and st.button('Compare base and adapter'):
        if not text.strip():raise ValueError('Enter text to compare.')
        with st.spinner('Running Qwen variants sequentially'):
            runtime.unload()
            started=time.perf_counter()
            base_result=lab.classify(text,lang,instruction,few)
            base_ms=(time.perf_counter()-started)*1000
            lab.unload()
            adapter_result=runtime.analyze(adapter['id'],text,lang)
        st.dataframe([dict(model='Qwen base',stance=base_result['stance'],milliseconds=base_ms),dict(model='Qwen adapter',stance=adapter_result['stance'],milliseconds=adapter_result['milliseconds'])],hide_index=True)
        st.caption('Base generation time includes loading if cold. Adapter timing covers classification after loading.')
    if st.button('Release LLM memory'):lab.unload();runtime.unload();st.success('Memory released.')


def augmentation(name,d):
    with st.expander('Review a training paraphrase or translation'):
        if 'guid' not in d:
            st.caption('Source IDs are required to track reviewed examples.')
            return
        source=st.selectbox('Training source',d.loc[d.split=='train','guid'].unique())
        st.dataframe(d[(d.guid==source)&(d.split=='train')][['language','label','text']],hide_index=True)
        language=st.selectbox('Reviewed language',LANGS)
        text=st.text_area('Reviewed paraphrase or translation')
        ok=st.checkbox('I checked the meaning, negation and stance against the source.')
        if st.button('Save training-only derivative',disabled=not ok or not text.strip()):
            from backend.quality import reviewed_augmentation
            st.success(reviewed_augmentation(name,source,language,text))

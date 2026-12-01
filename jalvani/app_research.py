import io, subprocess, os
import streamlit as st
from frontend import labs
from backend.registry import available,category,best_record,FAMILIES,records as registry_records
from backend.quality import VERSION,audit,clean_copy
from sklearn.model_selection import train_test_split
from backend.core import *
from backend.inference import load_model,predict_one
from backend.history import recent,record
from backend.library import change_dataset

st.set_page_config(page_title='GWSD AI · Climate stance research',layout='wide')
st.markdown('''<style>
.block-container{max-width:1450px;padding-top:2.5rem}
[data-testid="stSidebar"]{border-right:1px solid #304146}
[data-testid="stMetric"]{border-top:2px solid #55bb9b;padding:0.55rem 0}
h1{letter-spacing:-.035em}h2,h3{letter-spacing:-.018em}
[data-testid="stSidebar"] [role="radiogroup"]{gap:.1rem}
@media(max-width:740px){.block-container{padding:1.1rem}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important}}
</style>''',unsafe_allow_html=True)
if st.session_state.get('theme_preference')=='Navy':
    st.markdown('<style>[data-testid=stAppViewContainer]{background:#111927}[data-testid=stSidebar]{background:#172236}</style>',unsafe_allow_html=True)
st.sidebar.title('GWSD AI')
st.sidebar.caption('Multilingual Climate Stance Intelligence')
pages=['Dashboard','Dataset Management','Dataset Details','Training Center','Experiment History','Model Registry','Model Comparison','Live Stance Detection','Multi-Model Comparison','Settings','About Research','Auto Optimization','LLM Lab','Analytics and Explainability']
pages.append('Final Evaluation CSV')
page=st.sidebar.radio('Workspace',pages)
st.title(page)
claim='Climate change and global warming is a serious concern.'
names=[p.name for p in DATA.glob('*.json')]+[BUILTIN]
runs=registry_records()
from backend.active import active_runs
research_mode=(DATA/VERSION).exists()
ready=available(runs) if research_mode else active_runs(runs)
catalog=STORAGE/'models'/'active-families.json'
replacements=json.loads(catalog.read_text()) if catalog.exists() else []
if not research_mode:ready.sort(key=lambda r:r['validation']['macro avg']['f1-score'],reverse=True)
def leaderboard():
    rows=[]
    for r in ready:
        v=r['validation']
        rows.append(dict(model=r['model'],dataset=r['dataset'],language=r['language'],macro_F1=v['macro avg']['f1-score'],weighted_F1=v['weighted avg']['f1-score'],precision=v['macro avg']['precision'],recall=v['macro avg']['recall'],category=category(r['model']),accuracy=v['accuracy'],seconds=r['seconds'],id=r['id']))
    return pd.DataFrame(rows).sort_values('macro_F1',ascending=False) if rows else pd.DataFrame()
try:
    if page=='Dashboard':
        summary_name=VERSION if research_mode else next((n for n in names if n!=BUILTIN),None)
        overview=dataset(summary_name) if summary_name else None
        lead=best_record(runs) if research_mode else (ready[0] if ready else None)
        metrics=st.columns(4)
        metrics[0].metric('Best validation macro-F1',f"{lead['validation']['macro avg']['f1-score']:.3f}" if lead else '—')
        metrics[1].metric('Dataset examples',f'{len(overview):,}' if overview is not None else 0)
        metrics[2].metric('Ready model families',len(set(r['model'] for r in ready)))
        metrics[3].metric('Experiments',len(runs))
        if lead:st.caption('GWSD AI — Best Model · '+lead['model']+' · '+lead['dataset'])
        left,right=st.columns([1.15,1])
        with left:
            st.subheader('Validation leaderboard')
            table=leaderboard()
            if not table.empty:
                compare=table[table.dataset==summary_name]
                st.dataframe(compare[['model','macro_F1','accuracy']],hide_index=True,column_config={'model':'Model','macro_F1':st.column_config.NumberColumn('Macro-F1',format='%.3f'),'accuracy':st.column_config.NumberColumn('Accuracy',format='%.3f')})
            else:st.caption('Train a model to see validation results.')
        with right:
            st.subheader('Latest experiments')
            st.dataframe(pd.DataFrame([{k:r[k] for k in ['model','status']} for r in runs[:7]]),hide_index=True)
        if overview is not None:
            st.subheader('Dataset distribution')
            selected_dataset=st.selectbox('Dataset',sorted(names,key=lambda n:n!=summary_name))
            summary=overview if selected_dataset==summary_name else dataset(selected_dataset)
            import altair as alt
            counts=summary.groupby(['split','language','label']).size().reset_index(name='examples')
            facet=st.selectbox('Group distribution by',['split','language'])
            chart=alt.Chart(counts).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X('sum(examples):Q',title='Examples'),y=alt.Y(facet+':N',title=None),
                color=alt.Color('label:N',scale=alt.Scale(domain=LABELS,range=['#4AD0A4','#E3A560','#7198C8']),title='Stance'),
                tooltip=[facet,'label','sum(examples)']).properties(height=150)
            st.altair_chart(chart,width='stretch')
        st.subheader('Recent predictions')
        history=recent()
        if history:st.dataframe(history,hide_index=True)
        else:st.caption('No predictions recorded yet.')
        if research_mode:
            with st.expander('System resources'):st.json(labs.jobs.system())
    elif page=='Dataset Management':
        f=st.file_uploader('Import labeled data',type=['csv','tsv','json'])
        if f:
            d=pd.read_json(f) if f.name.lower().endswith('.json') else pd.read_csv(f,sep='\t' if f.name.lower().endswith('.tsv') else ',',keep_default_na=False)
            st.dataframe(d.head(20))
            txt=st.selectbox('Text column',d.columns)
            label=st.selectbox('Label column',d.columns)
            lang=st.selectbox('Language column',[None,*d.columns])
            split=st.selectbox('Split column',[None,*d.columns],index=list(d.columns).index('split')+1 if 'split' in d else 0)
            seed=st.number_input('Split seed',value=42)
            mapping=st.text_area('Additional label mappings (JSON)','{}')
            ack=st.checkbox('This dataset has no existing split. Create a stratified split.')
            if st.button('Validate and save'):
                clean=pd.DataFrame(dict(text=d[txt].fillna('').astype(str),label=d[label].astype(str).str.lower().str.strip().map(ALIASES|json.loads(mapping)),language=d[lang] if lang else 'Unspecified'))
                if 'guid' in d: clean['guid']=d.guid
                if split: clean['split']=d[split].astype(str).str.strip().str.lower()
                elif ack:
                    a,b=train_test_split(clean.index,test_size=.2,stratify=clean.label,random_state=seed)
                    v,t=train_test_split(b,test_size=.5,stratify=clean.loc[b,'label'],random_state=seed)
                    for ids,s in [(a,'train'),(v,'validation'),(t,'test')]: clean.loc[ids,'split']=s
                else: raise ValueError('Select a split column or confirm split creation.')
                validate(clean)
                dest=DATA/(Path(f.name).stem+'-'+uuid.uuid4().hex[:8]+'.json')
                clean['split_origin']='supplied' if split else 'stratified'
                if not split: clean['split_seed']=seed
                clean.to_json(dest,orient='table',force_ascii=False)
                st.success('Saved '+dest.name)
        imported=[n for n in names if n.endswith('.json') and n!='GWSD-overlap-filtered.json']
        if imported:
            st.subheader('Manage imports')
            current=st.selectbox('Imported dataset',imported)
            new=st.text_input('New dataset name')
            if st.button('Rename',disabled=not new):
                change_dataset(current,new)
                st.rerun()
            confirm=st.checkbox('Confirm deletion of the selected imported dataset',key='delete-'+current)
            if st.button('Delete import',disabled=not confirm):
                change_dataset(current)
                st.rerun()
    elif page=='Dataset Details':
        name=st.selectbox('Dataset',sorted(names,key=lambda n:n!=VERSION))
        d=dataset(name)
        st.json(audit(d),expanded=False)
        languages=st.multiselect('Languages',d.language.unique(),default=list(d.language.unique()))
        labels=st.multiselect('Stances',LABELS,default=LABELS)
        query=st.text_input('Search text')
        if research_mode:
            labs.augmentation(name,d)
            with st.expander('Create cleaned copy'):
                ws=st.checkbox('Normalize whitespace',value=True)
                dup=st.checkbox('Remove repeated labeled rows within split')
                near=st.checkbox('Remove lower-priority cross-split near duplicates')
                if st.button('Save cleaned dataset'):
                    st.success(clean_copy(name,ws,deduplicate=dup,near=near))
        d=d[d.language.isin(languages)&d.label.isin(labels)&d.text.str.contains(query,regex=False,case=False,na=False)]
        st.dataframe(d.head(40))
        st.dataframe(pd.crosstab([d.language,d.split],d.label))
        st.write({'Rows':len(d),'Repeated text rows':int(d.text.duplicated().sum()),'Mean characters':d.text.str.len().mean()})
    elif page=='Training Center' and research_mode:labs.train_ui()
    elif page=='Auto Optimization':labs.optimization()
    elif page=='LLM Lab':labs.llm_ui(ready)
    elif page=='Analytics and Explainability':labs.analytics()
    elif page=='Training Center':
        name=st.selectbox('Dataset',names)
        kind=st.selectbox('Estimator',replacements or KINDS+['XLM-R','IndicBERT','Qwen LoRA','Multilingual MiniLM + SVM'])
        lang=st.selectbox('Language',['All'] if replacements else ['All',*LANGS])
        if kind in KINDS:
            c=st.number_input('Regularization C',min_value=.001,value=1.)
            word_max=st.slider('Maximum word n-gram',1,3,2)
            char_max=st.slider('Maximum character n-gram',3,6,5,disabled=kind in KINDS[:2])
            lower=st.checkbox('Lowercase text',value=True)
        elif kind=='Multilingual MiniLM + SVM':
            st.caption('Selects the SVM configuration by validation macro-F1 using a frozen multilingual sentence encoder.')
        elif kind in replacements:
            st.caption('Weighted transformer fine-tuning with validation-based checkpoint selection. mBERT trains three ensemble members.')
        else:
            epochs=st.number_input('Epochs',1,20,1)
            batch=st.number_input('Batch size',1,16,2)
            length=st.select_slider('Maximum tokens',[64,96,128,256],value=128)
            lr=st.number_input('Learning rate',min_value=0.000001,value=.00002,format='%.6f')
        seed=st.number_input('Random seed',value=42,disabled=kind=='Multilingual MiniLM + SVM' or kind in replacements)
        if st.button('Start training'):
            if kind in KINDS:
                command=[sys.executable,str(ROOT/'backend/core.py'),json.dumps([name,kind,lang,seed,c,word_max,char_max,lower])]
            elif kind=='Multilingual MiniLM + SVM':
                command=[sys.executable,str(ROOT/'improve_scores.py'),name,lang]
            elif kind in replacements:
                if any(r['status']=='TRAINING' for r in runs): raise ValueError('Another training run is active.')
                command=[sys.executable,str(ROOT/'train_replacements.py'),'--model',kind,'--dataset',name]
            else:
                if name==BUILTIN or lang!='All': raise ValueError('Select a validated derived dataset and All languages for neural training.')
                if any(r['status']=='TRAINING' and r['model'] not in KINDS for r in runs): raise ValueError('A neural training job is active. Wait for its checkpoint before starting another GPU run.')
                command=[sys.executable,str(ROOT/'backend/neural.py'),'--model',kind,'--dataset',name,'--seed',str(seed),'--epochs',str(epochs),'--batch',str(batch),'--length',str(length),'--lr',str(lr)]
            subprocess.Popen(command,cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW)
            st.success('Worker launched. Open Experiment History to inspect the run.')
    elif page in ('Experiment History','Model Registry','Model Comparison'):
        table=leaderboard()
        if not table.empty:
            filters=st.multiselect('Filter datasets',table.dataset.unique(),default=[VERSION] if VERSION in table.dataset.unique() else list(table.dataset.unique()))
            categories=st.multiselect('Model categories',table.category.unique(),default=list(table.category.unique()))
            langs=st.multiselect('Training languages',table.language.unique(),default=list(table.language.unique()))
            metric=st.selectbox('Ranking metric',['macro_F1','weighted_F1','accuracy','precision','recall'])
            table=table[table.dataset.isin(filters)&table.category.isin(categories)&table.language.isin(langs)].sort_values(metric,ascending=False)
            selected_models=st.multiselect('Compare models',table.model.unique(),default=list(table.model.unique()))
            table=table[table.model.isin(selected_models)]
            st.dataframe(table,hide_index=True)
            st.bar_chart(table.set_index('model')[metric])
        inspectable=runs if page=='Experiment History' else ready
        if inspectable:
            r=st.selectbox('Inspect run',inspectable,format_func=lambda x:f"{x['model']} · {x['status']} · {x['id'][:8]}")
            if 'validation' in r:
                split=st.selectbox('Evaluation split',[k for k in ['validation','test'] if k in r])
                st.subheader(split.title()+' results by stance')
                st.dataframe(pd.DataFrame({k:r[split][k] for k in LABELS}).T)
                st.caption('Confusion matrix · rows are observed stances, columns are model predictions')
                st.dataframe(pd.DataFrame(r[split]['confusion'],index=LABELS,columns=LABELS))
            if r.get('progress') and r['status']=='TRAINING':
                pr=r['progress']
                st.progress(pr['batch']/pr['batches'],text=f"Epoch {pr['epoch']} · {pr['stage']}")
            st.json(r,expanded=False)
            st.download_button('Export run',json.dumps(r,indent=2),r['id']+'.json')
        if page=='Model Registry' and research_mode:labs.registry_controls(ready)
        elif page=='Model Registry':
            st.subheader('Model availability')
            inventory=[]
            for kind in replacements or KINDS+['XLM-R','IndicBERT','Qwen LoRA','Multilingual MiniLM + SVM']:
                matches=[r for r in runs if r['model']==kind]
                available=any(r['status']=='READY' for r in matches)
                inventory.append({'Model':kind,'Status':'READY' if available else matches[0]['status'] if matches else 'NOT TRAINED','Evaluation':'Verified test metrics' if available else 'NOT EVALUATED'})
            st.dataframe(inventory,hide_index=True)
        st.caption('Ranking uses validation macro-F1. Compare models on the same dataset version.')
    elif page in ('Live Stance Detection','Multi-Model Comparison') and research_mode:labs.predict_ui(ready,page=='Multi-Model Comparison')
    elif page in ('Live Stance Detection','Multi-Model Comparison'):
        st.info(claim)
        text=st.text_area('Text to analyze')
        language=st.selectbox('Input language',['Auto (script heuristic)',*LANGS])
        selected=st.multiselect('Checkpoints',ready,default=ready[:1],format_func=lambda x:x['model']+' · '+x['id'][:8])
        if st.button('Analyze',disabled=not selected):
            if not text.strip(): raise ValueError('Enter text to analyze.')
            if language.startswith('Auto'): language='Bengali' if any('\u0980'<=ch<='\u09ff' for ch in text) else 'Hindi' if any('\u0900'<=ch<='\u097f' for ch in text) else 'English'
            for r in selected:
                m=load_model(r)
                if hasattr(m,'tokenizer'): m.language=language
                start=time.perf_counter()
                pred,probabilities=predict_one(m,text)
                ms=round((time.perf_counter()-start)*1000,2)
                record(r['model'],language,pred,ms)
                st.write(dict(model=r['model'],stance=pred,language=language,milliseconds=ms))
                if hasattr(m,'named_steps'):
                    features=m.named_steps['features']
                    clf=m.named_steps['classifier']
                    values=features.transform([text]).multiply(clf.coef_[list(clf.classes_).index(pred)]).tocsr()
                    signals=sorted(zip(features.get_feature_names_out()[values.indices],values.data),key=lambda x:-x[1])[:8]
                    if signals: st.dataframe(pd.DataFrame(signals,columns=['Feature','Contribution to predicted class score']),hide_index=True)
                if probabilities: st.bar_chart(pd.Series(probabilities,name='Probability'))
                del m
    elif page=='Final Evaluation CSV':
        from frontend.submission import render
        render(ready,best_record(runs))
    elif page=='Settings':
        st.session_state['submission_group'] = st.text_input('Evaluation group ID', value=st.session_state.get('submission_group', ''))
        from backend.jobs import system
        st.json(system())
        st.write('Local storage',str(ROOT))
        st.write('Python',sys.version)
        st.link_button('Open local API documentation','http://127.0.0.1:8518/docs')
        def change_palette():st.session_state['theme_preference']=st.session_state['palette_choice']
        st.selectbox('Appearance',['Charcoal','Navy'],index=int(st.session_state.get('theme_preference')=='Navy'),key='palette_choice',on_change=change_palette)
        st.caption('Appearance applies to this browser session.')
    else:
        st.write(claim)
        st.write('Compare stance classifiers across English, Hindi and Bengali. Macro-F1 weights each stance equally. Translated sentences share a source and should be evaluated together.')
except Exception as exc:
    st.error(str(exc))











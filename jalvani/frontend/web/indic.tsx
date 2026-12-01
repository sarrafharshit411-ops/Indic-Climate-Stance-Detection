import React,{useEffect,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {Activity,ChartNoAxesCombined,FileCheck,Leaf,MessageSquare} from 'lucide-react'
import {Bar,BarChart,ResponsiveContainer,ReferenceLine,Tooltip,XAxis,YAxis} from 'recharts'
import './indic.css'

type Score={macro_f1:number,accuracy:number,weighted_f1:number,confusion?:number[][]}
type Trial={id:string,status:string,dataset:string,config:Record<string,unknown>,epochs:{epoch:number,validation_macro_f1:number}[],seconds?:number}
type Model={grouped_validation?:Pick<Score,"macro_f1"|"accuracy">,eligible_default?:boolean,transfer?:Record<string,Score>,family?:string,base_validation?:Record<string,Score>,selected_epoch?:number,label_order?:string[],name:string,id?:string,status:string,validation?:Record<string,Score>,test?:Record<string,Score>,trials?:Trial[],active?:{epoch:number,batch:number,batches:number},config?:Record<string,unknown>}
type Report={examiner_retrain?:{models:string[],test:Record<string,Score>,rows:Record<string,number>},transfer_audit?:{rows:number,source:string,excluded_source_groups:number},baselines:{model:string,training_set:string,rows:number,validation:Record<string,Score>}[],models:Model[],best:string,splits:Record<string,{rows:number,sources:Record<string,number>}>,overlaps:Record<string,Record<string,number>>}
const pct=(value:number)=>`${(100*value).toFixed(2)}%`
async function checked(response:Response){
  if(!response.ok){const body=await response.json().catch(()=>({}));throw new Error(typeof body.detail==='string'?body.detail:'Request failed. Check the input and try again.')}
  return response
}
function Comparison({report}:{report:Report}){
  const [split,setSplit]=useState<'test'|'validation'|'transfer'>('validation')
  const [language,setLanguage]=useState('Overall')
  const [matrixModel,setMatrixModel]=useState('')
  const available=report.models.filter(m=>m[split]?.[language]?.confusion)
  const selected=available.find(m=>m.name===matrixModel)??available[0]
  const matrix=selected?.[split]?.[language]?.confusion
  const best=report.models.find(m=>m.id===report.best)
  const ranked=report.models.flatMap(model=>{const point=model[split]?.[language];return point?[{name:model.name,macro:Math.round(point.macro_f1*10000)/100}]:[]})
  return <>
    <div className="grid">
      <div className="card"><small>Validation leader</small><strong>{best?.name??'Awaiting results'}</strong></div>
      <div className="card"><small>Best validation Macro-F1</small><strong>{best?.validation?pct(best.validation.Overall.macro_f1):'—'}</strong></div>
      <div className="card"><small>Macro-F1 target</small><strong>&gt;79%</strong></div>
    </div>
    <section><h2>Model comparison</h2>
      <div className="tools">
        <label>Score split<select aria-label="Score split" value={split} onChange={e=>setSplit(e.target.value as 'test'|'validation'|'transfer')}><option value="validation">Validation</option><option value="test">Internal test</option>{report.transfer_audit&&<option value="transfer">GWSD transfer benchmark</option>}</select></label>
        <label>Language<select aria-label="Language" value={language} onChange={e=>setLanguage(e.target.value)}>{['Overall','Hindi','Bengali'].map(v=><option key={v}>{v}</option>)}</select></label>
      </div>
      <div className="scroll leaderboard"><table><thead><tr>{['Model','Status','Accuracy','Macro-F1','Weighted-F1','Macro-F1 >79%'].map(v=><th key={v}>{v}</th>)}</tr></thead><tbody>
      {report.models.map(model=>{const score=model[split]?.[language];const met=score&&score.macro_f1>.79;return <tr key={model.name}><th>{model.name}{model.family&&<><br/><small>{model.family}</small></>}</th><td>{model.status}{model.status==='TRAINING'&&model.active? ` · epoch ${model.active.epoch}, batch ${model.active.batch}/${model.active.batches}`:''}</td><td>{score?pct(score.accuracy):'—'}</td><td>{score?pct(score.macro_f1):'—'}</td><td>{score?pct(score.weighted_f1):'—'}</td><td className={met?'good':'pending'}>{score?(met?'Met':'Below target'):'Awaiting score'}</td></tr>})}
      </tbody></table></div>
      {ranked.length>0&&<div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart layout="vertical" data={ranked}><XAxis type="number" domain={[0,100]} unit="%"/><YAxis type="category" dataKey="name" hide/><Tooltip formatter={v=>`${v}%`}/><ReferenceLine x={79} stroke="#ffda91" strokeDasharray="4 4"/><Bar dataKey="macro" name="Macro-F1" fill="#75e2bf" barSize={25}/></BarChart></ResponsiveContainer></div>}
      {split==='transfer'&&report.transfer_audit?
      <small>{report.transfer_audit.rows} Hindi and Bengali rows from the earlier GWSD holdout after overlap screening. This benchmark was excluded from selection.</small>:
      <small>Validation selects checkpoints. Internal test scores use the supplied labeled holdout.</small>}
    </section>
    {split==='validation'&&report.models.some(m=>m.grouped_validation)&&<section><h2>New ensemble selection</h2>
      {report.models.filter(m=>m.grouped_validation).map(m=><p key={m.name}>{m.name} · {pct(m.grouped_validation!.macro_f1)} selection Macro-F1 · {m.eligible_default?'Passed default-model selection':'Comparison checkpoint'}</p>)}
      <small>Learned blends use source-grouped folds. The table shows the refitted validation results.</small></section>}
    {split==='transfer'&&report.examiner_retrain&&<section>
      <h2>Retrained on GWSD</h2>
      <p>{report.examiner_retrain.models.join(' + ')} · selected on GWSD validation.</p>
      <div className="grid">
        <div className="card"><small>{language} Macro-F1</small><strong>{pct(report.examiner_retrain.test[language].macro_f1)}</strong></div>
        <div className="card"><small>{language} accuracy</small><strong>{pct(report.examiner_retrain.test[language].accuracy)}</strong></div>
        <div className="card"><small>Same screened test benchmark</small><strong>{report.examiner_retrain.rows.test} rows</strong></div>
      </div>
    </section>}
    {matrix&&selected?.label_order&&<section><h2>Confusion matrix</h2><label>Model<select aria-label="Confusion matrix model" value={selected.name} onChange={event=>setMatrixModel(event.target.value)}>{available.map(m=><option key={m.name}>{m.name}</option>)}</select></label>
      <div className="scroll matrix"><table><thead><tr><th>Actual / predicted</th>{selected.label_order.map(label=><th key={label}>{label}</th>)}</tr></thead><tbody>{matrix.map((row,i)=><tr key={i}><th>{selected.label_order?.[i]}</th>{row.map((value,j)=><td key={j} className={i===j?'good':''}>{value}</td>)}</tr>)}</tbody></table></div></section>}
    <section><details><summary>Classical model experiments</summary><div className="scroll"><table><thead><tr><th>Model</th><th>Training mix</th><th>Rows</th><th>Validation Macro-F1</th></tr></thead><tbody>{[...report.baselines].sort((a,b)=>b.validation[language].macro_f1-a.validation[language].macro_f1).map(t=><tr key={t.model+t.training_set}><th>{t.model}</th><td>{t.training_set}</td><td>{t.rows}</td><td>{pct(t.validation[language].macro_f1)}</td></tr>)}</tbody></table></div></details></section>
    <section><h2>Training runs</h2>{report.models.filter(m=>m.trials).map(m=><details key={m.name}><summary>{m.name} · {m.trials?.length??0} runs</summary>
      {m.base_validation?.[language]&&<p>Base model Macro-F1 on validation · {pct(m.base_validation[language].macro_f1)}
      {m.selected_epoch&&<> · Selected epoch {m.selected_epoch}</>}</p>}
      {m.trials?.map(t=><p key={t.id}>{typeof t.config.training_mix==='string'?t.config.training_mix:t.dataset.includes('focus-balanced')?'Hindi and Neutral weighting · balanced mix':t.dataset.includes('focus-human')?'Hindi and Neutral weighting · human labels':t.dataset.includes('balanced')?'Balanced training mix':t.dataset.includes('full')?(t.config.parent_run?'Warm start · full training':'Full training mix'):t.dataset.includes('adapt')?'Warm start · human-labelled':'Human-labelled training'} · {t.status} · LR {String(t.config.lr)} · {String(t.config.epochs)} planned epochs · length {String(t.config.length)}
      {typeof t.config.teacher_weight==='number'&&<> · Distillation ({pct(t.config.teacher_weight)} teacher loss)</>}
      {typeof t.config.human_weight==='number'&&t.config.human_weight>1&&<> · {t.config.human_weight}× human-label weight</>}{typeof t.config.rank==='number'&&<> · LoRA rank {t.config.rank}</>}<br/><small>{t.epochs.map(e=>`Epoch ${e.epoch} ${pct(e.validation_macro_f1)}`).join(' · ')||'Awaiting first validation score'}</small></p>)}</details>)}</section>
  </>
}
function DatasetExplorer({report}:{report:Report}){
  const [split,setSplit]=useState('Train'),[language,setLanguage]=useState('All'),[stance,setStance]=useState('All')
  const [data,setData]=useState<{total:number,rows:{language:string,label:string,source:string,text:string}[]}>()
  const [error,setError]=useState('')
  useEffect(()=>{
    const ctrl=new AbortController()
    setData(undefined);setError('')
    const args=new URLSearchParams({split,language,stance})
    fetch('/api/dataset?'+args,{signal:ctrl.signal}).then(checked).then(r=>r.json()).then(setData).catch(e=>{
      if(!ctrl.signal.aborted)setError(String(e))
    })
    return()=>ctrl.abort()
  },[split,language,stance])
  return <><div className="grid">{Object.entries(report.splits).map(([name,part])=><div className="card" key={name}><small>{name}</small><strong>{part.rows.toLocaleString()}</strong><span>{Object.entries(part.sources).map(([k,v])=>v.toLocaleString()+' '+k.toLowerCase()).join(' · ')}</span></div>)}</div>
    <section><h2>Dataset explorer</h2><div className="tools">
      <label>Dataset split<select aria-label="Dataset split" value={split} onChange={e=>setSplit(e.target.value)}>{Object.keys(report.splits).map(v=><option key={v}>{v}</option>)}</select></label>
      <label>Dataset language<select aria-label="Dataset language" value={language} onChange={e=>setLanguage(e.target.value)}>{['All','Hindi','Bengali'].map(v=><option key={v}>{v}</option>)}</select></label>
      <label>Stance<select aria-label="Stance" value={stance} onChange={e=>setStance(e.target.value)}>{['All','Against','Favour','None'].map(v=><option key={v}>{v}</option>)}</select></label>
    </div>{error?<p role="alert">{error}</p>:data?<><p>{data.total.toLocaleString()} matching rows · {data.rows.length} shown</p><div className="scroll"><table><thead><tr><th>Comment</th><th>Language</th><th>Stance</th><th>Source</th></tr></thead><tbody>{data.rows.map((r,i)=><tr key={i}><td>{r.text}</td><td>{r.language}</td><td>{r.label}</td><td>{r.source}</td></tr>)}</tbody></table></div></>:<p>Loading rows…</p>}</section>
    <section><h2>Split checks</h2>{Object.entries(report.overlaps).map(([k,v])=><p key={k}>{k} · {Object.values(v).reduce((a,b)=>a+b,0)} overlapping IDs, groups, or normalized texts</p>)}</section></>
}
function App(){
 const tabs=[{name:'Model results',icon:ChartNoAxesCombined},{name:'Dataset',icon:Activity},{name:'Live prediction',icon:MessageSquare},{name:'Evaluation CSV',icon:FileCheck}]
 const [page,setPage]=useState(tabs[0].name),[report,setReport]=useState<Report>(),[loadError,setLoadError]=useState('')
 const [model,setModel]=useState('best'),[text,setText]=useState(''),[group,setGroup]=useState(''),[style,setStyle]=useState('Submission')
 const [file,setFile]=useState<File>(),[preview,setPreview]=useState<{rows:number,preview:{Id:string,text:string}[]}>()
 const [message,setMessage]=useState(''),[error,setError]=useState(false),[busy,setBusy]=useState(false)
 useEffect(()=>{let alive=true;async function refresh(){try{const r=await checked(await fetch('/api/results'));const data=await r.json();if(alive){setReport(data);setLoadError('')}}catch(e){if(alive)setLoadError(String(e))}}void refresh();const timer=setInterval(refresh,5000);return()=>{alive=false;clearInterval(timer)}},[])
 async function act(){
   setBusy(true);setMessage('');setError(false)
   try{
     if(page==='Live prediction'){
       const r=await checked(await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text,model})}));const p=await r.json();setMessage(p.label)
     }else{
       if(!file||!preview||!/^[A-Za-z0-9_-]{1,64}$/.test(group))throw Error('Choose a valid CSV and enter your assigned group ID.')
       const query=new URLSearchParams({group,style,model})
       const r=await checked(await fetch('/api/evaluation/export?'+query,{method:'POST',body:file}))
       const url=URL.createObjectURL(await r.blob());const a=document.createElement('a');a.href=url;a.download=`output_${group}.csv`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)
       setMessage(`Downloaded ${preview.rows} validated predictions in the original ID order.`)
     }
   }catch(e){setError(true);setMessage(e instanceof Error?e.message:'Request failed.')}finally{setBusy(false)}
 }
 async function upload(f?:File){
   setFile(f);setPreview(undefined);setMessage('');setError(false)
   if(!f)return
   setBusy(true)
   try{const r=await checked(await fetch('/api/evaluation/check',{method:'POST',body:f}));setPreview(await r.json())}
   catch(e){setMessage(e instanceof Error?e.message:'CSV check failed.');setError(true)}
   finally{setBusy(false)}
 }
 return <><div className="reading-progress" aria-hidden="true"/><header id="top"><div><div className="brand"><Leaf size={20}/> <span className="wordmark">JALVANI AI</span></div><a href="/docs">API documentation</a></div></header>
 <main>
 <div className="hero">
   <div className="earthrise" aria-hidden="true"/>
   <div className="hero-copy">
     <h1><span lang="hi" className="hero-devanagari">जलवाणी</span><span className="hero-english">JALVANI AI</span></h1>
     <p className="hero-tagline">Understanding voices.<br/>Decoding climate perspectives.</p>
     <p className="hero-descriptor">Multilingual AI for Climate Stance Detection</p>
     <a className="workspace-link" href="#workspace">Explore workspace <span aria-hidden="true">↓</span></a>
   </div>
   <a className="photo-credit" href="https://images.nasa.gov/details/as08-14-2383">Earthrise · Apollo 8 / NASA</a>
 </div> <nav id="workspace" aria-label="Workspace">{tabs.map(({name,icon:Icon})=><button key={name} className="nav-item" disabled={busy} aria-current={name===page} onClick={()=>{setPage(name);setMessage('');setError(false)}}><Icon size={17}/>{name}</button>)}</nav>
 <div key={page} className="workspace-view">
 {loadError&&<p className="notice error" role="alert">{loadError}</p>}
 {page==='Model results'&&report&&<Comparison report={report}/>}
 {page==='Dataset'&&report&&<DatasetExplorer report={report}/>}
 {(page==='Live prediction'||page==='Evaluation CSV')&&<section className="input-pane"><h2>{page}</h2>
 <p className="muted">Target claim · Climate change and global warming is a serious concern.</p>
 <div className="tools"><label>Model<select aria-label="Model" value={model} disabled={busy} onChange={e=>setModel(e.target.value)}><option value="best">Best validation model</option>{report?.models.filter(m=>m.id).map(m=><option key={m.id} value={m.id}>{m.name}</option>)}</select></label></div>
 {page==='Live prediction'?<label>Hindi or Bengali text<textarea value={text} disabled={busy} maxLength={50000} rows={5} onChange={e=>setText(e.target.value)}/></label>:<>
 <p>Upload UTF-8 <code>input.csv</code> with exactly <code>Id,text</code>. Export produces <code>Id,label</code> in original order.</p>
 <div className="tools"><label>Group ID<input value={group} onChange={e=>setGroup(e.target.value)} disabled={busy}/></label><label>Label format<select aria-label="Label format" value={style} onChange={e=>setStyle(e.target.value)} disabled={busy}><option value="Submission">AGREES / DISAGREES / NEUTRAL</option><option value="Indic archive">Favour / Against / None</option></select></label></div>
 <label>Evaluation CSV<input aria-label="Evaluation CSV" type="file" accept=".csv" disabled={busy} onChange={e=>void upload(e.target.files?.[0])}/></label>
 {preview&&<><p className="good">{preview.rows.toLocaleString()} input rows validated.</p><details><summary>Preview input IDs and text</summary><div className="scroll"><table><thead><tr><th>Id</th><th>Text</th></tr></thead><tbody>{preview.preview.map(row=><tr key={row.Id}><td>{row.Id}</td><td>{row.text}</td></tr>)}</tbody></table></div></details></>}</>}
 <p><button className="primary" disabled={busy||(page==='Live prediction'?!text.trim():!preview)} onClick={act}>{busy?'Processing…':page==='Live prediction'?'Classify stance':'Download validated CSV'}</button></p>
 {message&&<div className={`notice ${error?'error':''}`} role={error?'alert':'status'}>{message}</div>}
 </section>}
 </div><footer className="workspace-footer"><span lang="hi">जलवाणी</span><a href="#top">Back to top ↑</a></footer></main></>
}
createRoot(document.getElementById('root')!).render(<App/>)

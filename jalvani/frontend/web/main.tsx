import React,{useState} from 'react'
import {createRoot} from 'react-dom/client'
import {Leaf, Activity} from 'lucide-react'
import {BarChart,Bar,ResponsiveContainer,XAxis,YAxis,Tooltip,ReferenceLine} from 'recharts'
import metrics from './metrics.json'
import './style.css'

const tabs=['Performance','Live prediction','Evaluation CSV'] as const
function App(){
 const [page,setPage]=useState<string>(tabs[0]),[text,setText]=useState(''),[group,setGroup]=useState(''),[file,setFile]=useState<File>(),[result,setResult]=useState(''),[busy,setBusy]=useState(false)
 async function run(){
   setBusy(true);setResult('')
   try{
     if(page==='Live prediction'){
       const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text})});if(!r.ok)throw Error('Enter a nonempty text of up to 50,000 characters.')
       setResult((await r.json()).label)
     }else{
       if(!file||!/^[A-Za-z0-9_-]{1,64}$/.test(group))throw Error('Choose a CSV and enter a valid group ID.')
       const r=await fetch('/predict/csv',{method:'POST',body:file});if(!r.ok)throw Error(String((await r.json()).detail))
       const link=document.createElement('a');link.href=URL.createObjectURL(await r.blob());link.download='output_'+group+'.csv';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);setResult('Validated predictions downloaded.')
     }
   }catch(e){setResult(e instanceof Error?e.message:'Request failed.')}finally{setBusy(false)}
 }
 return <main><header><strong className="flex items-center gap-2"><Leaf/> GWSD AI</strong><a href="/docs">API documentation</a></header><h1>Climate stance intelligence</h1><nav>{tabs.map(x=><button key={x} disabled={busy} aria-current={x===page} onClick={()=>{setPage(x);setResult('')}}>{x}</button>)}</nav>
 {page==='Performance'?<><article><h2 className="flex items-center gap-2"><Activity/> Research ensemble · historical test</h2><p>Macro-F1 by language on 597 translated rows from 199 source examples. The dashed line marks the 70% target.</p><ResponsiveContainer width="100%" height={250}><BarChart layout="vertical" data={metrics.languages} margin={{left:14,right:20}}><XAxis type="number" domain={[0,100]} unit="%"/><YAxis type="category" dataKey="language"/><Tooltip/><ReferenceLine x={70} stroke="#ae661e" strokeDasharray="4 4"/><Bar dataKey="Macro-F1" fill="#247963" barSize={24}/></BarChart></ResponsiveContainer></article><article><h2>CPU model comparison</h2><p>Validation scores use the original multilingual validation split. The inference service runs the selected word SVM.</p><div className="scroll"><table><thead><tr><th>Model</th><th>Macro-F1</th><th>Accuracy</th></tr></thead><tbody>{metrics.portable.map(r=><tr key={r.model}><td>{r.model}</td><td>{r.f1}%</td><td>{r.accuracy}%</td></tr>)}</tbody></table></div></article></>:<article><h2>{page}</h2><p>Target claim: Climate change and global warming is a serious concern.</p><p className="mb-4">Model: word TF-IDF + linear SVM · English, Hindi and Bengali</p>{page==='Live prediction'?<label>Input text<textarea rows={5} value={text} onChange={e=>setText(e.target.value)}/></label>:<><label>Group ID<input value={group} onChange={e=>setGroup(e.target.value)}/></label><label>UTF-8 CSV with Id,text columns<input type="file" accept=".csv" onChange={e=>setFile(e.target.files?.[0])}/></label></>}<button className="primary" disabled={busy} onClick={run}>{busy?'Processing…':page==='Live prediction'?'Classify stance':'Generate predictions'}</button><output aria-live="polite">{result}</output></article>}</main>
}
createRoot(document.getElementById('root')!).render(<App/>)

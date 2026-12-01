import argparse,gc
from backend.core import *
from backend.replacements import BASES,Replacement
import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup,set_seed

def train_one(name,dataset_name,resume=None,options=None):
    from backend.worker_lock import training_slot
    with training_slot():
        return _train_one(name,dataset_name,resume,options)
def _train_one(name,dataset_name,resume,options):
    options=options or {}
    if options:
        from backend.quality import validate_for_training
        splits=("train","validation") if options.get("examiner_training_only") else ("train","validation","test")
        d=validate_for_training(dataset_name,splits)
    else:
        d=dataset(dataset_name)
        validate(d)
    language=options.get('language','All')
    if language!='All':
        d=d[d.language==language]
        validate(d,splits if options else ("train","validation","test"))
    seeds=[42,123,2026] if name=='mBERT ensemble' else [42]
    epochs=5 if name in ['MuRIL weighted','mBERT ensemble'] else 4
    length=256 if len(seeds)>1 else 128
    lr=3e-5 if len(seeds)>1 else 2e-5
    seeds=options.get('seeds',seeds)
    epochs=options.get('epochs',epochs)
    length=options.get('length',length)
    lr=options.get('lr',lr)
    batch=options.get('batch',8)
    accumulation=options.get('accumulation',2)
    uid=uuid.uuid4().hex
    path=RUNS/(uid+'.json')
    dest=STORAGE/'models'/uid
    cfg=dict(base=BASES[name],length=length,seeds=seeds,epochs=epochs,lr=lr,batch=batch,effective_batch=batch*accumulation,weight_power=.5 if len(seeds)>1 else 1,freeze_word_embeddings=True)
    cfg.update(options)
    r=dict(id=uid,model=name,status='TRAINING',dataset=dataset_name,language=language,start=time.time(),config=cfg,checkpoint=str(dest),epochs=[],family='notebook-replacement')
    save(path,r)
    try:
        import hashlib
        if (DATA/dataset_name).is_file(): r['dataset_sha256']=hashlib.sha256((DATA/dataset_name).read_bytes()).hexdigest()
        device='cuda' if options.get('device','auto')!='cpu' and torch.cuda.is_available() else 'cpu'
        if options.get('device')=='cuda' and device!='cuda':raise ValueError('CUDA is unavailable')
        tok=AutoTokenizer.from_pretrained(cfg['base'])
        splits={}
        for split in ['train','validation']:
            sub=d[d.split==split]
            tokens=tok(sub.text.tolist(),text_pair=[cfg['hypothesis']]*len(sub) if cfg.get('hypothesis') else None,truncation=True,max_length=length)
            splits[split]=([dict((k,v[i]) for k,v in tokens.items()) for i in range(len(sub))],np.array([LABELS.index(x) for x in sub.label]))
        tx,ty=splits['train']
        parallel_groups=None
        members=3
        if options.get('consistency'):
            train_rows=d[d.split=='train'].reset_index(drop=True)
            groups=train_rows.groupby('guid')
            if groups.label.nunique().max()!=1:
                raise ValueError("Consistency requires the same stance across translations.")
            if options.get("bilingual_pairs"):
                members=2
                paired=[]
                for _, rows in groups:
                    hi=rows.index[rows.language=="Hindi"].tolist()
                    bn=rows.index[rows.language=="Bengali"].tolist()
                    if len(hi)!=len(bn) or not hi:
                        raise ValueError("A bilingual consistency group needs aligned Hindi and Bengali rows.")
                    paired.extend(zip(hi,bn,strict=True))
                parallel_groups=np.asarray(paired)
            else:
                if set(groups.size())!={3}:
                    raise ValueError("Consistency requires three aligned translations per source.")
                parallel_groups=np.stack(list(groups.indices.values()))
            if batch%members:
                raise ValueError("Batch size must be divisible by the number of translations.")
        vx,vy=splits['validation']
        weights=torch.tensor((len(ty)/(3*np.bincount(ty)))**cfg['weight_power'],device=device,dtype=torch.float32)
        fitting = d[d.split=='train']
        row_weights = torch.ones(len(ty),device=device)
        if column := cfg.get("example_weight_column"):
            supplied = fitting[column].to_numpy(dtype=float)
            if not np.isfinite(supplied).all() or np.any(supplied <= 0):
                raise ValueError("Training example weights must be finite and positive.")
            row_weights *= torch.tensor(supplied,device=device,dtype=torch.float32)
        if cfg.get("human_weight"):
            human = torch.tensor(fitting.source.eq("Human-labelled").to_numpy(),device=device)
            row_weights[human] = cfg["human_weight"]
        soft_targets = None
        if cfg.get("distillation"):
            with np.load(STORAGE / cfg["distillation"], allow_pickle=False) as cache:
                if cache["dataset_sha256"].item() != r.get("dataset_sha256"):
                    raise ValueError("Teacher predictions do not match the training dataset.")
                teacher = cache["scores"]
                if teacher.shape != (len(ty),len(LABELS)) or not np.isfinite(teacher).all():
                    raise ValueError("Invalid teacher predictions.")
                soft_targets = torch.tensor(teacher,device=device,dtype=torch.float32)
        source=None
        if resume:
            if not all(ch in 'abcdef0123456789' for ch in resume): raise ValueError('Invalid run ID')
            source=json.loads((RUNS/(resume+'.json')).read_text())
            if source['model']!=name or source['dataset']!=dataset_name or source['config']!=cfg: raise ValueError('Resume configuration differs')
            r['resumed_from']=resume
        for seed in seeds:
            completed=[e for e in source['epochs'] if e['seed']==seed] if source else []
            if len(completed)==epochs:
                import shutil
                shutil.copytree(Path(source['checkpoint'])/str(seed),dest/str(seed))
                r['epochs'].extend(completed)
                save(path,r)
                continue
            set_seed(seed)
            load_options={'dtype':torch.float32} if options.get('precision')=='fp32' else {}
            if options.get('attention'):load_options['attn_implementation']=options['attention']
            model=AutoModelForSequenceClassification.from_pretrained(cfg['base'],num_labels=3,id2label=dict(enumerate(LABELS)),label2id={v:i for i,v in enumerate(LABELS)},**load_options).to(device)
            if cfg.get('initial_label_order'):
                head=getattr(model.classifier,'out_proj',model.classifier)
                if not isinstance(head,torch.nn.Linear):raise ValueError('Cannot reorder a non-linear classification head.')
                with torch.no_grad():
                    order=cfg['initial_label_order']
                    head.weight.copy_(head.weight[order].clone())
                    head.bias.copy_(head.bias[order].clone())
            if cfg['freeze_word_embeddings']:
                model.get_input_embeddings().requires_grad_(False)
            if cfg.get("freeze_lower_layers"):
                for layer in model.base_model.encoder.layer[:cfg["freeze_lower_layers"]]:
                    layer.requires_grad_(False)
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=options.get('weight_decay',.01))
            epoch_size=int(max(np.bincount(ty))*3) if options.get('sampling') in ['oversample','balanced'] else len(ty)
            steps=int(np.ceil(epoch_size/(batch*accumulation)))*epochs
            from transformers import get_scheduler
            sched=get_scheduler(options.get('scheduler','linear'),opt,num_warmup_steps=int(steps*options.get('warmup',.1)),num_training_steps=steps)
            best=-1
            rng=np.random.default_rng(seed)
            for ep in range(epochs):
                model.train()
                order=rng.permutation(len(tx))
                sampling=options.get('sampling','standard')
                if parallel_groups is not None:
                    order=parallel_groups[rng.permutation(len(parallel_groups))].ravel()
                if sampling=='weighted':
                    probability=1/np.bincount(ty)[ty]
                    order=rng.choice(len(tx),len(tx),replace=True,p=probability/probability.sum())
                elif sampling in ['oversample','balanced']:
                    blocks=[]
                    for k in range(3):
                        ids=np.flatnonzero(ty==k)
                        extra=rng.choice(ids,int(max(np.bincount(ty)))-len(ids),replace=True)
                        blocks.append(rng.permutation(np.concatenate([ids,extra])))
                    order=np.stack(blocks,axis=1).ravel()
                    if sampling=='oversample': rng.shuffle(order)
                batches=[order[i:i+batch] for i in range(0,len(order),batch)]
                running_loss=0.0
                for step,ids in enumerate(batches,1):
                    inputs=tok.pad([tx[i] for i in ids],padding=True,return_tensors='pt').to(device)
                    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda' and options.get('precision','bf16')=='bf16'):
                        logits=model(**inputs).logits
                        targets=torch.tensor(ty[ids],device=device)
                        ce=torch.nn.functional.cross_entropy(logits.float(),targets,reduction='none')
                        if options.get('label_smoothing'):
                            ce=torch.nn.functional.cross_entropy(logits.float(),targets,reduction='none',label_smoothing=options['label_smoothing'])
                        sample_weights = weights[targets]*row_weights[ids]
                        if options.get('loss')=='focal': ce=ce*(1-ce.neg().exp()).pow(2)
                        if soft_targets is not None:
                            temperature = cfg["temperature"]
                            student = (logits.float()/temperature).log_softmax(-1)
                            teacher = (soft_targets[ids]/temperature).softmax(-1)
                            imitation = torch.nn.functional.kl_div(student,teacher,reduction="none").sum(1)
                            strength = cfg["teacher_weight"]
                            ce = (1-strength)*ce + strength*imitation*temperature**2
                        loss=(ce*sample_weights).sum()/sample_weights.sum()
                        if parallel_groups is not None:
                            grouped=logits.float().softmax(-1).reshape(-1,members,3)
                            loss=loss+options['consistency']*(grouped-grouped.mean(1,keepdim=True)).square().mean()
                        running_loss+=float(loss.detach())
                    if not torch.isfinite(loss).item():raise FloatingPointError('Non-finite training loss')
                    (loss/min(accumulation,len(batches)-((step-1)//accumulation)*accumulation)).backward()
                    if step%accumulation==0 or step==len(batches):
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
                        opt.step()
                        sched.step()
                        opt.zero_grad()
                    if step%50==0:
                        if (RUNS/(uid+'.stop')).exists(): raise InterruptedError('Training cancelled by user')
                        if options.get('search_id') and (STORAGE/'logs'/(options['search_id']+'.stop')).exists(): raise InterruptedError('Optimization cancelled')
                        if options.get('deadline') and time.time()>=options['deadline']:raise InterruptedError('Optimization time limit reached')
                        r['progress']=dict(epoch=ep+1,stage=f'train seed {seed}',batch=step,batches=len(batches))
                        save(path,r)
                model.eval()
                preds=[]
                val_loss=0.0
                with torch.inference_mode():
                    for j in range(0,len(vx),16):
                        inputs=tok.pad(vx[j:j+16],padding=True,return_tensors='pt').to(device)
                        scores=model(**inputs).logits.float()
                        val_loss+=float(torch.nn.functional.cross_entropy(scores,torch.tensor(vy[j:j+16],device=device),reduction='sum'))
                        preds.extend(scores.argmax(-1).tolist())
                score=f1_score(vy,preds,labels=[0,1,2],average='macro')
                r['epochs'].append(dict(seed=seed,epoch=ep+1,validation_macro_f1=score,train_loss=running_loss/len(batches),validation_loss=val_loss/len(vy)))
                if score>best:
                    model.save_pretrained(dest/str(seed))
                    tok.save_pretrained(dest/str(seed))
                    best=score
                    best_epoch=ep
                save(path,r)
                print(name,seed,ep+1,score,flush=True)
                if ep-best_epoch>=options.get("patience",epochs): break
            del model,opt,sched,logits,loss
            gc.collect()
            torch.cuda.empty_cache()
        predictor=Replacement(r)
        for split in (['validation'] if options.get('validation_only') else ['validation','test']):
            sub=d[d.split==split]
            pred=predictor.predict(sub.text)
            report=classification_report(sub.label,pred,labels=LABELS,output_dict=True,zero_division=0)
            report['confusion']=confusion_matrix(sub.label,pred,labels=LABELS).tolist()
            if split=='validation' and options:
                from backend.diagnostics import diagnostics
                report=diagnostics(r,sub,pred)
            r[split]=report
        r['status']='READY'
    except InterruptedError as exc:
        r.update(status='CANCELLED',error=str(exc))
    except Exception:
        r.update(status='FAILED',error=traceback.format_exc())
        print(r['error'],flush=True)
    r['seconds']=time.time()-r['start']
    save(path,r)
    return r['status']=='READY'

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=list(BASES))
    p.add_argument('--dataset',default='GWSD-overlap-filtered.json')
    p.add_argument('--resume')
    args=p.parse_args()
    success=[train_one(n,args.dataset,args.resume) for n in ([args.model] if args.model else BASES)]
    sys.exit(0 if all(success) else 1)


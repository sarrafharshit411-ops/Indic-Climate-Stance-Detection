"""Train a multilingual encoder or a causal LoRA adapter on an existing split."""
if __package__:
    from .core import *
else:
    from core import *
import argparse, os
quant_path=Path(os.environ.get('LOCALAPPDATA',''))/'GWSD-AI/quant'
if quant_path.is_dir():sys.path.append(str(quant_path))
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM

CLAIM='Climate change and global warming is a serious concern.'
CHECKPOINTS={'XLM-R':'FacebookAI/xlm-roberta-base','IndicBERT':'ai4bharat/indic-bert','Qwen LoRA':'Qwen/Qwen2.5-0.5B-Instruct'}

def prompt(row):
    return f'Classify stance toward this claim: {CLAIM}\nLanguage: {row.language}\nText: {row.text}\nLABEL:'

def run(args):
    if __package__:
        from .worker_lock import training_slot
        with training_slot():return _run(args)
    return _run(args)

def _run(args):
    torch.manual_seed(args.seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    causal=args.model=='Qwen LoRA'
    base=CHECKPOINTS[args.model]
    uid=uuid.uuid4().hex
    path=RUNS/(uid+'.json')
    r=dict(id=uid,model=args.model,dataset=args.dataset,language='All',config=vars(args),start=time.time(),status='TRAINING',epochs=[])
    save(path,r)
    try:
        import hashlib
        if (DATA/args.dataset).is_file(): r['dataset_sha256']=hashlib.sha256((DATA/args.dataset).read_bytes()).hexdigest()
        d=dataset(args.dataset)
        validate(d)
        tok=AutoTokenizer.from_pretrained(base)
        if causal:
            sys.path.append(str(Path(os.environ['LOCALAPPDATA'])/'GWSD-AI/adapter'))
            from peft import LoraConfig,get_peft_model
            dtype=torch.bfloat16 if device=='cuda' and torch.cuda.is_bf16_supported() else torch.float32
            kwargs={}
            if getattr(args,'four_bit',False):
                if device!='cuda':raise ValueError('4-bit training requires a compatible GPU here.')
                from transformers import BitsAndBytesConfig
                from peft import prepare_model_for_kbit_training
                kwargs=dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype),device_map={'':0})
            model=AutoModelForCausalLM.from_pretrained(base,dtype=dtype,**kwargs)
            if kwargs:model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=args.checkpointing)
            model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
            tok.pad_token=tok.eos_token
        else:
            model=AutoModelForSequenceClassification.from_pretrained(base,num_labels=3)
        if not causal:
            model.base_model.embeddings.requires_grad_(False)
            r['frozen_embeddings']=True
        if not getattr(args,'four_bit',False):model.to(device)
        if args.checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.lr,weight_decay=args.weight_decay)
        total_steps=args.epochs*int(np.ceil(np.ceil((d.split=='train').sum()/args.batch)/args.accumulation))
        from transformers import get_linear_schedule_with_warmup
        scheduler=get_linear_schedule_with_warmup(opt,int(total_steps*args.warmup),total_steps)
        def batch(rows):
            if not causal:
                x=tok([v.text for v in rows],padding=True,truncation=True,max_length=args.length,return_tensors='pt')
                x['labels']=torch.tensor([LABELS.index(v.label) for v in rows])
            else:
                seq=[]; targets=[]
                for v in rows:
                    suffix=tok.encode(' '+v.label,add_special_tokens=False)+[tok.eos_token_id]
                    prefix=tok.encode(prompt(v),add_special_tokens=False)[-args.length+len(suffix):]
                    seq.append(prefix+suffix)
                    targets.append([-100]*len(prefix)+suffix)
                x=tok.pad({'input_ids':seq},return_tensors='pt')
                x['labels']=torch.tensor([t+[-100]*(x.input_ids.shape[1]-len(t)) for t in targets])
            return x.to(device)
        for epoch in range(args.epochs):
            losses={}
            for split in ['train','validation']:
                training=split=='train'
                model.train(training)
                loader=DataLoader(list(d[d.split==split].itertuples()),batch_size=args.batch,shuffle=training,collate_fn=list)
                total=0
                for step,rows in enumerate(loader,1):
                    with torch.set_grad_enabled(training):
                        loss=model(**batch(rows)).loss
                    if training:
                        window=min(args.accumulation,len(loader)-((step-1)//args.accumulation)*args.accumulation)
                        (loss/window).backward()
                        if step%args.accumulation==0 or step==len(loader):
                            opt.step()
                            scheduler.step()
                            opt.zero_grad()
                    total+=float(loss.detach())*len(rows)
                    if step%50==0:
                        if (RUNS/(uid+'.stop')).exists():raise InterruptedError('Training cancelled')
                        r['progress']=dict(epoch=epoch+1,stage=split,batch=step,batches=len(loader),loss=total/min(step*args.batch,len(loader.dataset)))
                        save(path,r)
                losses[split]=total/len(loader.dataset)
            r['epochs'].append(losses)
            save(path,r)
        dest=STORAGE/'models'/uid
        model.save_pretrained(dest)
        tok.save_pretrained(dest)
        r.update(status='TRAINED',checkpoint=str(dest))
        save(path,r)
        del model,opt
        torch.cuda.empty_cache()
        if __package__:
            from .inference import load_model
        else:
            from inference import load_model
        restored=load_model(r)
        for split in (['validation'] if getattr(args,'validation_only',False) else ['validation','test']):
            subset=d[d.split==split]
            pred=restored.predict(subset.text)
            r[split]=classification_report(subset.label,pred,labels=LABELS,output_dict=True,zero_division=0)
            r[split]['accuracy']=accuracy_score(subset.label,pred)
            r[split]['confusion']=confusion_matrix(subset.label,pred,labels=LABELS).tolist()
        r['status']='READY'
    except InterruptedError as exc:
        r.update(status='CANCELLED',error=str(exc))
    except Exception:
        r.update(status='FAILED',error=traceback.format_exc())
    r['seconds']=time.time()-r['start']
    save(path,r)
    print(r['status'],r.get('error',''))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=list(CHECKPOINTS),required=True)
    p.add_argument('--dataset',choices=[v.name for v in DATA.glob('*.json')],default='GWSD-overlap-filtered.json')
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--length',type=int,default=128)
    p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--accumulation',type=int,default=1)
    p.add_argument('--weight-decay',type=float,default=.01)
    p.add_argument('--warmup',type=float,default=.05)
    p.add_argument('--checkpointing',action='store_true')
    p.add_argument('--four-bit',action='store_true')
    run(p.parse_args())





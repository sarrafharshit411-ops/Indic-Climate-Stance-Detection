import argparse,json
from backend.bench import *


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('dataset');p.add_argument('config')
    a=p.parse_args();cfg=json.loads(a.config)
    if a.dataset not in [p.name for p in DATA.glob('*.json')]:raise ValueError('Unknown dataset')
    validate(dataset(a.dataset))
    if a.model in CLASSIC:classic(a.model,a.dataset,int(cfg.get('trial',0)),cfg.get('language','All'))
    elif a.model in PRIMARY:
        from train_replacements import train_one
        train_one(a.model,a.dataset,options=cfg|{'validation_only':True})
    elif a.model=='Qwen LoRA':
        from backend.neural import run as llm_train
        llm_train(argparse.Namespace(model=a.model,dataset=a.dataset,seed=42,lr=2e-5,epochs=1,batch=cfg.get('batch',2),length=128,accumulation=2,weight_decay=.01,warmup=.05,checkpointing=True,validation_only=True,four_bit=bool(cfg.get('four_bit',False))))
    else:raise ValueError('Unknown model')


    from backend.registry import update_best
    update_best()

from pathlib import Path
import os,sys
import joblib
class NeuralPredictor:
    def __init__(self,record):
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.causal=record['model']=='Qwen LoRA'
        path=record['checkpoint']
        self.tokenizer=AutoTokenizer.from_pretrained(path)
        if self.causal:
            sys.path.append(str(Path(os.environ['LOCALAPPDATA'])/'GWSD-AI/adapter'))
            from peft import AutoPeftModelForCausalLM
            self.model=AutoPeftModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16 if self.device=='cuda' and torch.cuda.is_bf16_supported() else torch.float32)
        else:
            self.model=AutoModelForSequenceClassification.from_pretrained(path)
        self.model.to(self.device).eval()
        self.length=record['config']['length']
        self.batched_labels=record['config'].get('four_bit',False)
    def predict(self,texts):
        import torch
        labels=['AGREE','DISAGREE','NEUTRAL']
        output=[]
        with torch.inference_mode():
            for text in texts:
                tok=self.tokenizer
                if self.causal:
                    lang=getattr(self,'language',None) or ('Bengali' if any('\u0980'<=c<='\u09ff' for c in text) else 'Hindi' if any('\u0900'<=c<='\u097f' for c in text) else 'English')
                    prompt=f'Classify stance toward this claim: Climate change and global warming is a serious concern.\nLanguage: {lang}\nText: {text}\nLABEL:'
                    if self.batched_labels:
                        sequences=[]
                        targets=[]
                        for label in labels:
                            suffix=tok.encode(' '+label,add_special_tokens=False)+[tok.eos_token_id]
                            prefix=tok.encode(prompt,add_special_tokens=False)[-self.length+len(suffix):]
                            sequences.append(prefix+suffix)
                            targets.append([-100]*len(prefix)+suffix)
                        batch=tok.pad({'input_ids':sequences},return_tensors='pt').to(self.device)
                        logits=self.model(**batch,use_cache=False).logits
                        scores=[]
                        for i,target in enumerate(targets):
                            ids=torch.tensor(target[1:],device=self.device)
                            keep=ids!=-100
                            scores.append(float(torch.nn.functional.cross_entropy(logits[i,:len(ids)][keep].float(),ids[keep])))
                        output.append(labels[scores.index(min(scores))])
                        continue
                    scores=[]
                    for label in labels:
                        suffix=tok.encode(' '+label,add_special_tokens=False)+[tok.eos_token_id]
                        prefix=tok.encode(prompt,add_special_tokens=False)[-self.length+len(suffix):]
                        ids=torch.tensor([prefix+suffix],device=self.device)
                        target=ids.clone()
                        target[:,:len(prefix)]=-100
                        scores.append(float(self.model(input_ids=ids,labels=target).loss))
                    output.append(labels[scores.index(min(scores))])
                else:
                    x=tok(text,truncation=True,max_length=self.length,return_tensors='pt').to(self.device)
                    output.append(labels[int(self.model(**x).logits.argmax())])
        return output

def load_model(record):
    if record.get('family')=='stance-ensemble':
        from .ensemble import StanceEnsemble
        return StanceEnsemble(Path(record['checkpoint']))
    if record.get('family')=='notebook-replacement':
        from .replacements import Replacement
        return Replacement(record)
    return joblib.load(record['checkpoint']) if record['checkpoint'].endswith('.joblib') else NeuralPredictor(record)



def predict_one(model,text):
    if hasattr(model,'predict_proba'):
        scores=model.predict_proba([text])[0]
        probabilities={str(label):float(value) for label,value in zip(model.classes_,scores)}
        if getattr(model,'use_probability_decision',False):
            return str(model.classes_[scores.argmax()]),probabilities
        return str(model.predict([text])[0]),probabilities
    return str(model.predict([text])[0]),None

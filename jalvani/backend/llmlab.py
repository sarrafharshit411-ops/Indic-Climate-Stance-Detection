import json,re,threading,gc
from .core import LABELS
BASE='Qwen/Qwen2.5-0.5B-Instruct'
class Lab:
    def __init__(self):self.model=None;self.tok=None;self.lock=threading.RLock()
    def unload(self):
        with self.lock:
            self.model=None;self.tok=None;gc.collect()
            import torch
            torch.cuda.empty_cache()
    def load(self):
        with self.lock:
            if self.model is not None:return
            import torch
            from transformers import AutoModelForCausalLM,AutoTokenizer
            self.tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
            self.model=AutoModelForCausalLM.from_pretrained(BASE,local_files_only=True,dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32).to('cuda' if torch.cuda.is_available() else 'cpu').eval()
    def classify(self,text,language,instruction='',few=False):
        if not text.strip():raise ValueError('Enter nonempty text.')
        with self.lock:
            import torch
            self.load()
            system='Classify stance toward the claim "Climate change and global warming is a serious concern." Respond with JSON containing stance (AGREE, DISAGREE or NEUTRAL) and a brief reason. '+instruction[:500]
            messages=[dict(role='system',content=system)]
            if few:
                for sample,stance in [('Warming poses a severe danger.','AGREE'),('The climate threat is exaggerated.','DISAGREE'),('The report was released Tuesday.','NEUTRAL')]:
                    messages.extend([dict(role='user',content=sample),dict(role='assistant',content=json.dumps(dict(stance=stance)))])
            messages.append(dict(role='user',content=f'Language: {language}\nText: {text[:4000]}'))
            last=''
            for _ in range(2):
                fmt=self.tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
                ids=self.tok(fmt,return_tensors='pt').to(self.model.device)
                with torch.inference_mode(): generated=self.model.generate(**ids,max_new_tokens=96,do_sample=False,pad_token_id=self.tok.eos_token_id)
                last=self.tok.decode(generated[0,ids.input_ids.shape[1]:],skip_special_tokens=True)
                for start in re.finditer(r'\{',last):
                    try:obj=json.JSONDecoder().raw_decode(last[start.start():])[0]
                    except ValueError:continue
                    if isinstance(obj,dict) and obj.get('stance') in LABELS:return dict(stance=obj['stance'],reason=str(obj.get('reason','')),confidence=None,format='JSON')
                messages.extend([dict(role='assistant',content=last),dict(role='user',content='Return exactly one valid JSON object with a single allowed stance.')])
            labels=set(re.findall(r'\b(?:AGREE|DISAGREE|NEUTRAL)\b',last))
            if len(labels)==1:return dict(stance=labels.pop(),reason='',confidence=None,format='label fallback')
            # Reuse the original classification prompt and score the three permitted completions.
            prompt=self.tok.apply_chat_template(messages[:-2],tokenize=False,add_generation_prompt=True)+'{"stance":"'
            prefix=self.tok.encode(prompt,add_special_tokens=False)
            scores={}
            with torch.inference_mode():
                for stance in LABELS:
                    suffix=self.tok.encode(stance+'"}',add_special_tokens=False)
                    ids=torch.tensor([prefix+suffix],device=self.model.device)
                    target=ids.clone();target[:,:len(prefix)]=-100
                    scores[stance]=-float(self.model(input_ids=ids,labels=target,use_cache=False).loss)
            return dict(stance=max(scores,key=scores.get),reason='',confidence=None,format='constrained label scoring after invalid generation')
lab=Lab()


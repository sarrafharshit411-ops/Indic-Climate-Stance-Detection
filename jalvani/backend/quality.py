from pathlib import Path
import hashlib,re,unicodedata
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from .core import *

VERSION='GWSD-audited-v1.json'
SOURCE='GWSD-overlap-filtered.json'
def normalize(value):
    return ' '.join(unicodedata.normalize('NFC',str(value)).split())
def audit(d):
    text=d.text.fillna('').map(normalize)
    key=text.str.casefold()
    return dict(rows=len(d),sources=int(d.guid.nunique()) if 'guid' in d else None,inconsistent_source_labels=int((d.groupby('guid').label.nunique()>1).sum()) if 'guid' in d else None,mean_characters=float(text.str.len().mean()) if len(d) else 0,p95_characters=float(text.str.len().quantile(.95)) if len(d) else 0,largest_to_smallest_class_ratio=float(d.label.value_counts().max()/d.label.value_counts().min()) if len(d.label.dropna()) else None,encoding_review=int(text.str.contains('�|Ã.|â€').sum()),split=d.split.value_counts().to_dict(),classes=d.label.value_counts().to_dict(),languages=d.language.value_counts().to_dict(),missing=d.isna().sum().to_dict(),empty=int(text.eq('').sum()),invalid_labels=int((~d.label.isin(LABELS)).sum()),repeated_text=int(key.duplicated().sum()),conflicting_text_keys=int((d.groupby(key).label.nunique()>1).sum()),short_under_12=int(text.str.len().lt(12).sum()),long_over_1000=int(text.str.len().gt(1000).sum()),script_review=int(((d.language.eq('Bengali') & ~text.str.contains('[\u0980-\u09ff]')) | (d.language.eq('Hindi') & ~text.str.contains('[\u0900-\u097f]'))).sum()))
def near_pairs(d,threshold=.92):
    pairs=[]
    for lang,group in d.groupby('language'):
        group=group.reset_index(drop=True)
        x=TfidfVectorizer(analyzer='char',ngram_range=(3,5),dtype=np.float32).fit_transform(group.text.map(normalize))
        for start in range(0,len(group),100):
            sims=(x[start:start+100]@x.T).tocoo()
            for i,j,sim in zip(sims.row,sims.col,sims.data):
                i+=start
                if i>=j or sim<threshold: continue
                a,b=group.iloc[i],group.iloc[j]
                pairs.append(dict(language=lang,left=a.guid,right=b.guid,left_split=a.split,right_split=b.split,similarity=float(sim)))
    return pairs
def prepare():
    d=dataset(SOURCE)
    validate(d)
    pairs=near_pairs(d)
    rank={'train':0,'validation':1,'test':2}
    excluded=set()
    for pair in pairs:
        l,r=pair['left_split'],pair['right_split']
        if l!=r: excluded.add(pair['left' if rank[l]<rank[r] else 'right'])
    clean=d[~d.guid.isin(excluded)].copy()
    validate(clean)
    assert list(clean[clean.split=='test'].text)==list(d[d.split=='test'].text)
    raw=clean.to_json(orient='table',force_ascii=False)
    out=DATA/VERSION
    if out.exists() and out.read_text(encoding='utf8')!=raw: raise RuntimeError('Existing audit version has different contents.')
    if not out.exists(): out.write_text(raw,encoding='utf8')
    result=dict(source=SOURCE,dataset=VERSION,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),before=audit(d),after=audit(clean),threshold=.92,excluded_source_ids=sorted(excluded),pairs=pairs)
    save(ROOT/'research'/'dataset-audit.json',result)
    print(result['after'],len(excluded))
if __name__=='__main__': prepare()


def clean_copy(name,whitespace=True,remove_empty=True,remove_invalid=True,deduplicate=False,near=False):
    if name not in [p.name for p in DATA.glob('*.json')]+[BUILTIN]:raise ValueError('Unknown dataset')
    d=dataset(name).copy()
    if 'guid' not in d:d['guid']=['row-'+str(i) for i in range(len(d))]
    held=d[d.split=='test'].copy()
    work=d[d.split!='test'].copy()
    if whitespace:work['text']=work.text.fillna('').map(normalize)
    if remove_empty:work=work[work.text.fillna('').str.strip().ne('')]
    if remove_invalid:work=work[work.label.isin(LABELS)]
    if deduplicate:work=work.drop_duplicates(['split','language','text','label'])
    out=pd.concat([work,held],ignore_index=True)
    if near:
        rank={'train':0,'validation':1,'test':2}
        exclude=set()
        for pair in near_pairs(out):
            l,r=pair['left_split'],pair['right_split']
            if l!=r:exclude.add((l,pair['left']) if rank[l]<rank[r] else (r,pair['right']))
        out=out[[ (s,g) not in exclude for s,g in zip(out.split,out.guid)]]
    validate(out)
    dest=DATA/('cleaned-'+uuid.uuid4().hex[:12]+'.json')
    out.to_json(dest,orient='table',force_ascii=False)
    return dest.name

def validate_for_training(name, splits=("train","validation","test")):
    d=dataset(name)
    validate(d,splits)
    if name==VERSION:
        expected=json.loads((ROOT/'research'/'dataset-audit.json').read_text())['sha256']
        if hashlib.sha256((DATA/name).read_bytes()).hexdigest()!=expected:raise ValueError('Audited dataset fingerprint mismatch.')
        return d
    check=d.copy()
    if 'guid' not in check:check['guid']=check.index.astype(str)
    if any(p['left_split']!=p['right_split'] for p in near_pairs(check)):
        raise ValueError('Near-duplicate texts cross splits. Use Dataset Details to create an audited copy.')
    return d
def reviewed_augmentation(name,guid,language,text):
    d=validate_for_training(name)
    if 'guid' not in d:raise ValueError('Source IDs are required for reviewed augmentation.')
    sources=d[(d.guid.astype(str)==str(guid)) & (d.split=='train')]
    if sources.empty or sources.label.nunique()!=1:raise ValueError('Select a uniquely labeled training source.')
    if language not in LANGS or not normalize(text):raise ValueError('Provide language and a nonempty reviewed text.')
    if normalize(text).casefold() in set(d.text.map(lambda s:normalize(s).casefold())):raise ValueError('This text already exists.')
    row=sources.iloc[0].copy()
    row['text']=normalize(text);row['language']=language
    merged=pd.concat([d,pd.DataFrame([row])],ignore_index=True)
    validate(merged)
    if any(q['left_split']!=q['right_split'] for q in near_pairs(merged)):raise ValueError('Augmentation overlaps held-out data.')
    dest=DATA/('reviewed-'+uuid.uuid4().hex[:12]+'.json')
    merged.to_json(dest,orient='table',force_ascii=False)
    return dest.name

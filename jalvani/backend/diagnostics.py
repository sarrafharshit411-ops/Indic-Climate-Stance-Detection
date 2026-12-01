"""Per-family validation diagnostics. Flags identify review candidates only."""
import re
import numpy as np
from .bench import report
from .core import STORAGE,save
def diagnostics(r,rows,pred,confidence=None):
    pred=np.asarray(pred)
    output=report(rows.label,pred)
    output['language_reports']={l:report(group.label,pred[rows.language==l]) for l,group in rows.groupby('language')}
    flags={}
    if 'guid' in rows:
        for guid,group in rows.assign(prediction=pred).groupby('guid'):
            flags[guid]=group.prediction.nunique()>1
    errors=[]
    for i,(row,label) in enumerate(zip(rows.itertuples(),pred)):
        if row.label==label:continue
        tags=[]
        if len(row.text.split())<7:tags.append('short text')
        if re.search(r'\b(no|not|never|cannot)\b|नहीं|নেই|নয়',row.text,re.I):tags.append('negation marker')
        guid=getattr(row,'guid',None)
        if flags.get(guid):tags.append('predictions differ across translations')
        errors.append(dict(guid=guid,observed=row.label,predicted=str(label),language=row.language,text=row.text,confidence=float(confidence[i]) if confidence is not None else None,review_flags=tags))
    folder=STORAGE/'research';folder.mkdir(exist_ok=True)
    save(folder/(r['id']+'-errors.json'),errors)
    return output


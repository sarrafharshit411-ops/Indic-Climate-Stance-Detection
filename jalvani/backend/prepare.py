from core import *
d=dataset(BUILTIN)
key=d.text.str.strip().str.casefold()
cross=d.groupby(key).split.nunique()
excluded=d.loc[key.isin(cross[cross>1].index),'guid'].unique()
clean=d[~d.guid.isin(excluded)]
validate(clean)
out=DATA/'GWSD-overlap-filtered.json'
if not out.exists(): clean.to_json(out,orient='table',force_ascii=False)
print(len(excluded),len(clean),clean.split.value_counts())
for kind in KINDS:
    print(kind,train(out.name,kind,'All',42,1)['status'],flush=True)

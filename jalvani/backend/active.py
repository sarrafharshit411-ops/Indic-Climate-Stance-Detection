from .core import STORAGE
import json

def active_runs(records):
    ready=[r for r in records if r['status']=='READY']
    catalog=STORAGE/'models'/'active-families.json'
    if catalog.exists():
        families=json.loads(catalog.read_text(encoding='utf8'))
        ready=[r for r in ready if r['model'] in families and r.get('family')=='notebook-replacement']
    return ready


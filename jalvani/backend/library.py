from .core import DATA,RUNS
import json,re
def change_dataset(name,new_name=None):
    path=DATA/name
    if path.parent!=DATA or not re.fullmatch(r'.+-[a-f0-9]{8}\.json',name):
        raise ValueError('Only imported datasets can be managed.')
    if any(json.loads(p.read_text())['dataset']==name for p in RUNS.glob('*.json')):
        raise ValueError('An experiment references this dataset. Its name and contents must be retained for reproducibility.')
    if new_name is None:
        path.unlink()
    else:
        if not re.fullmatch(r'[\w -]{1,64}',new_name): raise ValueError('Use 1–64 letters, digits, spaces or hyphens.')
        dest=DATA/(new_name+'-'+name[-13:])
        if dest.exists(): raise ValueError('Name already in use.')
        path.rename(dest)


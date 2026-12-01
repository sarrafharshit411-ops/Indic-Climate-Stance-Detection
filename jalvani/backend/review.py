import sqlite3
from contextlib import closing
from .core import STORAGE
TAGS=['Sarcasm','Negation','Ambiguous stance','Translation artifact','Short text','Needs context','Other']
def connect():
    db=sqlite3.connect(STORAGE/'logs'/'activity.sqlite',timeout=10)
    db.execute('CREATE TABLE IF NOT EXISTS error_reviews(run TEXT, guid TEXT, language TEXT, tag TEXT, note TEXT, PRIMARY KEY(run,guid,language))')
    return db
def save_review(uid,guid,lang,tag,note):
    if tag not in TAGS:raise ValueError('Choose a valid error category.')
    with closing(connect()) as db,db:
        db.execute('INSERT OR REPLACE INTO error_reviews VALUES(?,?,?,?,?)',(uid,str(guid),lang,tag,note[:3000]))
def reviews(uid):
    with closing(connect()) as db:
        return [dict(guid=g,language=l,category=t,note=n) for g,l,t,n in db.execute('SELECT guid,language,tag,note FROM error_reviews WHERE run=?',(uid,))]


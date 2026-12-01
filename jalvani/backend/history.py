import sqlite3
from contextlib import closing
from .core import STORAGE
def connection():
    db=sqlite3.connect(STORAGE/'logs'/'activity.sqlite',timeout=10)
    db.execute('CREATE TABLE IF NOT EXISTS predictions(created TEXT DEFAULT CURRENT_TIMESTAMP,model TEXT,language TEXT,stance TEXT,milliseconds REAL)')
    return db
def record(model,lang,label,ms):
    with closing(connection()) as db, db:
        db.execute('INSERT INTO predictions(model,language,stance,milliseconds) VALUES(?,?,?,?)',(model,lang,label,ms))
def recent():
    with closing(connection()) as db:
        return [dict(zip(['UTC','Model','Language','Stance','Milliseconds'],row)) for row in db.execute('SELECT * FROM predictions ORDER BY rowid DESC LIMIT 20')]



"""Validate examiner CSVs, group overlapping examples and prepare training splits."""
import unicodedata

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .core import ALIASES, LABELS
from .quality import near_pairs
from .stance_adjustment import language_of

SOURCE_KEYS = ("semantic_group_id","source_group_id","original_guid")

def normalize(text):
    return " ".join(unicodedata.normalize("NFKC",text).split())

def read_labeled(path):
    frame=pd.read_csv(path,encoding="utf-8-sig",dtype=str,keep_default_na=False)
    if not {"text","label"} <= set(frame.columns):
        raise ValueError("Labeled CSV files need text and label columns.")
    frame["text"]=frame.text.map(normalize)
    if "guid" in frame:
        frame=frame.rename(columns={"guid":"original_guid"})
    frame["label"]=frame.label.str.strip().str.casefold().map(ALIASES)
    if frame.text.eq("").any() or frame.label.isna().any():
        raise ValueError("Blank text or unknown label. Use Favour/Against/None or AGREES/DISAGREES/NEUTRAL.")
    if "language" not in frame:
        frame["language"]=frame.text.map(language_of)
    else:
        frame["language"]=frame.language.str.strip()
        blank=frame.language.eq("")
        frame.loc[blank,"language"]=frame.loc[blank,"text"].map(language_of)
    return frame

def group(frame):
    frame=frame.reset_index(drop=True).fillna("").copy()
    parent=list(range(len(frame)))
    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def join(left,right):
        parent[root(left)]=root(right)
    group_columns=[name for name in SOURCE_KEYS if name in frame]
    keys=[frame.text.str.casefold(),*(frame[k].str.strip().str.casefold() for k in group_columns)]
    for values in keys:
        seen={}
        for i,value in enumerate(values):
            if value:
                join(i,seen.setdefault(value,i))
    for hit in near_pairs(frame.assign(guid=frame.index.astype(str),split="all")):
        join(int(hit["left"]),int(hit["right"]))
    frame["guid"]=[str(root(i)) for i in range(len(frame))]
    return frame

def prepare(train_csv, validation_csv=None):
    train=read_labeled(train_csv).assign(split="train")
    if validation_csv:
        validation=read_labeled(validation_csv).assign(split="validation")
        frame=group(pd.concat((train,validation),ignore_index=True))
        if (frame.groupby("guid").split.nunique()>1).any():
            raise ValueError("Validation shares a source group or duplicate text with training.")
    else:
        frame=group(train)
        labels=np.asarray(frame.label)
        if frame.guid.nunique()<5:
            raise ValueError("Need at least five independent source groups or a separate validation CSV.")
        splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
        split=next(((a,b) for a,b in splitter.split(frame,labels,frame.guid)
                    if set(labels[a])==set(labels[b])==set(LABELS)),None)
        if split is None:
            raise ValueError("Could not create a grouped split with all three classes.")
        frame.loc[split[1],"split"]="validation"
    if any(set(rows.label)!=set(LABELS) for _,rows in frame.groupby("split")):
        raise ValueError("Both training and validation must contain all three labels.")
    return frame[["text","label","language","guid","split",*[k for k in SOURCE_KEYS if k in frame]]].fillna("")

"""Fingerprint prepared arrays separately from NPZ container and compression."""
import hashlib
import json
from pathlib import Path
import numpy as np
import sys
import re

def fingerprints(samples, profiles):
    out={}
    for p in sorted(profiles):
        if not re.fullmatch('[A-Z0-9]+',p): raise ValueError('bad profile')
        f=samples/(p+'.npz')
        if not f.is_file():continue
        with np.load(f,allow_pickle=False) as pack:
            out[p]={}
            for k in sorted(pack.files):
                a=pack[k]
                out[p][k]=[a.dtype.str,list(a.shape),hashlib.sha256(a.tobytes(order='C')).hexdigest()]
    return out

if __name__=='__main__':
    samples,reference,output=map(Path,sys.argv[1:])
    expected=json.loads(reference.read_text(encoding='utf-8'))
    actual=fingerprints(samples,expected)
    diff={p:[k for k in sorted(set(expected[p])|set(actual[p])) if expected[p].get(k)!=actual[p].get(k)] for p in actual}
    mismatch={p:v for p,v in diff.items() if v}
    print('ARRAYS_VS_REVIEW','MATCH',len(actual)-len(mismatch),'DIFFERENT',len(mismatch),'MISSING',len(expected)-len(actual))
    with output.open('x',encoding='utf-8') as out:
        json.dump(dict(different=mismatch,missing=sorted(set(expected)-set(actual)),profiles=actual),out,indent=2)

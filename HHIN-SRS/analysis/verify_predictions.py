"""Recompute metrics and verify matched evaluation candidates for four run folders."""
import argparse
from indexing import rank_rows
import csv,json,hashlib
from pathlib import Path
import numpy as np

repo = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--runs', type=Path, default=repo/'runs')
parser.add_argument('--out', type=Path, default=repo/'outputs'/'verified')
for stage in ['lp', 'kg', 'primary', 'resampled']:
    parser.add_argument('--'+stage, type=Path, help='Override a single stage directory')
options = parser.parse_args()
if not __debug__:
    parser.error('Re-run without -O to enable scientific checks.')
bases = {stage: getattr(options, stage) or options.runs/stage
         for stage in ['lp', 'kg', 'primary', 'resampled']}
here = options.out
here.mkdir(parents=True, exist_ok=True)

def dump(name,rows):
    with (here/name).open('w',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(f):
    with f.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def digest(x):return hashlib.sha256(x).hexdigest()
def auc_ap(y,s):
    assert len(y)==len(s) and np.isfinite(s).all()
    i=np.argsort(-s,kind='stable')
    y=y[i];s=s[i]
    ends=np.r_[np.flatnonzero(np.diff(s)),len(s)-1]
    tp=np.cumsum(y,dtype=np.int64)[ends]
    fp=ends+1-tp
    hits=np.diff(np.r_[0,tp])
    auc=(hits*(len(s)-tp[-1]-0.5*(fp+np.r_[0,fp[:-1]]))).sum()/(tp[-1]*fp[-1])
    return auc, (hits*(tp/(ends+1))).sum()/tp[-1]
def lpmetrics(z,matched):
    e,y,s=z['edges'],z['labels'],z['scores']
    out=[];width=11 if matched else 0
    for t in np.unique(e[:,2]):
        m=e[:,2]==t
        h,l,a=e[m,0],y[m],s[m]
        auc=auc_ap(l,a)[0]
        if matched:
            assert z['width']==11 and np.all(l.reshape(-1,width)[:,0]==1)
            q=a.reshape(-1,width)
            rank=1+(q[:,1:]>q[:,:1]).sum(1)+.5*(q[:,1:]==q[:,:1]).sum(1)
            mrr=np.mean(1/rank)
        else:
            # Preserve head order for ties. Lexsort is equivalent for the top positive
            # whenever a tie does not straddle the first positive.
            ix=np.lexsort((-a,h));hh=h[ix];ll=l[ix];aa=a[ix]
            starts=np.r_[0,1+np.flatnonzero(np.diff(hh))]
            positives=np.where(ll==1,np.arange(len(ll)),len(ll))
            first=np.minimum.reduceat(positives,starts)
            assert np.all(first<np.r_[starts[1:],len(hh)])
            rank=first-starts+1
            # Check rare score ties against the reference per-head ordering.
            ends=np.r_[starts[1:],len(hh)]
            ties=((rank>1)&(aa[first-1]==aa[first]))|((first+1<ends)&(aa[np.minimum(len(aa)-1,first+1)]==aa[first]))
            for j in np.flatnonzero(ties):
                ix=np.flatnonzero(h==hh[starts[j]])
                rank[j]=np.flatnonzero(l[ix][np.argsort(-a[ix])]==1)[0]+1
            mrr=np.mean(1/rank)
        out.append((auc,mrr))
    return np.mean(out,axis=0)
def kgmetrics(z):
    r=z['rank'];pos=z['positive_score'].reshape(-1);neg=z['negative_score'].reshape(-1)
    assert len(pos)*10==len(neg)
    a,p=auc_ap(np.r_[np.ones(len(pos),dtype=int),np.zeros(len(neg),dtype=int)],np.r_[pos,neg])
    return [np.mean(1/r),np.mean(r<=1),np.mean(r<=3),np.mean(r<=10),a,p]
series={};audit={};manifest=[];candidates={}
for tag,base in bases.items():
    islp=tag=='lp'
    source=base/('results.csv' if islp else 'runs.csv')
    data=read(source)
    expected = dict(lp=90, kg=75, primary=10, resampled=10)[tag]
    if len(data) != expected:
        raise ValueError(f'{source} has {len(data)} rows, expected {expected}')
    names=['test_auc','test_mrr','matched_test_auc','matched_test_mrr'] if islp else ['MRR','Hits@1','Hits@3','Hits@10','SampledAUC','SampledAUPR']
    kept=[];error=0;nf=0;npositive=0
    for row in data:
        graph,seed,model=row['dataset'],int(row['seed']),row['condition' if islp else 'variant']
        entry=base/graph/(f'seed_{seed}' if islp else model)/(model if islp else f'seed_{seed}')
        computed=[]
        for prefix in (['','matched_'] if islp else ['']):
            pred=entry/(prefix+'predictions.npz')
            nf+=1
            manifest.append(dict(experiment=tag,dataset=graph,model=model,seed=seed,file=pred.name,sha256=digest(pred.read_bytes())))
            with np.load(pred,allow_pickle=False) as z:
                groups=['edges','labels'] if islp else ['triples','negative_tails']
                key=(tag,graph,prefix)
                hashset=tuple(digest(z[k].tobytes()) for k in groups)
                assert candidates.setdefault(key,hashset)==hashset
                if islp:
                    computed.extend(lpmetrics(z,bool(prefix)))
                    if not prefix:npositive+=int(z['labels'].sum())
                else:
                    computed=kgmetrics(z)
                    npositive+=len(z['rank'])
                    if tag in ['primary','resampled']:
                        for (h,r,t),rank in zip(z['triples'],z['rank']):
                            key=(tag,seed,int(h),int(r),int(t))
                            series.setdefault(key,{})[model]=float(rank)
        if not np.isfinite(computed).all() or any(not np.isfinite(float(row[k])) for k in names):
            raise ValueError(f'Non-finite metric in {entry}')
        rowerr=max(abs(v-float(row[k])) for v,k in zip(computed,names))
        if rowerr>1e-10:print('Mismatch',tag,graph,seed,model,rowerr,computed,[row[k] for k in names])
        error=max(error,rowerr)
        kept.append({k:row[k] for k in ['dataset','seed']+(['condition','parameters','selected_warm_checkpoint'] if islp else ['variant'])+names})
    print(tag,len(kept),'files',nf,'error',error,flush=True)
    audit[tag]=dict(runs=len(data),prediction_files=nf,positive_evaluations=npositive,largest_metric_difference=float(error),source_sha256=digest(source.read_bytes()),identical_candidates_within_dataset=True)
    dump(tag+'.csv',kept)
dump('input_hashes.csv',manifest)
ranks=[dict(partition=p,seed=i,head=h,relation=r,tail=t,pooled=d['Pooled'],srs=d['Full']) for (p,i,h,r,t),d in sorted(series.items())]
assert len(ranks)==1130
dump('ranks.csv',list(rank_rows(ranks)))
(here/'verification.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
assert max(x['largest_metric_difference'] for x in audit.values())<1e-10

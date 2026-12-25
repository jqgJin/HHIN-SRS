"""Matched fixed-weight checks on saved LP models. Reads the archives, trains nothing."""
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import sys,json,hashlib,csv
import numpy as np
import torch
sys.dont_write_bytecode=True
torch.set_num_threads(2)
import argparse
repo = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--lp-root', type=Path, default=repo/'input'/'lp')
parser.add_argument('--archive', type=Path, default=repo/'runs'/'lp')
parser.add_argument('--out', type=Path, default=repo/'outputs'/'diagnostics')
options = parser.parse_args()
if not __debug__:
    parser.error('Re-run without -O to enable scientific checks.')
root = options.out
root.mkdir(exist_ok=True, parents=True)
src = repo/'training'/'01_LP_HGB'
out = options.archive

manifest=json.loads((out/'manifest.json').read_text('utf8'))
code=hashlib.sha256()
for name in ['data.py','model.py','train.py','run.py','test_core.py']:
    code.update(name.encode('ascii'))
    code.update((src/name).read_bytes())
assert code.hexdigest()==manifest['code_sha256']
sys.path.insert(0,str(src))
from data import Dataset, array_hash, split_edges
from model import BaseReadout, HybridReadout, make_encoder, LayerReadout
from train import restore, evaluate
args=SimpleNamespace(**manifest['config'])
args.device='cpu'
def readcsv(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (root/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def ck(d):
    return torch.load(d/'checkpoint.pt',map_location='cpu',weights_only=True)
def diff(a,b,layers=('encoder','base','delta')):
    m=[int(torch.count_nonzero(v!=b[k][n])) for k in layers for n,v in a[k].items() if n in b[k]]
    return sum(m)
def hgb_ranks(e,y,s):
    out=[]
    for r in np.unique(e[:,2]):
        ok=e[:,2]==r
        z=np.argsort(e[ok,0],kind='stable')
        heads=e[ok,0][z]
        yy=y[ok][z]
        ss=s[ok][z]
        ix=np.r_[0,1+np.flatnonzero(heads[1:]!=heads[:-1]),len(z)]
        for i,j in zip(ix,ix[1:]):
            order=np.argsort(-ss[i:j])
            out.append((int(np.flatnonzero(yy[i:j][order]==1)[0]+1),tuple(order)))
    return out
def changes(a,b):
    assert len(a)==len(b)
    return sum(x[0]!=y[0] for x,y in zip(a,b)),sum(x[1]!=y[1] for x,y in zip(a,b))
def load_npz(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)
def run(g):
    ds=Dataset(options.lp_root,g)
    assert ds.source_hash==manifest['data'][g]['sha256']
    ad=out/g/'_data'
    cand=load_npz(ad/'candidates.npz')
    z=load_npz(ad/'node_features.npz')
    graph=cand['graph']
    assert np.array_equal(split_edges(ds,args.split_seed,args.limit)[0],graph)
    assert np.array_equal(z['types'],ds.types)
    ds.attrs,ds.attr_mask=z['attached'],z['attached_mask']
    prep=dict(graph=graph,semantic=z['semantic'],semantic_mask=z['semantic_mask'])
    y=cand['test_labels'];e=cand['test_edges']
    pair=np.load(ad/'test_pair.npy')
    standard=load_npz(ad/'train_bank.npz')
    mean,scale=standard['mean'],standard['scale']
    norm=np.clip((pair-mean)/scale,-10.,10.)
    contrast=norm[:,[5,7,9]]-norm[:,[2,3,4]]
    inputs=dict(edges=e,labels=y,pair=pair,width=int(cand['width']))
    active=(np.where(np.any(contrast!=0,axis=0))[0]+1).tolist()
    print(g,'node counts',len(ds.types),'node fields',ds.attrs.shape[1],'active',active,flush=True)
    nr=len(ds.targets)
    for seed in args.seeds:
        loc=out/g/f'seed_{seed}'
        full=ck(loc/'full')
        pooled=ck(loc/'pooled')
        def build(c,old,kind='hhin'):
            encoder=make_encoder(ds,prep,args,kind).eval()
            base=BaseReadout(args.dim,nr).eval()
            if c=='neural':
                head=LayerReadout(args.dim,nr,encoder.names,args.rank,'diag',seed+5000).eval()
            else:
                head=HybridReadout(args.dim,nr,encoder.names,args.rank,seed+5000,mean,scale,pooled=(c=='pooled')).eval()
            restore(encoder,base,head,old)
            return encoder,base,head
        def score(model,states=None):
            return evaluate(*model,inputs,ds,args,states=states)[1]
        def archived(c):
            ar=load_npz(loc/c/'predictions.npz')
            assert np.array_equal(ar['edges'],e) and np.array_equal(ar['labels'],y)
            return ar['scores']
        model=build('full',full)
        states=model[0]()
        on=score(model,states)
        old=archived('full')
        oldpooled=archived('pooled')
        coeff=model[-1].pair_head.hierarchy.weight
        eta=coeff.cpu().numpy().copy()
        coeff.zero_()
        off=score(model,states)
        formula=np.sum(contrast*eta[e[:,2]],axis=1)
        assert np.max(np.abs(on-off-formula))<1e-4
        changed=int(np.count_nonzero(on!=off))
        mask=changes(hgb_ranks(e,y,on),hgb_ranks(e,y,off))
        cp=score(build('pooled',pooled))
        rold=hgb_ranks(e,y,old)
        co=changes(rold,hgb_ranks(e,y,oldpooled))
        maxerr=max(float(np.max(np.abs(on-old))),float(np.max(np.abs(cp-oldpooled))))
        assert maxerr<0.001,(g,seed,maxerr)
        rec=dict(graph=g,seed=seed,main_types='|'.join(str(k) for k in sorted(ds.main_types)),
          num_node_types=len(ds.type_nodes),attached_features=ds.attrs.shape[1],
          active_contrasts='|'.join(map(str,active)) or 'none',
          candidates=len(on),queries=len(rold),selected_epoch=full['epoch'],
          eta_max=float(np.max(np.abs(eta))),max_term=float(np.max(np.abs(formula))),
          toggle_score_differences=changed,toggle_first_rank_differences=mask[0],
          toggle_order_differences=mask[1],archived_different_scores=int(np.sum(old!=oldpooled)),
          archived_first_rank_differences=co[0],archived_order_differences=co[1],
          archived_changed_common_parameters=diff(pooled,full),cpu_vs_saved_max_abs_error=maxerr)
        results.append(rec)
        print('seed',seed,'toggle scores/ranks',changed,mask,'saved ranks',co,'max err',maxerr,flush=True)
        if g=='amazon':
            assert model[0].auxiliary_layer is None and not np.any(contrast)
            # Replace only the flag controlling separate propagation, retaining *all* weights.
            flat_with_full_weights=score(build('full',full,'flat'))
            # Remove the hierarchy parameters from the state and use the actual Pooled readout.
            pruned={**full,'delta':{k:v for k,v in full['delta'].items() if k!='pair_head.hierarchy.weight'}}
            pooled_with_full_weights=score(build('pooled',pruned))
            flat=ck(loc/'flat')
            wflat=ck(loc/'_warm_flat_lr_0.002')
            whhin=ck(loc/'_warm_hhin_lr_0.002')
            cross=dict(seed=seed,test_pairs=len(on),flat_same_weights_different_scores=int(np.sum(on!=flat_with_full_weights)),
                       pooled_same_weights_different_scores=int(np.sum(on!=pooled_with_full_weights)),
                       full_warm_epoch=whhin['epoch'],flat_warm_epoch=wflat['epoch'],
                       different_warm_parameters=diff(whhin,wflat,('encoder','base')),
                       full_fine_epoch=full['epoch'],flat_fine_epoch=flat['epoch'],
                       full_flat_different_parameters=diff(full,flat),
                       saved_flat_full_different_scores=int(np.sum(old!=archived('flat'))))
            amazon.append(cross)
        if g=='PubMed' and seed==42:
            cn=score(build('neural',ck(loc/'neural')))
            warm=ck(loc/'_warm_hhin_lr_0.002')
            for c,s in [('neural',cn),('pooled',cp),('full',on)]:
                cp0=ck(loc/c)
                special.append(dict(variant=c,fine_epoch=cp0['epoch'],warm_epoch=warm['epoch'],
                    weights_different_from_warm=diff(cp0,warm,('encoder','base')),
                    cpu_scores_different_from_full=int(np.sum(s!=on)),
                    cpu_max_abs_diff_from_full=float(np.max(np.abs(s-on))),
                    validation_auc=cp0['objective'],best_later_auc=max(float(x['val_auc']) for x in readcsv(loc/c/'history.csv'))))
        save('fixed_weight_replay.csv',results)
results=[];amazon=[];special=[]
with torch.no_grad():
    for g in ['amazon','LastFM','PubMed']:
        run(g)
        if g=='amazon':save('amazon_equivalence.csv',amazon)
save('pubmed_checkpoint.csv',special)
print('done')

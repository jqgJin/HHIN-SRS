"""Descriptive post-fit analysis. Does not fit a model, read scores or select features."""
import csv
import hashlib
from indexing import walk_rows
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from collections import defaultdict
import numpy as np
from scipy.special import entr, rel_entr

BUNDLE = Path(__file__).resolve().parents[1]
HERE = BUNDLE / 'outputs' / 'diagnostics'
CODE = BUNDLE / 'training'
STATS = ['two_step','three_step','resource_allocation']

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def write(name, rows):
    with (HERE/name).open('w', encoding='utf-8', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def diagnostic(full, main):
    # Rows are candidate occurrences. Columns encode stays and leaves.
    assert np.all(main >= 0) and np.all(main <= full + 1e-9)
    w = np.column_stack((main, np.maximum(full-main,0.)))
    total = w.sum()
    if not total:
        return 0.,0.,0.,0.,0.
    joint = w/total
    pr = joint.sum(axis=0)
    pt = joint.sum(axis=1)
    information = rel_entr(joint, pt[:,None]*pr[None,:]).sum()/np.log(2)
    # Verify independently from the Shannon entropy decomposition.
    nz = pt > 0
    conditional = joint[nz,:]/pt[nz,None]
    check = (entr(pr).sum() - pt[nz] @ entr(conditional).sum(axis=1))/np.log(2)
    assert abs(check-information) < 2e-11 and -1e-11 < information < 1+1e-11
    if not np.any(main) or np.array_equal(full,main):
        information = 0.
    discrepancy = np.abs(main - pr[0]*full).sum()/total
    assert discrepancy <= np.sqrt(np.log(2)*max(0.,information)/2) + 1e-10
    return total, pr[0], max(0.,information), abs(check-information), discrepancy

def record(rows, label, h, r, true_tail, mat):
    for j,stat in enumerate(STATS):
        total, frac, bits, error, discrepancy = diagnostic(mat[:,2+j],mat[:,5+2*j])
        rows.append(dict(dataset=label,head=int(h),relation=int(r),target=true_tail,
                         statistic=stat,candidates=len(mat),total_mass=total,
                         main_share=frac if total else '',bits=bits,roundoff=error,relative_error=discrepancy))

def hgb(rows,lp_root,archive):
    src = CODE/'01_LP_HGB'
    data = load('lpdata',src/'data.py')
    config = json.loads((src/'manifest.json').read_text(encoding='utf-8'))
    for name, expected in [('amazon',6675),('LastFM',1878),('PubMed',3048)]:
        print(name,flush=True)
        ds=data.Dataset(lp_root,name)
        assert ds.source_hash==config['data'][name]['sha256']
        graph,valid,test,_=data.split_edges(ds,config['config']['split_seed'])
        bank=data.hgb_candidates(ds,test,np.concatenate((ds.train,ds.test)),config['config']['candidate_seed'])
        edges=bank['edges']
        source=archive/name/'_data'
        if source.exists():
            with np.load(source/'candidates.npz',allow_pickle=False) as z:
                assert np.array_equal(graph,z['graph'])
                assert np.array_equal(edges,z['test_edges'])
                assert np.array_equal(bank['labels'],z['test_labels'])
        builder=data.PairFeatures(ds,graph)
        a,m=builder.all.astype(float),builder.main.astype(float)
        assert np.isin(ds.types[edges[:,:2]],list(ds.main_types)).all()
        by_query=defaultdict(list)
        for i,(h,t,r) in enumerate(edges):
            by_query[(h,r)].append(i)
        assert len(by_query)==expected
        feat=np.empty((len(edges),11),dtype=float)
        for (h,r),idx in by_query.items():
            # Reuse the exact pre-log KG bridge implementation for the same three LP statistics.
            mat=bridge.raw_features(a,m,np.array([h]),edges[idx,1])[0]
            feat[idx]=mat
            record(rows,name,h,ds.targets[r],'',mat)
        if source.exists():
            saved=np.load(source/'test_pair.npy',allow_pickle=False)
            err=np.abs(saved-np.log1p(feat))
            print('archive max log-feature error',err.max(),flush=True)
            assert np.allclose(saved,np.log1p(feat),rtol=2e-6,atol=2e-7)
        print('verified',name,len(edges),len(by_query),flush=True)

def hetionet(rows,kg_root,work):
    # Hash the complete sorted test split, independent of the order in the archive.
    expected = {
        'primary': '7c53cca3f1ebd32d71fcf87f1aa671330330e8f122e5c0a7ed6b5aef07c0d32d',
        'resampled': '252ac3ffc55c2b8b88cf8b5c28868f9600da671625bd1b41ea8ad5dad4a3fc52',
    }
    for partition,subdir in [('primary','03_Hetionet_SRS_A'),('resampled','04_Hetionet_SRS_B')]:
        print(partition,flush=True)
        src=CODE/subdir
        config=json.loads((src/'experiment.json').read_text(encoding='utf-8'))
        adapter=load('data',src/'data.py')
        br=load('kgbridge',src/'bridge.py')
        assert adapter.digest_file(src/'bridge.py')==config['code']['bridge.py']
        g=adapter.prepare(kg_root,work/partition,'hetionet',config['neighbors'],config['split_seed'])
        assert (g.n,len(g.context),len(g.train),len(g.valid),len(g.test),len(g.tails))==(45158,2249052,529,113,113,136)
        tests = sorted(tuple(map(int, row)) for row in g.test)
        assert hashlib.sha256(json.dumps(tests).encode()).hexdigest() == expected[partition]
        a,m=br.adjacency(g)
        known=defaultdict(set)
        for h,r,t in g.target_all:
            known[h,r].add(t)
        for h,r,t in g.test:
            tails=np.array([v for v in g.tails if v==t or v not in known[h,r]])
            assert t in tails and len(tails)==len(g.tails)-len(known[h,r])+1
            mat=br.raw_features(a,m,np.array([h]),tails)[0]
            record(rows,partition,h,r,int(t),mat)
        print('verified',partition,len(g.test),flush=True)

def summarize(rows):
    summary=[]
    for graph in dict.fromkeys(x['dataset'] for x in rows):
        for stat in STATS:
            sub=[x for x in rows if x['dataset']==graph and x['statistic']==stat]
            bits=np.array([x['bits'] for x in sub])
            support=sum(x['total_mass']>0 for x in sub)
            summary.append(dict(dataset=graph,statistic=stat,queries=len(sub),positive_mass=support,
                                mean_bits=float(bits.mean()),median_bits=float(np.median(bits)),
                                mean_relative_error=float(np.mean([x['relative_error'] for x in sub])),
                                upper_bound=float(np.sqrt(np.log(2)*bits.mean()/2)),
                                max_error=max(x['roundoff'] for x in sub)))
    write('summary_bits.csv',summary)
    for x in summary:
        print(x['dataset'],x['statistic'],x['positive_mass'],x['queries'],'%.8f'%x['mean_bits'])

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lp-root',type=Path,default=BUNDLE/'input'/'lp')
    parser.add_argument('--kg-root',type=Path,default=BUNDLE/'input'/'kg')
    parser.add_argument('--archive',type=Path,default=BUNDLE/'runs'/'lp')
    parser.add_argument('--out', type=Path, default=HERE)
    args=parser.parse_args()
    HERE = args.out
    HERE.mkdir(parents=True,exist_ok=True)
    if not __debug__:
        parser.error('Re-run without -O to enable scientific checks.')
    assert diagnostic(np.ones(2),np.array([1.,0.]))[2]==1.
    assert abs(diagnostic(np.array([2.,4.]),np.array([1.,2.]))[2])<1e-12
    assert diagnostic(np.zeros(2),np.zeros(2))[2]==0.
    src=CODE/'03_Hetionet_SRS_A'
    load('data',src/'data.py')
    bridge=load('kgbridge',src/'bridge.py')
    rows=[]
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        hetionet(rows,args.kg_root,Path(folder))
    hgb(rows,args.lp_root,args.archive)
    write('walks.csv',list(walk_rows(rows)))
    summarize(rows)

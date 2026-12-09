"""Independent audit: count raw reviewer labels in every exported selection."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from uncertainty_analysis.common import save_json,sha256
from uncertainty_analysis.consensus_solver import agreement
from uncertainty_analysis.pilot.analyze import NAMES

HERE=Path(__file__).resolve().parent

def rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--results',type=Path,default=HERE/'results')
    out=parser.parse_args().results;raw=rows(out/'reviewer_labels.csv');manual={r['image_file']:r['hazard_label'] for r in raw}
    assert len(raw)==len(manual)==399
    totals={s:dict(total=sum(r['stretch']==s for r in raw),eligible=sum(r['stretch']==s and r['hazard_label']!='' for r in raw),
        hazards=sum(r['stretch']==s and r['hazard_label'] in '1234' and r['hazard_label']!='' for r in raw)) for s in 'ABCD'}
    assert totals=={'A':{'total':94,'eligible':94,'hazards':3},'B':{'total':96,'eligible':96,'hazards':4},
        'C':{'total':107,'eligible':107,'hazards':16},'D':{'total':102,'eligible':95,'hazards':33}}
    metrics=rows(out/'metrics_by_stretch.csv');lookup={(r['stretch'],r['method']):r for r in metrics}
    assert len(lookup)==36;checks=0
    for s in 'ABCD':
        base_ids=None
        for method in NAMES:
            full=rows(out/s/(method+'.csv'));top=rows(out/s/(method+'_top12.csv'))
            assert len(full)==totals[s]['eligible'] and len(top)==12 and top==full[:12]
            assert len({r['image_id'] for r in full})==len(full)
            assert {r['review_file'] for r in full}=={key for key,value in manual.items() if key.startswith(s+'/') and value!=''}
            count=0
            for r in full:
                code=manual[r['review_file']];assert code!=''
                truth=int(code in {'1','2','3','4'});assert truth==int(r['hazard_label'])
                if int(r['rank'])<=12:count+=truth
            metric=lookup[s,method];assert count==int(metric['hits']) and abs(count/12-float(metric['precision']))<1e-14
            if method=='original':base_ids=[r['image_id'] for r in full]
            if method=='presented':assert [int(r['image_number']) for r in full]==sorted(int(r['image_number']) for r in full)
            if method=='natural':assert [int(r['natural_order']) for r in full]==sorted(int(r['natural_order']) for r in full)
            checks+=1
        with np.load(out/s/'pairwise.npz',allow_pickle=False) as z:
            ids=z['image_ids'];w=z['wins'];t=z['ties'];assert np.all(w+w.T+t==128)
            index={sid:i for i,sid in enumerate(ids)}
            order=np.array([index[r['image_id']] for r in rows(out/s/'consensus.csv')])
            cert=json.loads((out/s/'solver_certificate.json').read_text())
            assert agreement(w,order)==cert['agreement'] and cert['optimal'] and cert['absolute_gap']==0
        for method in NAMES:
            r=lookup[s,method];new={x['image_id'] for x in rows(out/s/(method+'_top12.csv'))}
            assert len(new&set(base_ids[:12]))==int(r['top12_overlap_original'])
    for r in rows(out/'metrics_aggregate.csv'):
        stretches=r['group'].replace('_','');hit=sum(int(lookup[s,r['method']]['hits']) for s in stretches)
        assert hit==int(r['hits']) and abs(hit/(12*len(stretches))-float(r['precision']))<1e-14
    prov=json.loads((out/'analysis_provenance.json').read_text())
    assert sha256(out/'reviewer_labels.csv')==prov['labels_sha256']
    assert prov['frozen_lambda']==0 and not prov['methods_tuned_on_pilot'] and not prov['reference_reselected_on_pilot']
    receipt=dict(status='passed',cohorts=totals,rankings_audited=checks,original_label_file_sha256=sha256(out/'reviewer_labels.csv'),
        independent_label_counting=True,all_consensus_objectives_certified_optimal=True,
        metrics_sha256=sha256(out/'metrics_by_stretch.csv'),aggregate_sha256=sha256(out/'metrics_aggregate.csv'))
    save_json(out/'verification.json',receipt);print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()

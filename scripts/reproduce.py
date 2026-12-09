"""Recompute final-report tables from bundled per-image predictions (no images/API)."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[1]
GROUPS=json.loads((ROOT/'data/metadata/label_schema.json').read_text())['group_order']
def binary(y,p):
 y=np.asarray(y,int);p=np.asarray(p,int)
 tp=int(((y==1)&(p==1)).sum());tn=int(((y==0)&(p==0)).sum())
 fp=int(((y==0)&(p==1)).sum());fn=int(((y==1)&(p==0)).sum())
 recall=tp/(tp+fn) if tp+fn else 0.;specificity=tn/(tn+fp) if tn+fp else 0.
 precision=tp/(tp+fp) if tp+fp else 0.
 return dict(tp=tp,tn=tn,fp=fp,fn=fn,precision=precision,recall=recall,specificity=specificity,
             f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,balanced_accuracy=(recall+specificity)/2)
def hits(frame,k=46):
 assert len(frame)>=k and frame.sample_id.is_unique
 order=np.lexsort((frame.sample_id.astype(str),-frame.p_hazard.to_numpy(float)))
 return int(frame.hazard_label.to_numpy(int)[order[:k]].sum())
def auc(y,s):
 y=np.asarray(y,bool);n=int(y.sum());m=len(y)-n
 return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*m)) if n*m else None

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,default=ROOT/'outputs/report');ap.add_argument('--resamples',type=int,default=4000);ap.add_argument('--seed',type=int,default=20261209);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 summary=[];types=[];frames={}
 for model,folder in [('DINO','dino'),('VLM','vlm_test'),('CLIP','clip'),('SIFT','sift')]:
  for split in ['pitt-val','pitt-test']:
   name=f'{split}_deployment_predictions.csv' if model=='DINO' else f'{split}_predictions.csv'
   p=ROOT/'evidence'/folder/name
   if model=='VLM' and split=='pitt-val':p=ROOT/'evidence/vlm_validation/evidence_checklist_validation_predictions.csv'
   f=pd.read_csv(p); assert f.sample_id.is_unique
   row=dict(model=model,split=split,n=len(f),hazards=int(f.hazard_label.sum()),k=46,hits=hits(f));row['precision_at_46']=row['hits']/46
   if 'pred_hazard' in f:row['hazard_balanced_accuracy']=binary(f.hazard_label,f.pred_hazard)['balanced_accuracy']
   if all('pred_'+g in f for g in GROUPS):
    h=f[f.hazard_label==1];bs=[]
    for g in GROUPS:
     m=binary(h['group_'+g],h['pred_'+g]);bs.append(m['balanced_accuracy']);types.append(dict(model=model,split=split,group=g,support=int(h['group_'+g].sum()),**m))
    row['subtype_macro_balanced_accuracy']=float(np.mean(bs))
   summary.append(row);frames[model,split]=f
 pd.DataFrame(summary).to_csv(a.output/'model_comparison.csv',index=False)
 pd.DataFrame(types).to_csv(a.output/'per_type_metrics.csv',index=False)
 # Historical expected counts are regression checks, not input to the metric calculation.
 expected={'DINO':(34,26),'VLM':(24,30),'CLIP':(16,19),'SIFT':(25,23)}
 for m,(v,t) in expected.items():assert hits(frames[m,'pitt-val'])==v and hits(frames[m,'pitt-test'])==t
 # Paired image bootstrap: same sampled observations, re-ranked separately per model.
 f=frames['DINO','pitt-test'].sort_values('sample_id').reset_index(drop=True)
 v=frames['VLM','pitt-test'].set_index('sample_id').loc[f.sample_id]
 assert np.array_equal(f.hazard_label,v.hazard_label)
 y=f.hazard_label.to_numpy(int);ids=f.sample_id.to_numpy(str);rng=np.random.default_rng(a.seed)
 ensemble=pd.read_csv(ROOT/'uncertainty_analysis/results/point_2/pitt-test_mean.csv')
 score_col='probability_mean' if 'probability_mean' in ensemble else 'score'
 # Raw ensemble matrix avoids reliance on a derived score column.
 import sys
 sys.path.insert(0,str(ROOT))
 from uncertainty_analysis.common import Dataset
 data=Dataset(ROOT/'data/ensemble_predictions.zip');ss=data.load('pitt-test')
 means=pd.Series(ss.p.mean(1),index=ss.ids).loc[ids].to_numpy()
 scores={'DINO':f.p_hazard.to_numpy(),'VLM':v.p_hazard.to_numpy(),'ensemble_mean':means};draws={m:[] for m in scores}
 for _ in range(a.resamples):
  ix=rng.integers(0,len(y),len(y))
  for m,s in scores.items():draws[m].append(float(y[ix[np.lexsort((ids[ix],-s[ix]))[:46]]].mean()))
 ci={m:dict(low=float(np.quantile(d,.025)),high=float(np.quantile(d,.975))) for m,d in draws.items()}
 for m in ['VLM','ensemble_mean']:
  diff=np.array(draws[m])-draws['DINO'];ci[m+' minus DINO']=dict(low=float(np.quantile(diff,.025)),high=float(np.quantile(diff,.975)))
 (a.output/'bootstrap_intervals.json').write_text(json.dumps(dict(seed=a.seed,resamples=a.resamples,unit='image',k=46,intervals=ci),indent=2))
 diagnostics=[]
 for split in ['pitt-val','pitt-test']:
  s=data.load(split);sd=s.p.std(1,ddof=1);mean=s.p.mean(1);order=np.lexsort((s.ids,-mean));ix=order[:46]
  diagnostics.append(dict(split=split,sd_error_auc=auc((mean>=.5)!=s.y,sd),top46_sd_false_positive_auc=auc(s.y[ix]==0,sd[ix])))
 pd.DataFrame(diagnostics).to_csv(a.output/'disagreement_diagnostics.csv',index=False)
 pd.DataFrame([dict(sd=s,effect=d,clusters_per_arm=int(np.ceil(15.68*s*s/d**2))) for s in [2,2.5,3,4.5] for d in [.5,1,1.5,2]]).to_csv(a.output/'power_sensitivity.csv',index=False)
 print(pd.DataFrame(summary).to_string(index=False));print('Saved',a.output)
if __name__=='__main__':main()

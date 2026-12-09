"""Select the VLM prompt on validation P@46 and evaluate saved test predictions."""
import argparse,json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/baseline'))
import openai_hazard_validation_data3 as v
import openai_hazard_test_data3 as test
import openai_baseline_data3 as task

def load_predictions(path):
    rows=v.read_csv(path)
    assert len({r['sample_id'] for r in rows})==len(rows)
    for r in rows:
        for k in list(r):
            if k.startswith('p_'):r[k]=float(r[k])
    return rows

def evaluate(output):
    source=ROOT/'evidence';val=output/'vlm_validation';out=output/'vlm_test'
    val.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    metrics={};hashes={};cohort=None
    for name in ['original']+v.VARIANTS:
        path=source/'vlm_validation'/f'{name}_validation_predictions.csv'
        rows=load_predictions(path);labels={r['sample_id']:int(r['hazard_label']) for r in rows}
        assert len(rows)==382 and all(r['split']=='pitt-val' for r in rows)
        if cohort is None:cohort=labels
        else:assert labels==cohort
        hashes[name]=v.sha(path.read_bytes())
        m,grid,ranked=v.evaluate(rows);metrics[name]=m
        v.save_json(val/f'{name}_validation_metrics.json',m)
        v.save_csv(val/f'{name}_threshold_sweep.csv',grid,list(grid[0]))
    winner=v.select_candidate(metrics)
    comparison=[]
    for name,m in metrics.items():
        b=m['selected_binary'];k=str(v.RANKING_K)
        comparison.append(dict(candidate=name,n=m['n'],k=v.RANKING_K,hits_at46=m['ranking'][k]['hits'],
            precision_at46=m['ranking'][k]['precision'],threshold=b['threshold'],balanced_accuracy=b['balanced_accuracy'],
            recall=b['recall'],specificity=b['specificity'],roc_auc=m['roc_auc'],selected=int(name==winner)))
    v.save_csv(val/'validation_comparison.csv',comparison,list(comparison[0]))
    selected=dict(candidate=winner,hazard_threshold=metrics[winner]['selected_binary']['threshold'],metrics=metrics[winner],
        selection_split='pitt-val',primary_metric='hazard precision@46',primary_k=v.RANKING_K,test_used=False,
        subtype_model='unchanged original VLM outputs',
        note='Development/selection scores on validation; no independent test claim. Original remains selected if revisions do not improve the fixed objective.')
    schema=json.loads((ROOT/'data/metadata/label_schema.json').read_text())
    if winner!='original':selected.update(prompt=v.make_prompts(schema)[winner],output_schema=v.output_schema(winner),model=v.MODEL,reasoning_effort='low',image_detail='high')
    v.save_json(val/'selected_hazard_model.json',selected)
    v.save_json(val/'results.json',dict(selected=winner,comparison=comparison,metrics=metrics,test_used=False))
    v.save_json(val/'config.json',dict(primary_metric='hazard precision@46',primary_k=46,selection_split='pitt-val',
        ranking_tie_break='sample_id ascending',candidate_tie_break='hazard balanced accuracy, then original/route_focused/evidence_checklist',
        threshold_search='All distinct validation scores, 0, 1, nextafter(max,+inf); maximize balanced accuracy, then lowest threshold',
        model=v.MODEL,reasoning_effort='low',image_detail='high',prediction_sha256=hashes))
    v.save_json(val/'independent_verification.json',dict(passed=True,primary_k=46,validation_images=382,
        hits={n:m['ranking']['46']['hits'] for n,m in metrics.items()},selected=winner,test_used_for_selection=False))
    # Selection is complete before reading any test outcomes.
    assert winner=='evidence_checklist','Saved test scores correspond to evidence_checklist; another winner requires its own test inference.'
    rows=load_predictions(source/'vlm_test/pitt-test_predictions.csv');original=load_predictions(source/'vlm_original/pitt-test_predictions.csv')
    assert len(rows)==len(original)==380
    assert {r['sample_id']:r['hazard_label'] for r in rows}=={r['sample_id']:r['hazard_label'] for r in original}
    original_selection=json.loads((source/'vlm_original/selection.json').read_text())
    tm,classified=test.evaluate_fixed(rows,selected,original_selection)
    om=task.evaluate(original,original_selection['hazard_threshold'],original_selection['group_thresholds'])
    assert tm['groups_on_all_true_hazards']==om['groups_on_all_true_hazards']
    for name,m in [('pitt-test_metrics.json',tm),('original_test_metrics.json',om)]:v.save_json(out/name,m)
    v.save_json(out/'selected_hazard_model.json',selected)
    comparison=[]
    for name,m in [('original',om),('revised_hazard',tm)]:
        comparison.append(dict(method=name,images=380,hazard_threshold=m['hazard_threshold'],k=46,hazard_top46_hits=m['hazard']['topk_hits'],
            hazard_precision_at46=m['hazard']['precision_at_k'],hazard_balanced_accuracy=m['hazard']['balanced_accuracy'],
            hazard_recall=m['hazard']['recall'],hazard_precision=m['hazard']['precision'],subtype_balanced_accuracy=m['groups_on_all_true_hazards']['balanced_accuracy']))
    v.save_csv(out/'test_comparison.csv',comparison,list(comparison[0]))
    v.save_json(out/'results.json',dict(comparison=comparison,test_metrics=tm,test_used_for_selection=False,subtype_unchanged=True))
    v.save_json(out/'config.json',dict(primary_k=46,primary_metric='hazard precision@46',hazard_threshold=selected['hazard_threshold'],
        group_thresholds=original_selection['group_thresholds'],model=v.MODEL,reasoning_effort='low',image_detail='high',
        selected_config_sha256=v.sha((val/'selected_hazard_model.json').read_bytes()),
        prediction_csv_sha256=v.sha((source/'vlm_test/pitt-test_predictions.csv').read_bytes()),test_used_for_selection=False))
    v.save_json(out/'final_verification.json',dict(passed=True,test_images=380,primary_k=46,
        selected_config_sha256=v.sha((val/'selected_hazard_model.json').read_bytes()),
        top46_hits=tm['hazard']['topk_hits'],subtype_probabilities_and_primary_decisions_unchanged=True,test_used_for_selection=False))
    print(json.dumps(dict(selected=winner,validation_hits=metrics[winner]['ranking']['46']['hits'],test_hits=tm['hazard']['topk_hits'],k=46),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'outputs/vlm');a=p.parse_args();evaluate(a.output)
if __name__=='__main__':main()

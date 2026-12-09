"""Guard the fixed review budget and the validation-only candidate decision."""
import sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/baseline'))
import openai_hazard_validation_data3 as v

def candidate(hits,ba):
    return {'ranking':{'46':{'hits':hits}},'selected_binary':{'balanced_accuracy':ba}}

def test_prompt_selection_uses_fixed_budget_and_binary_ba_tiebreak():
    m={'original':candidate(18,.9),'route_focused':candidate(22,.8),'evidence_checklist':candidate(24,.6)}
    assert v.select_candidate(m)=='evidence_checklist'
    m['route_focused']=candidate(24,.8)
    assert v.select_candidate(m)=='route_focused'
    m['original']=candidate(24,.8)
    assert v.select_candidate(m)=='original'

def test_evaluate_exports_only_46_for_different_cohort_sizes():
    for n in [60,380,382]:
        rows=[dict(sample_id=f'{i:04d}',p_hazard=(n-i)/n,hazard_label=i%2) for i in range(n)]
        metrics,_,_=v.evaluate(rows)
        assert set(metrics['ranking'])=={'46'}
        assert metrics['ranking']['46']['hits']==23
        assert metrics['ranking']['46']['precision']==.5
    with pytest.raises(ValueError):v.evaluate(rows[:45])

def test_saved_validation_candidates_recompute_to_same_winner():
    metrics={}
    for name in ['original']+v.VARIANTS:
        rows=v.read_csv(ROOT/'evidence/vlm_validation'/f'{name}_validation_predictions.csv')
        metrics[name]=v.evaluate(rows)[0]
    assert [metrics[n]['ranking']['46']['hits'] for n in ['original']+v.VARIANTS]==[18,22,24]
    assert v.select_candidate(metrics)=='evidence_checklist'

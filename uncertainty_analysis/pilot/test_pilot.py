import itertools
import numpy as np
import pandas as pd
import pytest
from uncertainty_analysis.pilot.analyze import join_labels,rankings,score
from uncertainty_analysis.consensus_solver import agreement


def fixture_frames():
    predictions=pd.DataFrame(dict(stretch=['B','B','D'],image_number=[2,1,1],
        image_id=['B-natural-first','B-natural-second','D-first'],review_file=['B/0002.png','B/0001.png','D/0001.png'],natural_order=[1,2,1]))
    labels=pd.DataFrame(dict(stretch=['D','B','B'],image_number=['1','1','2'],image_file=['D/0001.png','B/0001.png','0002.png'],
        hazard_label=['','4','0'],notes=['Bad image','','']))
    return predictions,labels


def test_join_uses_presentation_number_not_natural_order():
    predictions,labels=fixture_frames();got=join_labels(predictions,labels)
    assert got.image_id.tolist()==predictions.image_id.tolist()
    assert got.hazard_label.iloc[:2].tolist()==[0,1]
    assert got.eligible.tolist()==[True,True,False] and pd.isna(got.hazard_label.iloc[2])
    assert got.notes.iloc[2]=='Bad image'


@pytest.mark.parametrize('code',['1','2','3','4'])
def test_nonzero_subtype_codes_are_hazards(code):
    predictions,labels=fixture_frames();labels.loc[1,'hazard_label']=code
    assert join_labels(predictions,labels).hazard_label.iloc[1]==1


def test_reject_wrong_filename_and_duplicate_key():
    p,l=fixture_frames();bad=l.copy();bad.loc[1,'image_file']='0002.png'
    with pytest.raises(AssertionError,match='filename'):join_labels(p,bad)
    with pytest.raises(AssertionError,match='Duplicate'):join_labels(p,pd.concat([l,l.iloc[[0]]]))


def test_reject_unknown_label_and_missing_observation():
    p,l=fixture_frames();bad=l.copy();bad.loc[1,'hazard_label']='5'
    with pytest.raises(AssertionError,match='Unrecognized'):join_labels(p,bad)
    with pytest.raises(AssertionError,match='keys differ'):join_labels(p,l.iloc[:2])


def test_rankings_ties_optimum_and_metrics():
    p=np.array([[.9,.7,.8,.9],[.7,.9,.9,.6],[.7,.9,.9,.6],[.2,.3,.1,.2]])
    ids=np.array(['a','b','c','d'])
    orders,s,r,w,t,c=rankings(p,ids,[.9,.7,.6,.1],[2,1,4,3],[1,2,3,4],2,0,seconds=10)
    assert np.array_equal(orders['mean'],orders['adjusted'])
    assert np.all(w+w.T+t==4) and np.isclose(s['p_top_k'].sum(),2)
    assert np.array_equal(r[1],r[2]) and t[1,2]==4
    optimum=max(agreement(w,np.array(order)) for order in itertools.permutations(range(4)))
    assert c['optimal'] and c['agreement']==optimum
    observed=score([1,0,1,0],orders['original'],2)
    assert observed['hits']==1 and observed['precision']==.5 and observed['recall']==.5
    # Row permutation does not change the selected observation IDs, including score ties.
    perm=np.array([3,1,0,2]);other=rankings(p[perm],ids[perm],np.array([.9,.7,.6,.1])[perm],
        np.array([2,1,4,3])[perm],np.array([1,2,3,4])[perm],2,0,seconds=10)[0]
    for key in orders:assert ids[orders[key]].tolist()==ids[perm][other[key]].tolist()

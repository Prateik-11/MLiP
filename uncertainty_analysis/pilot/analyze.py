"""Apply frozen ranking methods to the manually labelled sidewalk pilot."""
from pathlib import Path
import argparse, json, shutil
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from uncertainty_analysis.common import order_scores, pairwise_counts, save_json, save_csv, sha256, setup_plot, save_figure, md_table
from uncertainty_analysis.point_3_rank_distributions import rank_distribution
from uncertainty_analysis.point_4_pairwise_consensus import plot_matrix
from uncertainty_analysis.consensus_solver import consensus

HERE=Path(__file__).resolve().parent
NAMES=dict(natural='Natural order',presented='Presented order',original='Original single head',mean='128-head mean',
           adjusted='Mean minus SD penalty (lambda=0)',lower_q05='5th probability quantile',
           expected_rank='Expected rank / Borda',top_k_frequency='Top-12 frequency',consensus='Pairwise / Kemeny consensus')
MODEL_METHODS=['original','mean','adjusted','lower_q05','expected_rank','top_k_frequency','consensus']


def join_labels(predictions,labels):
    """The reviewer number refers to the blinded presentation, not natural order."""
    p=predictions.copy();l=labels.copy()
    required={'stretch','image_number','image_file','hazard_label','notes'}
    assert required<=set(l.columns)
    for frame in [p,l]:
        frame['image_number']=pd.to_numeric(frame['image_number'],errors='raise').astype(int)
        assert not frame.duplicated(['stretch','image_number']).any(),'Duplicate review key'
    assert set(zip(p.stretch,p.image_number))==set(zip(l.stretch,l.image_number)),'Review labels/image keys differ'
    assert set(l.hazard_label.astype(str)) <= {'','0','1','2','3','4'},'Unrecognized reviewer label'
    l=l.rename(columns={'hazard_label':'reviewer_label','image_file':'label_image_file'})
    merged=p.merge(l,on=['stretch','image_number'],validate='one_to_one',sort=False)
    assert np.array_equal(merged.image_id,p.image_id),'Merge changed prediction order'
    assert all(r.review_file==(r.label_image_file if '/' in r.label_image_file else f'{r.stretch}/{r.label_image_file}')
               for r in merged.itertuples()),'Reviewer filename mismatch'
    merged['eligible']=merged.reviewer_label.ne('')
    merged['hazard_label']=merged.reviewer_label.map({'0':0,'1':1,'2':1,'3':1,'4':1}).astype('Int64')
    merged['exclusion_reason']=np.where(merged.eligible,'','Blank reviewer label; excluded by user instruction')
    return merged


def rankings(p,ids,original,natural,presented,k,lam,seconds=240):
    """Label-free: ranking functions receive no manual hazard labels."""
    p=np.asarray(p,dtype=np.float64);ids=np.asarray(ids,dtype=str)
    ranks,summary=rank_distribution(p,k)
    summary.update(probability_mean=p.mean(1),probability_sd=p.std(1,ddof=1),
                   probability_q05=np.quantile(p,.05,axis=1,method='linear'))
    summary['adjusted_score']=summary['probability_mean']-lam*summary['probability_sd']
    wins,ties=pairwise_counts(p)
    expected=1+(wins.T+.5*ties).sum(1)/p.shape[1]-.5
    assert np.allclose(expected,summary['expected_rank'])
    orders=dict(natural=order_scores(natural,ids,descending=False),presented=order_scores(presented,ids,descending=False),
                original=order_scores(original,ids),mean=order_scores(summary['probability_mean'],ids),
                adjusted=order_scores(summary['adjusted_score'],ids),lower_q05=order_scores(summary['probability_q05'],ids),
                expected_rank=order_scores(summary['expected_rank'],ids,descending=False),
                top_k_frequency=np.lexsort((ids,summary['expected_rank'],-summary['p_top_k'])))
    orders['consensus'],certificate=consensus(wins,ids,orders['expected_rank'],seconds)
    if lam==0:assert np.array_equal(orders['mean'],orders['adjusted'])
    assert all(set(o)==set(range(len(ids))) for o in orders.values())
    assert np.all(wins+wins.T+ties==p.shape[1])
    return orders,summary,ranks,wins,ties,certificate


def score(y,order,k):
    y=np.asarray(y,dtype=int);assert set(y)<={0,1} and len(y)>=k
    hits=int(y[order[:k]].sum());hazards=int(y.sum())
    return dict(k=k,n_images=len(y),hazards=hazards,hits=hits,precision=hits/k,
                recall=hits/hazards if hazards else None,prevalence=hazards/len(y))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=HERE/'results')
    parser.add_argument('--labels',type=Path,default=Path('data/pilot/review/mlip-pilot-labels.csv'))
    parser.add_argument('--k',type=int,default=12)
    parser.add_argument('--solver-seconds',type=float,default=240)
    args=parser.parse_args();out=args.results;assert args.k==12,'Primary pilot review budget is 12 per stretch.'
    selection_path=HERE.parent/'results/point_2/selection.json'
    reference_path=HERE.parent/'latex/combined_selection.json'
    selection=json.loads(selection_path.read_text());reference=json.loads(reference_path.read_text())
    lam=float(selection['lambda_value']);assert lam==0 and selection['k']==46
    assert reference['selected']=='original_single_head' and reference['test_used_for_selection'] is False
    infer=json.loads((out/'inference_metadata.json').read_text())
    assert json.loads((out/'inference_status.json').read_text())['status']=='complete'
    assert sha256(out/'raw_predictions.csv')==infer['prediction_csv_sha256']
    assert sha256(out/'raw_probabilities.npz')==infer['prediction_npz_sha256']
    assert selection['archive_sha256']==infer['ensemble_archive_sha256']
    predictions=pd.read_csv(out/'raw_predictions.csv',keep_default_na=False)
    labels=pd.read_csv(args.labels,dtype=str,keep_default_na=False)
    merged=join_labels(predictions,labels)
    with np.load(out/'raw_probabilities.npz',allow_pickle=False) as z:
        assert np.array_equal(z['image_ids'],merged.image_id.to_numpy(str))
        p=z['probabilities'].astype(np.float64);original=z['original_probabilities'].astype(np.float64)
    columns=[f'p_hazard_head_{i:03d}' for i in range(1,129)]
    assert np.allclose(merged[columns].to_numpy(float),p,atol=1e-15,rtol=1e-15)
    assert np.allclose(merged.p_original,original,atol=1e-15,rtol=1e-15)
    assert len(merged)==399 and merged.eligible.sum()==392
    merged['probability_mean']=p.mean(1);merged['probability_sd']=p.std(1,ddof=1)
    metadata_cols=[c for c in merged.columns if c not in columns]
    save_csv(out/'labels_joined.csv',merged[metadata_cols])
    save_csv(out/'excluded_labels.csv',merged.loc[~merged.eligible,metadata_cols])
    shutil.copy2(args.labels,out/'reviewer_labels.csv')
    shutil.copy2(selection_path,out/'frozen_lambda_selection.json')
    shutil.copy2(reference_path,out/'frozen_reference_selection.json')
    metrics=[];agreements=[];changes=[];cohorts=[];stability=[];all_top=[];curves=[]
    plt=setup_plot()
    for stretch in 'ABCD':
        mask=merged.eligible.to_numpy() & merged.stretch.eq(stretch).to_numpy()
        frame=merged.loc[mask,metadata_cols].reset_index(drop=True)
        ids=frame.image_id.to_numpy(str);y=frame.hazard_label.to_numpy(int);probs=p[mask]
        folder=out/stretch;folder.mkdir(exist_ok=True)
        print(f'{stretch}: {len(ids)} eligible images, computing fixed rankings',flush=True)
        orders,summary,ranks,wins,ties,certificate=rankings(probs,ids,original[mask],
            frame.natural_order.to_numpy(int),frame.presented_order.to_numpy(int),args.k,lam,args.solver_seconds)
        save_json(folder/'solver_certificate.json',certificate)
        for name,values in summary.items():frame[name]=values
        save_csv(folder/'observation_uncertainty.csv',frame)
        np.savez_compressed(folder/'ranks.npz',ranks=ranks,image_ids=ids,member_ids=np.arange(1,129))
        rankframe=pd.DataFrame(ranks,columns=[f'head_{i:03d}' for i in range(1,129)])
        rankframe.insert(0,'image_id',ids);save_csv(folder/'ranks.csv',rankframe)
        np.savez_compressed(folder/'pairwise.npz',wins=wins,ties=ties,image_ids=ids,
                            strict_probability=wins/128,tie_probability=ties/128)
        pd.DataFrame(wins/128,index=pd.Index(ids,name='row_image_id'),columns=ids).to_csv(folder/'pairwise_probability.csv')
        pd.DataFrame(ties/128,index=pd.Index(ids,name='row_image_id'),columns=ids).to_csv(folder/'pairwise_tie_probability.csv')
        base=set(orders['original'][:args.k])
        for method,order in orders.items():
            row=dict(stretch=stretch,method=method,method_name=NAMES[method],**score(y,order,args.k))
            selected=set(order[:args.k]);row['top12_overlap_original']=len(base&selected)
            row['top12_overlap_natural']=len(selected & set(orders['natural'][:args.k]))
            row['hits_delta_original']=row['hits']-int(y[orders['original'][:args.k]].sum())
            metrics.append(row)
            ranked=frame.iloc[order].copy();ranked.insert(0,'rank',np.arange(1,len(ids)+1));ranked.insert(0,'method',method)
            save_csv(folder/(method+'.csv'),ranked);save_csv(folder/(method+'_top12.csv'),ranked.head(args.k))
            all_top.append(ranked.head(args.k))
            for idx in sorted(selected-base):
                changes.append(dict(stretch=stretch,method=method,change='entered',image_id=ids[idx],review_file=frame.review_file.iloc[idx],hazard_label=int(y[idx])))
            for idx in sorted(base-selected):
                changes.append(dict(stretch=stretch,method=method,change='left',image_id=ids[idx],review_file=frame.review_file.iloc[idx],hazard_label=int(y[idx])))
            cumulative=y[order].cumsum()
            curves.extend(dict(stretch=stretch,method=method,k=i+1,hits=int(h),precision=float(h/(i+1))) for i,h in enumerate(cumulative))
        for i,method1 in enumerate(orders):
            for method2 in list(orders)[i+1:]:
                agreements.append(dict(stretch=stretch,method1=method1,method2=method2,
                    top12_overlap=len(set(orders[method1][:args.k])&set(orders[method2][:args.k])),
                    identical_full_order=bool(np.array_equal(orders[method1],orders[method2]))))
        stable=summary['p_top_k']>=.95
        stability.append(dict(stretch=stretch,median_rank_interval_width=float(np.median(summary['rank_interval_width'])),
            intervals_crossing_12=int(((summary['rank_q025']<=12)&(summary['rank_q975']>12)).sum()),
            stable_top12_images=int(stable.sum()),stable_top12_hazards=int(y[stable].sum()),
            optimal_consensus=certificate['optimal'],consensus_gap=certificate['absolute_gap']))
        cohorts.append(dict(stretch=stretch,total_images=int(merged.stretch.eq(stretch).sum()),eligible_images=len(frame),
            excluded_images=int((merged.stretch.eq(stretch)&~merged.eligible).sum()),hazards=int(y.sum()),nonhazards=int((1-y).sum()),
            prevalence=float(y.mean()),review_budget=args.k,review_fraction=args.k/len(y)))
        order=orders['consensus']
        save_csv(folder/'heatmap_index.csv',pd.DataFrame(dict(consensus_rank=np.arange(1,len(ids)+1),image_id=ids[order],review_file=frame.review_file.to_numpy()[order])))
        plot_matrix(folder,stretch,wins/128,order,args.k)
        order=orders['expected_rank'];x=np.arange(1,len(ids)+1)
        fig,ax=plt.subplots(figsize=(8,4.5))
        ax.fill_between(x,summary['rank_q025'][order],summary['rank_q975'][order],alpha=.3,label='2.5–97.5% midrank interval')
        ax.plot(x,summary['expected_rank'][order],label='Expected rank')
        ax.axhline(12,color='tab:red',ls='--',label='Review cutoff: 12')
        ax.set(xlabel='Position in expected-rank ordering',ylabel='Rank across heads',title=f'Stretch {stretch}')
        ax.invert_yaxis();ax.legend();save_figure(fig,folder/'rank_intervals');plt.close(fig)
        print(f'{stretch}: finished; Kemeny optimal={certificate["optimal"]}',flush=True)
    metric_frame=pd.DataFrame(metrics);save_csv(out/'metrics_by_stretch.csv',metric_frame)
    save_csv(out/'cohort.csv',pd.DataFrame(cohorts));save_csv(out/'rank_stability.csv',pd.DataFrame(stability))
    save_csv(out/'pairwise_method_agreement.csv',pd.DataFrame(agreements));save_csv(out/'top12_changes_from_original.csv',pd.DataFrame(changes))
    save_csv(out/'all_top12_selections.csv',pd.concat(all_top,ignore_index=True));save_csv(out/'precision_curves.csv',pd.DataFrame(curves))
    aggregate=[]
    for group,stretches in [('B_D','BD'),('A_C','AC'),('A_B_C_D','ABCD')]:
        for method in NAMES:
            sub=metric_frame.loc[metric_frame.stretch.isin(list(stretches)) & metric_frame.method.eq(method)]
            aggregate.append(dict(group=group,method=method,method_name=NAMES[method],reviewed_images=int(sub.k.sum()),
                hits=int(sub.hits.sum()),precision=float(sub.hits.sum()/sub.k.sum()),hazards=int(sub.hazards.sum()),
                recall=float(sub.hits.sum()/sub.hazards.sum()),eligible_images=int(sub.n_images.sum()),
                expected_uniform_random_precision=float(sub.prevalence.mean())))
    save_csv(out/'metrics_aggregate.csv',pd.DataFrame(aggregate))
    # The curves describe alternative budgets; they do not tune or select the ranking.
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey=True)
    for stretch,ax in zip('ABCD',axes.flat):
        for method in ['natural','original','mean','lower_q05','expected_rank','top_k_frequency','consensus']:
            c=[r for r in curves if r['stretch']==stretch and r['method']==method and r['k']<=46]
            ax.plot([r['k'] for r in c],[r['precision'] for r in c],label=NAMES[method],lw=1.2)
        ax.axvline(12,ls='--',color='gray');ax.set(title=f'Stretch {stretch}',xlabel='Images reviewed',ylabel='Hazard precision',ylim=(-.02,1.02))
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8)
    fig.subplots_adjust(bottom=.17,hspace=.3);save_figure(fig,out/'precision_curves');plt.close(fig)
    provenance=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),execution='server /data/repo/MLiP',
        labels_source=str(args.labels),labels_sha256=sha256(args.labels),label_mapping={'0':0,'1':1,'2':1,'3':1,'4':1},
        blank_label_rule='Exclude from every method before within-stretch ranking; no imputation.',
        label_mapping_confirmed_by_user=True,review_budget_per_stretch=12,
        review_budget_rationale='Original field pilot used 12 reviews per stretch; held-out report used 46 of approximately 380.',
        frozen_lambda=lam,lambda_selection_source=str(selection_path),lambda_selection_sha256=sha256(selection_path),
        frozen_reference=reference['selected'],reference_selection_source=str(reference_path),reference_selection_sha256=sha256(reference_path),
        methods_tuned_on_pilot=False,reference_reselected_on_pilot=False,lower_quantile=.05,sd_ddof=1,
        exact_tie_rules='Scores: image_id. Top-k frequency: expected rank then image_id. Rank statistics: midranks and fractional top-k membership.',
        join_rule='stretch + reviewer image_number; filename verified against historic review_mapping.csv. Never natural_order.',
        primary_group='B_D; A_C and all-four are retrospective secondary comparisons',
        analysis_input_sha256=sha256(out/'raw_predictions.csv'),script_sha256=sha256(Path(__file__)),
        shared_module_sha256={p.name:sha256(p) for p in HERE.parent.glob('*.py')})
    save_json(out/'analysis_provenance.json',provenance)
    print(metric_frame[['stretch','method','hits','precision']].to_string(index=False),flush=True)
    print('ANALYSIS_COMPLETE',flush=True)


if __name__=='__main__':main()

from pathlib import Path
import zipfile, json, csv, io, hashlib, collections, math
from decimal import Decimal
print("SCRATCH_METRICS_BEGIN",flush=True)
p=Path("/data/repo/MLiP/20261031T022348Z-c27d49-20261031T033654Z-1-001.zip")
root="20261031T022348Z-c27d49/"
def parse_csv(data): return list(csv.DictReader(io.StringIO(data.decode())))
with zipfile.ZipFile(p) as z:
    pred_bytes=z.read(root+"val_predictions.csv")
    rows=parse_csv(pred_bytes)
    config=json.loads(z.read(root+"run_config.json"))
    stored=parse_csv(z.read(root+"pipeline_threshold_sweep.csv"))
    model_paths=[n for n in z.namelist() if n.startswith(root+"regnet_") and n.endswith("/val_predictions.csv")]
    for name in model_paths:
        model_rows=parse_csv(z.read(name))
        assert [r["image_path"] for r in model_rows]==[r["image_path"] for r in rows]
        column="p_problem" if "_hazard_" in name else "p_obstacle_given_problem"
        assert all(math.isclose(float(a[column]), float(b["p_positive"]),abs_tol=1e-14) for a,b in zip(rows, model_rows))
assert len(rows)==382 and len({r["image_path"] for r in rows})==382
assert {r["split"] for r in rows}=={"pitt-val"}
for r in rows:
    for col in ("p_problem","p_obstacle_given_problem"):
        assert Decimal(0)<=Decimal(r[col])<=Decimal(1)
hazards={"Obstacle","SurfaceProblem"}
ranked=sorted(enumerate(rows), key=lambda ir: (-Decimal(ir[1]["p_problem"]),ir[0]))
top=[r for _,r in ranked[:46]]
true_haz=[r for r in rows if r["class"] in hazards]
top_haz=[r for r in top if r["class"] in hazards]
thresholds=[Decimal("0.3"),Decimal("0.5"),Decimal("0.7")]
def subtype_metric(subset,t):
    counts={cl:sum(r["class"]==cl for r in subset) for cl in ("Obstacle","SurfaceProblem")}
    correct={cl:sum(r["class"]==cl and ((Decimal(r["p_obstacle_given_problem"])>=t)==(cl=="Obstacle")) for r in subset) for cl in counts}
    recalls={cl:correct[cl]/counts[cl] if counts[cl] else None for cl in counts}
    ba=sum(recalls.values())/2 if all(v is not None for v in recalls.values()) else None
    return dict(balanced_accuracy=ba,support=counts,correct=correct,recalls=recalls)
result=dict(source_archive=str(p),prediction_member=root+"val_predictions.csv",
    prediction_sha256=hashlib.sha256(pred_bytes).hexdigest(),split="pitt-val",n_images=len(rows),
    class_counts=dict(collections.Counter(r["class"] for r in rows)),hazard_classes=sorted(hazards),
    k=46,top_k_hazards=len(top_haz),hazard_precision_at_46=len(top_haz)/46,
    top_k_class_counts=dict(collections.Counter(r["class"] for r in top)),
    top_k_boundary_scores=[ranked[45][1]["p_problem"],ranked[46][1]["p_problem"]],
    tie_break="stable original prediction CSV order",threshold_rule="positive probability >= threshold",
    subtype_all_true_hazards=[],hazard_threshold_metrics=[],subtype_predicted_and_true_hazards=[],subtype_top46_true_hazards=[])
for t in thresholds:
    m=subtype_metric(true_haz,t)
    expected=[s for s in stored if Decimal(s["stage2_threshold"])==t]
    assert expected and all(math.isclose(m["balanced_accuracy"], float(s["s2_balanced_accuracy"]),abs_tol=1e-12) for s in expected)
    result["subtype_all_true_hazards"].append(dict(subtype_threshold=float(t),**m))
    result["subtype_top46_true_hazards"].append(dict(subtype_threshold=float(t),**subtype_metric(top_haz,t)))
    predicted=[r for r in rows if Decimal(r["p_problem"])>=t]
    tp=sum(r["class"] in hazards for r in predicted)
    tn=sum(r["class"] not in hazards and Decimal(r["p_problem"])<t for r in rows)
    ba=(tp/len(true_haz)+tn/(len(rows)-len(true_haz)))/2
    exp=[s for s in stored if Decimal(s["stage1_threshold"])==t]
    assert exp and all(math.isclose(ba,float(s["s1_balanced_accuracy"]),abs_tol=1e-12) for s in exp)
    result["hazard_threshold_metrics"].append(dict(hazard_threshold=float(t),predicted_hazards=len(predicted),true_positives=tp,false_positives=len(predicted)-tp,precision=tp/len(predicted) if predicted else None,recall=tp/len(true_haz),balanced_accuracy=ba))
    gated=[r for r in predicted if r["class"] in hazards]
    for t2 in thresholds:
        result["subtype_predicted_and_true_hazards"].append(dict(hazard_threshold=float(t),subtype_threshold=float(t2),**subtype_metric(gated,t2)))
print(json.dumps(result,indent=2))
print("SCRATCH_METRICS_END",flush=True)

"""Export original-head and 128-head probabilities for all four pilot stretches.

This command never reads the reviewer labels. It preserves the original review
mapping and verifies source/review pixels before sharing one frozen backbone
between the original and bootstrap heads.
"""
from pathlib import Path
import argparse, csv, hashlib, io, json, os, platform, sys, time, zipfile
from datetime import datetime, timezone
import numpy as np
from PIL import Image, ImageOps
from uncertainty_analysis.common import save_json, sha256

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = REPO/'notebooks/colab_results/ensemble/128_bootstrap.zip'
DEFAULT_ORIGINAL = REPO/'notebooks/colab_results/dino_sidewalk_data_3_runs_extracted/20261119T230431Z-1cd3eb/inference'


def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with Path(path).open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def pixel_hash(image):
    return hashlib.sha256(f'RGB:{image.width}x{image.height}:'.encode()+image.tobytes()).hexdigest()


def extract_bundle(archive, destination):
    destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        roots={name.split('/')[0] for name in z.namelist()};assert len(roots)==1
        root=next(iter(roots));inventory=json.loads(z.read(root+'/archive_manifest.json'))
        config=json.loads(z.read(root+'/config.json'))
        assert config['settings']['n_members']==128
        files=[]
        for name in z.namelist():
            relative=name.removeprefix(root+'/')
            if not relative.startswith('inference/') or name.endswith('/'):
                continue
            target=destination/relative.removeprefix('inference/')
            assert target.resolve().is_relative_to(destination.resolve())
            expected=inventory[relative]
            if not target.exists() or sha256(target)!=expected['sha256']:
                payload=z.read(name)
                assert len(payload)==expected['bytes'] and hashlib.sha256(payload).hexdigest()==expected['sha256']
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
            files.append(dict(relative=relative,sha256=expected['sha256'],bytes=expected['bytes']))
    return root,config,files


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=Path('data/sidewalk-pilot'))
    parser.add_argument('--archive',type=Path,default=DEFAULT_ARCHIVE)
    parser.add_argument('--original-bundle',type=Path,default=DEFAULT_ORIGINAL)
    parser.add_argument('--cache',type=Path,default=Path('outputs/pilot_cache'))
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'results')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True);args.cache.mkdir(parents=True,exist_ok=True)
    started=datetime.now(timezone.utc).isoformat()
    manifest=read_csv(args.data_root/'manifest.csv')
    mapping=read_csv(args.data_root/'results/review_mapping.csv')
    assert len(manifest)==len(mapping)==399
    map_by_id={r['image_id']:r for r in mapping}
    assert len(map_by_id)==399 and set(map_by_id)=={r['image_id'] for r in manifest}
    manifest.sort(key=lambda r:(r['stretch'],int(r['natural_order'])))
    assert {s:sum(r['stretch']==s for r in manifest) for s in 'ABCD'}==dict(A=94,B=96,C=107,D=102)
    records=[]
    for row in manifest:
        m=map_by_id[row['image_id']]
        assert m['stretch']==row['stretch'] and m['original_image_path']==row['image_path']
        assert m['source_file_sha256']==row['source_file_sha256']
        source=args.data_root/row['image_path'];review=args.data_root/'review_images'/m['review_file']
        assert sha256(source)==row['source_file_sha256'] and sha256(review)==m['review_file_sha256']
        with Image.open(source) as im:
            image=ImageOps.exif_transpose(im).convert('RGB');source_pixels=pixel_hash(image)
        with Image.open(review) as im:
            reviewed_pixels=pixel_hash(ImageOps.exif_transpose(im).convert('RGB'))
        assert source_pixels==reviewed_pixels==row['source_rgb_pixel_sha256']
        records.append(dict(stretch=row['stretch'],image_id=row['image_id'],image_number=int(m['image_number']),
            review_file=m['review_file'],image_path=row['image_path'],natural_order=int(row['natural_order']),
            presented_order=int(m['image_number']),historical_ordering=m['ordering_method'],station_id=row['station_id'],
            station_m=row['station_m'],side=row['side'],view_number=row['view_number'],source_image_id=row['source_image_id'],
            source_file_sha256=row['source_file_sha256'],source_rgb_pixel_sha256=source_pixels,
            review_file_sha256=m['review_file_sha256']))
    bundle=args.cache/'ensemble_bundle'
    run,config,bundle_files=extract_bundle(args.archive,bundle)
    original=args.original_bundle
    for name in ['backbone/model.safetensors','backbone/config.json']:
        assert sha256(original/name)==sha256(bundle/name),'Backbones differ: cannot share features.'
    orig_inventory=json.loads((original/'files_sha256.json').read_text())
    assert sha256(original/'best_hazard.pt')==orig_inventory['best_hazard.pt']
    settings=json.loads((bundle/'preprocessing.json').read_text())
    previous=json.loads((original/'preprocessing.json').read_text())
    for key in ['size','mode','mean','std','resize']:
        assert settings[key]==previous[key]
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    os.environ['OMP_NUM_THREADS']='8';os.environ.pop('HF_HUB_ENABLE_HF_TRANSFER',None)
    import torch,transformers
    from transformers import AutoModel
    torch.set_num_threads(8);torch.set_num_interop_threads(2)
    original_saved=torch.load(original/'best_hazard.pt',map_location='cpu',weights_only=True)
    ensemble=torch.load(bundle/'ensemble.pt',map_location='cpu',weights_only=True)
    selected=json.loads((original/'selection.json').read_text())
    assert original_saved['trial_id']==selected['hazard']['hazard_deployment_trial']
    assert ensemble['n_members']==128 and ensemble['task']=='hazard'
    ow=original_saved['state_dict']['weight'].float();ob=original_saved['state_dict']['bias'].float()
    ew=ensemble['weight'].float();eb=ensemble['bias'].float()
    assert ow.shape==(1,768) and ew.shape==(128,768) and ob.shape==(1,) and eb.shape==(128,)
    columns=ensemble['probability_columns'];assert columns==[f'p_hazard_head_{i:03d}' for i in range(1,129)]
    encoder=AutoModel.from_pretrained(bundle/'backbone',local_files_only=True).float().eval().requires_grad_(False)
    mean=torch.tensor(settings['mean']).view(1,3,1,1);std=torch.tensor(settings['std']).view(1,3,1,1)
    features=[];output=[];begin=time.perf_counter()
    with torch.inference_mode():
        for start in range(0,len(records),16):
            block=records[start:start+16];pixels=[]
            for row in block:
                with Image.open(args.data_root/row['image_path']) as im:
                    im=ImageOps.exif_transpose(im).convert('RGB').resize(tuple(settings['size']),Image.Resampling.BICUBIC)
                    pixels.append(np.array(im,copy=True))
            x=torch.from_numpy(np.stack(pixels)).permute(0,3,1,2).float()/255
            f=encoder(pixel_values=(x-mean)/std).last_hidden_state[:,0].float()
            op=torch.nn.functional.linear(f,ow,ob).sigmoid().numpy()[:,0]
            ep=(f@ew.T+eb).sigmoid().numpy()
            assert np.isfinite(op).all() and np.isfinite(ep).all()
            features.append(f.cpu())
            for i,row in enumerate(block):
                values=dict(row,p_original=float(op[i]))
                values.update({name:float(ep[i,j]) for j,name in enumerate(columns)})
                output.append(values)
            write_csv(args.output/'raw_predictions.csv',output)
            save_json(args.output/'inference_status.json',dict(status='running',completed=len(output),total=len(records)))
            print(f'INFERRED {len(output)}/{len(records)} in {time.perf_counter()-begin:.1f}s',flush=True)
    all_features=torch.cat(features)
    torch.save(dict(features=all_features,image_ids=[r['image_id'] for r in records],precision='float32'),args.cache/'pilot_features.pt')
    p=np.array([[r[c] for c in columns] for r in output],dtype=np.float32)
    np.savez_compressed(args.output/'raw_probabilities.npz',probabilities=p,
        original_probabilities=np.array([r['p_original'] for r in output],dtype=np.float32),
        image_ids=np.array([r['image_id'] for r in output]),member_ids=np.arange(1,129))
    # Check the historical B/D original-head predictions without changing them.
    historical=read_csv(args.data_root/'results/B_D_predictions_unsorted.csv')
    current={r['image_id']:r for r in output}
    differences=[abs(float(r['p_hazard'])-current[r['image_id']]['p_original']) for r in historical]
    assert len(differences)==198 and max(differences)<5e-5,('Original pilot predictions did not reproduce',max(differences))
    historical_orders={}
    for stretch in 'BD':
        old=sorted([r for r in historical if r['stretch']==stretch],key=lambda r:(-float(r['p_hazard']),r['image_id']))
        new=sorted([r for r in output if r['stretch']==stretch],key=lambda r:(-r['p_original'],r['image_id']))
        historical_orders[stretch]=dict(identical_full_order=[r['image_id'] for r in old]==[r['image_id'] for r in new],
                                        top12_overlap=len({r['image_id'] for r in old[:12]}&{r['image_id'] for r in new[:12]}))
    metadata=dict(started_at_utc=started,finished_at_utc=datetime.now(timezone.utc).isoformat(),
        counts={s:sum(r['stretch']==s for r in output) for s in 'ABCD'},images=399,members=128,
        data_root=str(args.data_root),manifest_sha256=sha256(args.data_root/'manifest.csv'),
        review_mapping_sha256=sha256(args.data_root/'results/review_mapping.csv'),
        source_and_review_image_hashes_verified=True,ensemble_archive=str(args.archive),ensemble_archive_sha256=sha256(args.archive),
        ensemble_run=run,ensemble_configuration=config,bundle_files=bundle_files,
        original_bundle=str(original),original_checkpoint_sha256=sha256(original/'best_hazard.pt'),
        original_trial=original_saved['trial_id'],shared_backbone_verified=True,preprocessing=settings,
        inference_device='cpu',inference_precision='float32',threads=8,batch_size=16,
        torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__,python=platform.python_version(),
        pilot_labels_read=False,retraining=False,selection_or_tuning_on_pilot=False,
        historical_original_max_absolute_difference=max(differences),historical_original_rank_checks=historical_orders,
        prediction_seconds=time.perf_counter()-begin,script_sha256=sha256(Path(__file__)),
        prediction_csv_sha256=sha256(args.output/'raw_predictions.csv'),
        prediction_npz_sha256=sha256(args.output/'raw_probabilities.npz'))
    save_json(args.output/'inference_metadata.json',metadata)
    save_json(args.output/'inference_status.json',dict(status='complete',completed=399,total=399))
    print('INFERENCE_COMPLETE',json.dumps(historical_orders),'max_original_difference',max(differences),flush=True)


if __name__=='__main__':
    main()

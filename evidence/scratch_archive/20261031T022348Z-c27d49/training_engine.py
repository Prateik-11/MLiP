"""Two independent image classifiers, random initialization, bounded GPU training."""
from pathlib import Path
from datetime import datetime, timezone
import contextlib
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

PROBLEMS = {'Obstacle', 'SurfaceProblem'}
ALLOWED_CLASSES = PROBLEMS | {'Crosswalk', 'CurbRamp', 'no_obstacles', 'no_obstacles_manual_collection'}
TASKS = ('hazard', 'subtype')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_text(value):
    return json.dumps(value, indent=2, allow_nan=False, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)) + '\n'


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        stream.write(text)
        stream.flush()
    os.replace(temporary, path)


def save_json(path, value):
    atomic_text(path, json_text(value))


def save_csv(path, frame):
    atomic_text(path, frame.to_csv(index=False))


def save_checkpoint(path, state):
    """Serialize locally, then publish a complete checkpoint to mounted Drive."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='sidewalk-checkpoint-') as temporary:
        local = Path(temporary) / path.name
        torch.save(state, local)
        remote_temporary = path.with_name('.' + path.name + '.tmp')
        shutil.copyfile(local, remote_temporary)
        os.replace(remote_temporary, path)


def checkpoint_load(path):
    # Only load checkpoints written by this experiment, never downloaded model weights.
    return torch.load(path, map_location='cpu', weights_only=False)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def make_model(architecture):
    constructors = {'regnet_y_400mf': models.regnet_y_400mf, 'resnet18': models.resnet18}
    if architecture not in constructors:
        raise ValueError(f'Unsupported architecture: {architecture}')
    model = constructors[architecture](weights=None, num_classes=2)
    assert all(parameter.requires_grad for parameter in model.parameters())
    return model


def task_frame(frame, task, training=False):
    if task not in TASKS:
        raise ValueError(f'Unknown task: {task}')
    frame = frame.copy()
    unknown = set(frame['class']) - ALLOWED_CLASSES
    if unknown:
        raise ValueError(f'Unknown dataset classes: {unknown}')
    frame['is_problem'] = frame['class'].isin(PROBLEMS)
    frame['is_obstacle'] = frame['class'].eq('Obstacle')
    if task == 'subtype' and training:
        frame = frame[frame.is_problem].copy()
    frame['target'] = (frame.is_problem if task == 'hazard' else frame.is_obstacle).astype('int64')
    return frame.reset_index(drop=True)


class ImageRows(Dataset):
    def __init__(self, frame, root):
        self.frame = frame.reset_index(drop=True)
        self.root = Path(root).resolve()

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = (self.root / row.image_path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f'Image path leaves dataset: {row.image_path}')
        with Image.open(path) as image:
            if image.size != (224, 224):
                raise ValueError(f'Expected stored 224x224 image, got {image.size}: {path}')
            array = np.array(image.convert('RGB'), dtype=np.uint8, copy=True)
        return torch.from_numpy(array).permute(2, 0, 1), int(row.target)


def prepare_batch(batch, device, training=False):
    """Light per-image augmentation on GPU; keep the entire annotated scene."""
    x = batch.to(device, non_blocking=True, memory_format=torch.channels_last).float().div_(255)
    if training:
        shape = (len(x), 1, 1, 1)
        flip = torch.rand(shape, device=device) < 0.5
        x = torch.where(flip, x.flip(-1), x)
        brightness = torch.empty(shape, device=device).uniform_(0.8, 1.2)
        contrast = torch.empty(shape, device=device).uniform_(0.8, 1.2)
        saturation = torch.empty(shape, device=device).uniform_(0.85, 1.15)
        x = x * brightness
        mean = x.mean((1, 2, 3), keepdim=True)
        x = (x - mean) * contrast + mean
        gray = x.mean(1, keepdim=True)
        x = ((x - gray) * saturation + gray).clamp_(0, 1)
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def autocast_context(device):
    # T4 supports FP16; do not request BF16 as the frozen-feature notebook did.
    return torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' else contextlib.nullcontext()


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    probabilities = []
    for batch, _ in loader:
        x = prepare_batch(batch, device)
        with autocast_context(device):
            logits = model(x)
        probabilities.append(logits.float().softmax(1)[:, 1].cpu().numpy())
    return np.concatenate(probabilities)


def task_metrics(frame, probability, task, k, threshold):
    if (len(frame) != len(probability) or not np.isfinite(probability).all()
            or np.any(probability < 0) or np.any(probability > 1) or k < 1):
        raise ValueError('Invalid probability vector')
    truth = frame['class'].isin(PROBLEMS).to_numpy()
    if task == 'hazard':
        target = truth
        selected = np.argsort(-probability, kind='stable')[:min(k, len(frame))]
        count = int(target[selected].sum())
        total = int(target.sum())
        metrics = {f'recall@{k}': count / total, f'precision@{k}': count / len(selected),
                   f'recall@{k}_cap': min(k, total) / total, 'hazards_in_top_k': count}
    else:
        target = frame.loc[truth, 'class'].eq('Obstacle').to_numpy()
        probability = probability[truth]
        metrics = {}
    predicted = probability >= threshold
    precision, recall, f1, support = precision_recall_fscore_support(
        target, predicted, labels=[False, True], zero_division=0)
    metrics.update(accuracy=float(accuracy_score(target, predicted)),
                   balanced_accuracy=float(balanced_accuracy_score(target, predicted)),
                   average_precision=float(average_precision_score(target, probability)),
                   macro_f1=float(f1.mean()), threshold=float(threshold), n_evaluated=len(target),
                   negative_recall=float(recall[0]), positive_recall=float(recall[1]),
                   negative_precision=float(precision[0]), positive_precision=float(precision[1]),
                   negative_support=int(support[0]), positive_support=int(support[1]))
    metrics['confusion'] = confusion_matrix(target, predicted, labels=[False, True]).tolist()
    return metrics


def selection_score(metrics, task, k):
    return (metrics[f'recall@{k}'] if task == 'hazard' else metrics['balanced_accuracy'],
            metrics['average_precision'])


def run_model(cfg, task, frames, data_root, run_root, plan, data_fingerprint, device,
              k=44, thresholds=(0.3, 0.5, 0.7), eval_split='pitt-val'):
    """One end-to-end CNN, at most cfg['budget_seconds'] per saved model run."""
    device = torch.device(device)
    identity = {'config': cfg, 'task': task, 'plan': plan, 'data_fingerprint': data_fingerprint,
                'k': k, 'thresholds': list(thresholds), 'eval_split': eval_split,
                'engine_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    identity_hash = hashlib.sha256(json_text(identity).encode()).hexdigest()
    directory = Path(run_root) / f"{cfg['architecture']}_{cfg['train']}_lr{cfg['lr']:g}_seed{cfg['seed']}_{task}_{identity_hash[:8]}"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'identity.json').exists():
        if json.loads((directory / 'identity.json').read_text()) != identity:
            # JSON roundtrips tuples as lists; compare the canonical form.
            assert (directory / 'identity.json').read_text() == json_text(identity), 'Resume configuration changed'
    else:
        save_json(directory / 'identity.json', identity)
    if (directory / 'summary.json').exists():
        summary = json.loads((directory / 'summary.json').read_text())
        if summary.get('status') == 'complete':
            print(f'Skipping completed {directory.name}', flush=True)
            return summary

    seed_everything(cfg['seed'])
    started = time.perf_counter()
    spent_before = 0.0
    step = 0
    examples_seen = 0
    best_score = (-1.0, -1.0)
    best_step = None
    phase_index = -1
    phase_step = 0
    history_path = directory / 'history.jsonl'
    history = [json.loads(line) for line in history_path.read_text().splitlines()] if history_path.exists() else []
    model = make_model(cfg['architecture']).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    rng = torch.Generator().manual_seed(cfg['seed'])
    if (directory / 'last.pt').exists():
        saved = checkpoint_load(directory / 'last.pt')
        assert saved['identity_hash'] == identity_hash, 'Checkpoint/config mismatch'
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        step, examples_seen = saved['step'], saved['examples_seen']
        spent_before = saved['elapsed_seconds']
        best_score, best_step = tuple(saved['best_score']), saved['best_step']
        phase_index, phase_step = saved['phase_index'], saved['phase_step']
        rng.set_state(saved['loader_rng'])
        restore_rng(saved['rng'])
        progress_path = directory / 'progress.json'
        if progress_path.exists():
            progress = json.loads(progress_path.read_text())
            if progress.get('checkpoint_step') == step:
                spent_before = max(spent_before, progress['elapsed_seconds'])
        # Keep only records represented by this checkpoint if a write was interrupted.
        history = [row for row in history if row['step'] <= step]
        atomic_text(history_path, ''.join(json.dumps(row) + '\n' for row in history))
        print(f'Resuming {task}: step {step}, {spent_before:.0f}s already spent', flush=True)

    def elapsed():
        return spent_before + time.perf_counter() - started

    budget = float(cfg['budget_seconds'])
    train_until = max(0.0, budget - cfg['finalize_reserve_seconds'])
    durations = np.array([float(fraction) for _, fraction in plan])
    assert np.all(durations > 0) and math.isclose(float(durations.sum()), 1.0)
    boundaries = np.cumsum(durations) * train_until
    val_frame = task_frame(frames[eval_split], task)
    val_loader = DataLoader(ImageRows(val_frame, data_root), batch_size=cfg['eval_batch_size'],
                            shuffle=False, num_workers=0, pin_memory=device.type == 'cuda')
    loader = iterator = None
    active_phase = None
    class_weights = None
    last_evaluation = elapsed()
    loss_window = []

    def checkpoint_and_evaluate(phase_name):
        nonlocal best_score, best_step, last_evaluation
        probability = predict(model, val_loader, device)
        metrics = task_metrics(val_frame, probability, task, k, 0.5)
        score = selection_score(metrics, task, k)
        if score > best_score:
            best_score, best_step = score, step
            save_checkpoint(directory / 'best.pt', {'identity_hash': identity_hash,
                'model': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                'config': cfg, 'task': task, 'step': step, 'metrics': metrics})
        row = {'utc': utc_now(), 'task': task, 'step': step, 'phase': phase_name,
               'elapsed_seconds': elapsed(), 'examples_seen': examples_seen,
               'train_loss': float(np.mean(loss_window)) if loss_window else None,
               'lr': optimizer.param_groups[0]['lr'], **metrics}
        history.append(row)
        atomic_text(history_path, ''.join(json.dumps(item) + '\n' for item in history))
        save_csv(directory / 'history.csv', pd.DataFrame([{k: v for k, v in r.items() if k != 'confusion'} for r in history]))
        save_checkpoint(directory / 'last.pt', {'identity_hash': identity_hash,
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
            'rng': rng_state(), 'loader_rng': rng.get_state(), 'step': step,
            'phase_index': phase_index, 'phase_step': phase_step, 'examples_seen': examples_seen,
            'elapsed_seconds': elapsed(), 'best_score': best_score, 'best_step': best_step})
        save_json(directory / 'progress.json', {'status': 'running', 'checkpoint_step': step,
                                               'elapsed_seconds': elapsed(), 'budget_seconds': budget,
                                               'best_step': best_step, 'utc': utc_now()})
        last_evaluation = elapsed()
        loss_window.clear()
        print(f"{task} | {phase_name} | step {step} | {elapsed():.0f}/{budget:.0f}s | "
              f"selection={score[0]:.4f} | val balanced={metrics['balanced_accuracy']:.4f}", flush=True)
        return probability

    try:
        while elapsed() < train_until and (cfg.get('max_steps') is None or step < cfg['max_steps']):
            desired_phase = min(int(np.searchsorted(boundaries, elapsed(), side='right')), len(plan) - 1)
            if active_phase != desired_phase:
                previous_phase = phase_index
                phase_index = desired_phase
                if active_phase is not None or previous_phase != desired_phase:
                    phase_step = 0
                if loader is not None:
                    del iterator, loader
                split = plan[phase_index][0]
                train_frame = task_frame(frames[split], task, training=True)
                counts = np.bincount(train_frame.target, minlength=2)
                if not np.all(counts > 0):
                    raise ValueError(f'{task}/{split} needs both classes: {counts}')
                class_weights = torch.tensor(len(train_frame) / (2 * counts), dtype=torch.float32, device=device)
                loader = DataLoader(ImageRows(train_frame, data_root), batch_size=cfg['batch_size'],
                                    shuffle=True, generator=rng, num_workers=cfg['num_workers'],
                                    pin_memory=device.type == 'cuda', drop_last=False,
                                    persistent_workers=cfg['num_workers'] > 0)
                iterator = iter(loader)
                active_phase = phase_index
                print(f'{task}: {split}, {len(train_frame)} images, class counts {counts.tolist()}', flush=True)
            try:
                batch, target = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch, target = next(iterator)
            # Recheck after disk loading; do not start another update past the deadline.
            if elapsed() >= train_until:
                break
            if len(target) < 2:
                continue
            phase_begin = 0.0 if phase_index == 0 else boundaries[phase_index - 1]
            fraction = min(1.0, max(0.0, (elapsed() - phase_begin) / (boundaries[phase_index] - phase_begin)))
            scale = cfg['pitt_lr_factor'] if plan[phase_index][0] == 'pitt-train' and len(plan) > 1 else 1.0
            lr = cfg['lr'] * scale * min(1.0, (phase_step + 1) / cfg['warmup_steps']) * (0.05 + 0.95 * (1 + math.cos(math.pi * fraction)) / 2)
            for group in optimizer.param_groups:
                group['lr'] = lr
            model.train()
            x = prepare_batch(batch, device, training=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device):
                loss = nn.functional.cross_entropy(model(x), target, weight=class_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss in {task}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            scaler.step(optimizer)
            scaler.update()
            # item() synchronizes CUDA, so wall-clock checks account for completed updates.
            loss_window.append(float(loss.item()))
            step += 1
            phase_step += 1
            examples_seen += len(target)
            if elapsed() - last_evaluation >= cfg['eval_seconds']:
                checkpoint_and_evaluate(plan[phase_index][0])
        checkpoint_and_evaluate(plan[max(phase_index, 0)][0])
        best = checkpoint_load(directory / 'best.pt')
        model.load_state_dict(best['model'])
        probability = predict(model, val_loader, device)
        final_metrics = task_metrics(val_frame, probability, task, k, 0.5)
        threshold_rows = [{key: value for key, value in task_metrics(val_frame, probability, task, k, threshold).items() if key != 'confusion'}
                          for threshold in thresholds]
        save_csv(directory / 'threshold_sweep.csv', pd.DataFrame(threshold_rows))
        prediction_frame = val_frame[['filename', 'class', 'image_path', 'split']].copy()
        prediction_frame['p_positive'] = probability
        prediction_frame['task'] = task
        save_csv(directory / 'val_predictions.csv', prediction_frame)
        summary = {'status': 'complete', 'task': task, 'directory': str(directory), **cfg,
                   'identity_hash': identity_hash, 'initialization': 'random (weights=None)',
                   'all_parameters_trained': True, 'parameters': sum(p.numel() for p in model.parameters()),
                   'steps': step, 'best_step': best_step, 'examples_seen': examples_seen,
                   'wall_seconds_including_final_saves': elapsed(), 'validation_metrics': final_metrics,
                   'completed_utc': utc_now(), 'positive_class': 'hazard' if task == 'hazard' else 'Obstacle'}
        save_json(directory / 'summary.json', summary)
        save_json(directory / 'progress.json', {'status': 'complete', 'checkpoint_step': step,
                                               'elapsed_seconds': elapsed(), 'utc': utc_now()})
        return summary
    except BaseException as error:
        # Preserve the original failure before attempting another GPU operation.
        try:
            save_json(directory / 'failure.json', {'utc': utc_now(), 'step': step,
                       'elapsed_seconds': elapsed(), 'error_type': type(error).__name__, 'error': str(error)})
        except BaseException:
            pass
        try:
            if step:
                checkpoint_and_evaluate(plan[max(phase_index, 0)][0])
        except BaseException:
            pass
        raise
    finally:
        del loader, iterator, val_loader, optimizer, model
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def evaluate_pipeline(frame, p_problem, p_obstacle, k=44, threshold1=0.5, threshold2=0.5):
    s1 = task_metrics(frame, p_problem, 'hazard', k, threshold1)
    s2 = task_metrics(frame, p_obstacle, 'subtype', k, threshold2)
    truth_problem = frame['class'].isin(PROBLEMS).to_numpy()
    truth = np.where(~truth_problem, 'clean', np.where(frame['class'].eq('Obstacle'), 'Obstacle', 'SurfaceProblem'))
    predicted = np.where(p_problem < threshold1, 'clean', np.where(p_obstacle >= threshold2, 'Obstacle', 'SurfaceProblem'))
    classes = ['clean', 'Obstacle', 'SurfaceProblem']
    return {'stage1': s1, 'stage2': s2, 'pipeline_classes': classes,
            'pipeline_accuracy': float(accuracy_score(truth, predicted)),
            'pipeline_confusion': confusion_matrix(truth, predicted, labels=classes).tolist()}

"""End-to-end, resumable driver for one (dataset, seed, config) run.

Steps (each skipped when its artefact already exists):
  1. fine-tune the backbone                      -> backbone.pth
  2. evaluate the fine-tuned backbone's own head  -> results.jsonl (head='gap')
  3. extract local features, sub-sample, fit GMM  -> gmm.npz
  4. train the FV classifier                      -> classifier.pth
  5. evaluate the FV model                        -> results.jsonl (head='fv')
"""
import argparse
import datetime
import json
import os
import time

import numpy as np
import timm
import torch
from tqdm import tqdm

from config import add_arguments, code_version, config_from_args, seed_everything
from datasets import load_dataset, load_gmm_subset
from engine import TensorBatches, encode_loader, evaluate, fit
from models import FisherNet, count_params, create_backbone, fit_gmm, load_backbone


def result_key(cfg, head):
    return dict(dataset=cfg.dataset, seed=cfg.seed, image_size=cfg.image_size, stages=cfg.stages,
                kernels=cfg.kernels, max_samples=cfg.max_samples, sampling=cfg.sampling,
                head=head, model=cfg.model)


def has_result(cfg, head):
    if not os.path.exists(cfg.results_path):
        return False
    key = result_key(cfg, head)
    with open(cfg.results_path) as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if all(row.get(k) == v for k, v in key.items()):
                return True
    return False


def write_result(cfg, head, metrics, extra):
    row = result_key(cfg, head)
    row.update(dict(split='test', task=extra.pop('task')))
    row.update(metrics)
    row.update(extra)
    row.update(dict(
        torch_version=torch.__version__, timm_version=timm.__version__, code_version=code_version(),
        device=torch.cuda.get_device_name(0) if cfg.device == 'cuda' else 'cpu',
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    ))
    with open(cfg.results_path, 'a') as f:
        f.write(json.dumps(row) + '\n')
    print('RESULT ' + json.dumps({k: row[k] for k in ['dataset', 'seed', 'head', 'auc', 'acc', 'macro_f1']}), flush=True)


def read_json(path, default=None):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default if default is not None else {}


def write_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1)


def peak_gpu_mb(cfg):
    if cfg.device != 'cuda':
        return None
    return float(torch.cuda.max_memory_allocated() / 2 ** 20)


def reset_gpu_stats(cfg):
    if cfg.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    args = parser.parse_args()
    cfg = config_from_args(args)
    seed_everything(cfg.seed)
    print('CONFIG ' + json.dumps(cfg.as_dict()), flush=True)

    ds_data, ds_info = load_dataset(cfg)
    task = ds_info['task']

    # ---- 1. backbone fine-tuning -------------------------------------
    if not os.path.exists(cfg.backbone_path):
        reset_gpu_stats(cfg)
        model = create_backbone(cfg, ds_info, pretrained=True).to(cfg.device)
        info = fit(model, ds_data, task, cfg, cfg.net_epochs, cfg.lr_net, cfg.backbone_path, 'finetune')
        info['peak_gpu_mem_mb'] = peak_gpu_mb(cfg)
        info['n_params'] = count_params(model)
        write_json(cfg.backbone_meta_path, info)
        del model
    bb_meta = read_json(cfg.backbone_meta_path)

    # ---- 2. GAP baseline: fine-tuned backbone with its original head ----
    if not has_result(cfg, 'gap'):
        model = load_backbone(cfg, ds_info).to(cfg.device)
        reset_gpu_stats(cfg)
        m = evaluate(model, ds_data['test'], task, cfg)
        infer_s = m.pop('infer_s')
        write_result(cfg, 'gap', m, dict(
            task=task, n_params=count_params(model), finetune_s=bb_meta.get('train_s'),
            finetune_best_epoch=bb_meta.get('best_epoch'), test_infer_s=infer_s,
            peak_gpu_mem_mb=peak_gpu_mb(cfg), n_test=len(ds_data['test'].dataset),
        ))
        del model

    # ---- 3. local features + sub-sampling + GMM ------------------------
    if not os.path.exists(cfg.gmm_path):
        subset, sub_info = load_gmm_subset(cfg)
        extractor = FisherNet(cfg, ds_info, features_only=True).eval().to(cfg.device)
        t0 = time.perf_counter()
        feats = []
        with torch.no_grad():
            for inputs, _ in tqdm(subset, desc='extract', ascii=' >=', mininterval=5, leave=False):
                feats.append(extractor(inputs.to(cfg.device, non_blocking=True)).cpu())
        x = torch.cat(feats, 0).numpy()
        extract_s = time.perf_counter() - t0
        x = x.reshape(-1, x.shape[-1])
        print(f'GMM training tokens: {x.shape}', flush=True)
        t0 = time.perf_counter()
        fit_gmm(x, cfg)
        gmm_s = time.perf_counter() - t0
        write_json(cfg.gmm_meta_path, dict(
            feature_extract_s=extract_s, gmm_fit_s=gmm_s, gmm_n_tokens=int(x.shape[0]),
            gmm_dim=int(x.shape[1]), gmm_n_images=int(sub_info['n_gmm_samples']),
            tokens_per_image=int(x.shape[0] // sub_info['n_gmm_samples']),
        ))
        del extractor, feats, x
    gmm_meta = read_json(cfg.gmm_meta_path)

    # ---- 4. FV classifier (on cached Fisher vectors: backbone + GMM are frozen) ----
    if not os.path.exists(cfg.classifier_path) or not has_result(cfg, 'fv'):
        model = FisherNet(cfg, ds_info).to(cfg.device)
        reset_gpu_stats(cfg)
        t0 = time.perf_counter()
        x_tr, y_tr = encode_loader(model, ds_data['train'], cfg)
        x_va, y_va = encode_loader(model, ds_data['val'], cfg)
        encode_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        x_te, y_te = encode_loader(model, ds_data['test'], cfg)
        encode_test_s = time.perf_counter() - t0
        fv_dim = int(x_tr.shape[1])
        print(f'Fisher vectors cached: train {tuple(x_tr.shape)} val {tuple(x_va.shape)} test {tuple(x_te.shape)} in {encode_s:.1f}s', flush=True)
        head = model.head.to(cfg.device)
        batches = dict(
            train=TensorBatches(x_tr, y_tr, cfg.batch_size, True, cfg.seed),
            val=TensorBatches(x_va, y_va, cfg.batch_size, False, cfg.seed),
        )
        if not os.path.exists(cfg.classifier_path):
            info = fit(head, batches, task, cfg, cfg.clf_epochs, cfg.lr_clf, cfg.classifier_path, 'fv-clf')
            info['peak_gpu_mem_mb'] = peak_gpu_mb(cfg)
            info['n_params'] = count_params(model.net)
            info['fv_dim'] = fv_dim
            info['fv_encode_s'] = encode_s
            write_json(cfg.classifier_meta_path, info)
        clf_meta = read_json(cfg.classifier_meta_path)

        # ---- 5. FV evaluation ------------------------------------------
        if not has_result(cfg, 'fv'):
            head.load_state_dict(torch.load(cfg.classifier_path, map_location='cpu', weights_only=True))
            t0 = time.perf_counter()
            m = evaluate(head, TensorBatches(x_te, y_te, cfg.batch_size, False, cfg.seed), task, cfg)
            head_s = m.pop('infer_s')
            write_result(cfg, 'fv', m, dict(
                task=task, n_params=count_params(model.net), fv_dim=fv_dim,
                finetune_s=bb_meta.get('train_s'), finetune_best_epoch=bb_meta.get('best_epoch'),
                feature_extract_s=gmm_meta.get('feature_extract_s'), gmm_fit_s=gmm_meta.get('gmm_fit_s'),
                gmm_n_tokens=gmm_meta.get('gmm_n_tokens'), gmm_dim=gmm_meta.get('gmm_dim'),
                gmm_n_images=gmm_meta.get('gmm_n_images'),
                clf_train_s=clf_meta.get('train_s'), clf_best_epoch=clf_meta.get('best_epoch'),
                fv_encode_s=clf_meta.get('fv_encode_s'),
                test_infer_s=encode_test_s + head_s, peak_gpu_mem_mb=peak_gpu_mb(cfg),
                n_test=len(ds_data['test'].dataset),
            ))
    print('DONE', flush=True)


if __name__ == '__main__':
    main()

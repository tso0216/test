import argparse
import os
import sys

import numpy as np
import optuna

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(f"{os.path.dirname(__file__)}/.."))
from cfg import GRAPH_METRIC, LATENT_DIM, LR, SEED, VERSION
from dataset import Patches, make_split
from model import build_fsce_graph
from train import run
from common.dataset import PATCHES, ROOT
from common.train_log import open_log


def parse_args():
    p = argparse.ArgumentParser(description="")
    p.add_argument("--epoch", type=int, required=True, help="每個 trial 訓練的 epoch 數")
    p.add_argument("--trial", type=int, required=True, help="optuna 跑幾個 trial")
    return p.parse_args()


def make_objective(data, train_idx, val_idx, test_idx, epochs):
    x_tr = np.log1p(data.agg(train_idx).numpy())

    def objective(trial):
        batch = trial.suggest_categorical("BATCH", [128, 256, 512])
        weight_decay = trial.suggest_float("WEIGHT_DECAY", 1e-8, 1e-2, log=True)
        n_neighbors = trial.suggest_int("N_NEIGHBORS", 5, 50)
        edge_batch = trial.suggest_categorical("EDGE_BATCH", [128, 256, 512])
        lambda_fsce = trial.suggest_float("LAMBDA_FSCE", 1e-4, 1.0, log=True)
        warmup_epochs = trial.suggest_int("WARMUP_EPOCHS", 1, epochs)
        noise_p = trial.suggest_float("NOISE_P", 0.0, 0.6)
        noise_mode = trial.suggest_categorical("NOISE_MODE", ["thinning", "mask"])

        ei, ej, edge_w, a, b = build_fsce_graph(
            x_tr, n_neighbors=n_neighbors, metric=GRAPH_METRIC)
        edge_i, edge_j = train_idx[ei], train_idx[ej]

        out = run(data, train_idx, val_idx, test_idx, edge_i, edge_j, edge_w, a, b,
                  log=lambda msg: None, epochs=epochs, batch=batch, lr=LR,
                  weight_decay=weight_decay, seed=SEED, latent_dim=LATENT_DIM,
                  edge_batch=edge_batch, lambda_fsce=lambda_fsce,
                  warmup_epochs=warmup_epochs, noise_p=noise_p, noise_mode=noise_mode,
                  ckpt=None, compute_latents=False)
        trial.set_user_attr("test_dev", out["test_dev"])
        return out["best_dev"]

    return objective


def main():
    args = parse_args()
    data = Patches(PATCHES)
    train_idx, val_idx, test_idx = make_split(
        data.lat, data.lon, seed=SEED, val_frac=0.15, test_frac=0.20)

    study = optuna.create_study(direction="minimize")
    study.optimize(make_objective(data, train_idx, val_idx, test_idx, args.epoch),
                   n_trials=args.trial)

    best = study.best_trial
    log = open_log(VERSION, {"EPOCHS": args.epoch, "N_TRIALS": args.trial,
                              "SEED": SEED, **best.params}, name="optuna.log",
                   path=os.path.join(ROOT, "optuna.log"))
    log(f"split：train {len(train_idx)} / val {len(val_idx)} / test {len(test_idx)}\n")
    log(f"最佳 trial {best.number}：val_dev {best.value:.5f}，"
        f"test_dev {best.user_attrs['test_dev']:.5f}")
    log(f"最佳參數：{best.params}\n")

    log("[全部 trial（依 val_dev 排序）]")
    for t in sorted(study.trials, key=lambda t: t.value):
        log(f"  trial {t.number:3d} | val_dev {t.value:.5f} | test_dev "
            f"{t.user_attrs.get('test_dev', float('nan')):.5f} | {t.params}")


main()

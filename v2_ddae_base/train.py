import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(f"{os.path.dirname(__file__)}/.."))
from cfg import (BATCH, CKPT, EDGE_BATCH, EPOCHS, GRAPH_METRIC, LAMBDA_FSCE,
                 LATENT_DIM, LR, N_NEIGHBORS, NOISE_MODE, NOISE_P, OUT, SEED,
                 VERSION, WARMUP_EPOCHS, WEIGHT_DECAY, device, open_log)
from dataset import Patches, corrupt, make_split
from model import AE, build_fsce_graph, fsce_loss, poisson_deviance, poisson_nll
from common.dataset import PATCHES


def evaluate(model, data, idx, batch):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            x = data.agg(idx[i:i + batch]).to(device)
            _, log_lam = model(x)
            out.append(poisson_deviance(log_lam, x))
    return torch.cat(out).mean().item()


def run(data, train_idx, val_idx, test_idx, edge_i, edge_j, edge_w, a, b, log, *,
        epochs, batch, lr, weight_decay, seed, latent_dim, edge_batch,
        lambda_fsce, warmup_epochs, noise_p, noise_mode, ckpt=None,
        compute_latents=True):
    """跑一次完整訓練＋評估。

    ckpt：checkpoint 存檔路徑，None 就不存（optuna 搜參時用，避免每個 trial 都寫檔）。
    compute_latents：是否對全資料集做一次前向算 z/err（optuna 搜參時用不到，設 False 省時間）。
    回傳 dict：best_dev/best_epoch/test_dev，以及 z/err（compute_latents=False 時為 None）。
    """
    torch.manual_seed(seed)
    model = AE(latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_edges = len(edge_i)
    n_train = len(train_idx)
    best_dev, best_epoch, best_state = float("inf"), -1, None

    for epoch in range(epochs):
        try:
            model.train()
            lam_t = lambda_fsce * min(1.0, (epoch + 1) / warmup_epochs)
            g = torch.Generator().manual_seed(seed + epoch)
            perm = train_idx[torch.randperm(len(train_idx), generator=g)]
            total, total_fsce = 0.0, 0.0
            for i in range(0, len(perm), batch):
                bi = perm[i:i + batch]
                x = data.agg(bi)                                  # 乾淨目標（CPU）
                x_in = corrupt(x, noise_p, noise_mode, generator=g)  # 加噪輸入
                x, x_in = x.to(device), x_in.to(device)
                _, log_lam = model(x_in)
                recon = poisson_nll(log_lam, x).mean()   # 目標永遠是乾淨的 x

                eg = torch.randint(0, n_edges, (edge_batch,), generator=g)
                pi, pj, pw = edge_i[eg], edge_j[eg], edge_w[eg]
                # 負樣本只從 train 抽，val/test 的 patch 不能進入任何梯度
                ni = train_idx[torch.randint(0, n_train, (edge_batch,), generator=g)]
                nj = train_idx[torch.randint(0, n_train, (edge_batch,), generator=g)]
                xi = corrupt(data.agg(torch.cat([pi, ni])), noise_p,
                             noise_mode, generator=g).to(device)
                xj = corrupt(data.agg(torch.cat([pj, nj])), noise_p,
                             noise_mode, generator=g).to(device)
                w = torch.cat([pw, torch.zeros(edge_batch)]).to(device)
                zi, zj = model.encode(xi), model.encode(xj)
                fsce = fsce_loss(zi, zj, w, a, b).mean()

                loss = recon + lam_t * fsce
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += recon.item() * len(bi)
                total_fsce += fsce.item() * len(bi)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                dev = evaluate(model, data, val_idx, batch)   # 驗證不加噪
                if dev < best_dev:
                    best_dev, best_epoch = dev, epoch + 1
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
                log(f"epoch {epoch + 1:4d} | train_nll {total / len(perm):.5f} | "
                    f"train_fsce {total_fsce / len(perm):.5f} | val_dev {dev:.5f}")
        except KeyboardInterrupt:
            log(f"\n[中斷] epoch {epoch + 1} 收到 Ctrl-C，用目前最佳模型存 checkpoint 跟 latent")
            break

    if best_state is not None:   # 用 val 最好的那版，不是最後一版
        model.load_state_dict(best_state)
        log(f"\n最佳 checkpoint：epoch {best_epoch}，val_dev {best_dev:.5f}")
    if ckpt is not None:
        torch.save(model.state_dict(), ckpt)

    test_dev = evaluate(model, data, test_idx, batch)
    log(f"test_dev {test_dev:.5f}"
        f"（{len(test_idx)} 個 patch，全程未參與訓練與選 checkpoint）")

    z, err = None, None
    if compute_latents:
        model.eval()
        zs, errs = [], []
        with torch.no_grad():
            for i in range(0, data.n, batch):
                idx = torch.arange(i, min(i + batch, data.n))
                x = data.agg(idx).to(device)   # 推論不加噪
                zb, log_lam = model(x)
                zs.append(zb.cpu())
                errs.append(poisson_deviance(log_lam, x).cpu())
        z, err = torch.cat(zs).numpy(), torch.cat(errs).numpy()

    return {"best_dev": best_dev, "best_epoch": best_epoch,
            "test_dev": test_dev, "z": z, "err": err}


def main():
    log = open_log(VERSION, {
        "EPOCHS": EPOCHS,
        "SEED": SEED,
        "NOISE_P": NOISE_P,
        "NOISE_MODE": NOISE_MODE,
        "LAMBDA_FSCE": LAMBDA_FSCE,
        "WARMUP_EPOCHS": WARMUP_EPOCHS,
    })

    data = Patches(PATCHES)
    train_idx, val_idx, test_idx = make_split(data.lat, data.lon, seed=SEED)
    log(f"split：train {len(train_idx)} / val {len(val_idx)} / test {len(test_idx)}\n")

    # fuzzy graph 只用 train 建，邊的 index 再 map 回全域，val/test 不進梯度
    x_tr = np.log1p(data.agg(train_idx).numpy())
    ei, ej, edge_w, a, b = build_fsce_graph(
        x_tr, n_neighbors=N_NEIGHBORS, metric=GRAPH_METRIC)
    edge_i, edge_j = train_idx[ei], train_idx[ej]

    result_ = run(data, train_idx, val_idx, test_idx,
                  edge_i, edge_j, edge_w, a, b, log,
                  epochs=EPOCHS, batch=BATCH, lr=LR, weight_decay=WEIGHT_DECAY,
                  seed=SEED, latent_dim=LATENT_DIM, edge_batch=EDGE_BATCH,
                  lambda_fsce=LAMBDA_FSCE, warmup_epochs=WARMUP_EPOCHS,
                  noise_p=NOISE_P, noise_mode=NOISE_MODE, ckpt=CKPT)
    z, err = result_["z"], result_["err"]
    split = np.zeros(data.n, dtype=np.int8)   # 0=train 1=val 2=test
    split[val_idx.numpy()], split[test_idx.numpy()] = 1, 2
    np.savez(OUT, n_poi=data.n_poi, lat=data.lat, lon=data.lon, z=z, err=err,
             split=split)
    log(f"done")


if __name__ == "__main__":
    main()

# FedGCN (Yao et al., NeurIPS 2023), following the official simulation in
# github.com/yh-yao/FedGCN (src/utils.py, get_in_comm_indexes), commit 378438d.
# Each client trains FedAvg on the subgraph induced by the nodes within L hops of
# its own nodes; only its own training nodes carry labels.

from __future__ import annotations

import logging
import time
from dataclasses import replace

import numpy as np
import torch
from torch_geometric.utils import k_hop_subgraph, subgraph

logger = logging.getLogger("fedgnn.fed.fedgcn")


def hops_from_tags(tags):
    tags = set(tags or [])
    if "fedgcn_L0" in tags:
        return 0
    if "fedgcn_L1" in tags:
        return 1
    return 2


def lhop_nodes(own, edge_index, num_nodes, hops):
    nodes = own
    for _ in range(hops):
        nodes = k_hop_subgraph(nodes, 1, edge_index, relabel_nodes=True, num_nodes=num_nodes)[0]
    return nodes


def build_lhop_client(full_data, fcd, hops):
    # own nodes first, so that L = 0 gives back the client subgraph unchanged
    own = torch.as_tensor(np.asarray(fcd.global_node_idx), dtype=torch.long)
    n = int(full_data.num_nodes)
    reached = lhop_nodes(own, full_data.edge_index, n, hops)
    is_own = torch.zeros(n, dtype=torch.bool)
    is_own[own] = True
    order = torch.cat([own, reached[~is_own[reached]]])

    edge_index, _ = subgraph(order, full_data.edge_index, relabel_nodes=True, num_nodes=n)
    mine = torch.zeros(order.numel(), dtype=torch.bool)
    mine[: own.numel()] = True

    d = fcd.data.__class__(x=full_data.x[order].clone(), y=full_data.y[order].clone(), edge_index=edge_index)
    d.train_mask = full_data.train_mask[order] & mine
    d.val_mask = full_data.val_mask[order] & mine
    d.test_mask = full_data.test_mask[order] & mine
    d.time_step = full_data.time_step[order].clone()

    new = replace(fcd, data=d, num_nodes=int(order.numel()), num_edges=int(edge_index.shape[1]))
    return new, int(own.numel()), order


def per_client_scores(model, clients, n_own, n_nodes, device):
    from src.evaluate import predict_scores

    out = np.full(n_nodes, np.nan, dtype=np.float64)
    for fcd, k in zip(clients, n_own):
        d = fcd.data.to(device)
        out[np.asarray(fcd.global_node_idx)] = predict_scores(model, d.x, d.edge_index, None)[:k]
    assert not np.isnan(out).any(), "per-client inference did not cover every node"
    return out


def run_fedgcn(cfg, variant, seed, full_data, in_dim, client_datasets, t_start=None):
    from src.data.federated_dataset import build_global_test_split
    from src.evaluate import (evaluate_variant_on_global_test, metrics_from_scores, predict_scores,
                              tuned_metrics_from_scores)
    from src.fed.client import FederatedClient
    from src.fed.server import FederatedServer
    from src.models.build import build_model
    from src.train import _first, _get, _jsonable, _resolve_fed_cfg, _resolve_model_cfg

    device = cfg.experiment.device
    model_cfg = _resolve_model_cfg(cfg, variant)
    fed_cfg = _resolve_fed_cfg(cfg, variant).model_copy(update={"algorithm": "fedavg"})
    hops = hops_from_tags(getattr(variant, "tags", None))
    assert not getattr(variant, "use_virtual_nodes", False), "FedGCN runs without virtual nodes"
    n_classes = int(getattr(model_cfg, "num_classes", 2))

    clients_data, n_own, n_recv = [], [], []
    for fcd in client_datasets:
        new, k, order = build_lhop_client(full_data, fcd, hops)
        clients_data.append(new)
        n_own.append(k)
        n_recv.append(int(order.numel()) - k)
    logger.info(f"FedGCN L={hops}: received nodes per client {n_recv}")

    # same calls in the same order as the FedAvg path in train._run_federated
    global_model = build_model(in_dim=in_dim, model_cfg=model_cfg, virtual_cfg=None,
                               use_virtual_nodes=False, num_classes=n_classes, device=device)
    initial_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}
    clients = [FederatedClient(client_id=int(f.client_id), fcd=f, in_dim=in_dim, model_cfg=model_cfg,
                               virtual_cfg=None, fed_cfg=fed_cfg, use_virtual_nodes=False, device=device)
               for f in clients_data]
    assert len(clients) >= 2, f"not enough clients: {len(clients)}"
    server = FederatedServer(clients=clients, initial_state_dict=initial_state, fed_cfg=fed_cfg)
    res = server.run()
    train_time = time.time() - (t_start if t_start is not None else time.time())

    best_state = server.get_best_model_state()
    assert best_state is not None, "the server returned no final state."

    gtest = _first(build_global_test_split(full_data, cfg=cfg.data, seed=seed)).to(device)
    es_state = _get(res, "es_state_dict", None)
    test_metrics_es, p_es = None, None
    if es_state is not None:
        global_model.load_state_dict(es_state)
        test_metrics_es = evaluate_variant_on_global_test(global_model, gtest, gtest.test_mask, device)
        if cfg.experiment.save_predictions:
            p_es = predict_scores(global_model, gtest.x, gtest.edge_index, None)
    global_model.load_state_dict(best_state)
    test_metrics = evaluate_variant_on_global_test(global_model, gtest, gtest.test_mask, device)

    history = [{
        "round_idx": _get(r, "round_idx"),
        "avg_train_loss": _get(r, "avg_train_loss"),
        "avg_val_ap": _get(r, "avg_val_ap"),
        "avg_val_auc": _get(r, "avg_val_auc"),
        "per_client_val_ap": _jsonable(_get(r, "per_client_val_ap", {})),
        "selection_scores": _jsonable(_get(r, "selection_scores", None)),
    } for r in (_get(res, "history", []) or [])]

    out = {
        "algorithm": "fedgcn",
        "fedgcn_hops": hops,
        "fedgcn_received_nodes": n_recv,
        "fedgcn_own_nodes": n_own,
        "best_val_ap": float(_get(res, "best_val_ap", float("nan"))),
        "best_round_idx": _get(res, "best_round_idx", -1),
        "test_metrics": _jsonable(test_metrics),
        "test_metrics_es": _jsonable(test_metrics_es if test_metrics_es is not None else test_metrics),
        "es_best_round_idx": int(_get(res, "es_best_round_idx", -1)) if es_state is not None
        else int(_get(res, "best_round_idx", -1)),
        "es_stop_round": int(_get(res, "es_stop_round", -1)),
        "converged": bool(_get(res, "converged", False)),
        "total_rounds_run": int(_get(res, "total_rounds_run", len(history))),
        "train_time_sec": round(train_time, 2),
        "history": history if cfg.experiment.save_per_round_history else [],
    }

    ex = cfg.experiment
    if ex.eval_local or ex.eval_tuned_threshold or ex.save_predictions:
        y = gtest.y.detach().cpu().numpy()
        vm = gtest.val_mask.detach().cpu().numpy()
        tm = gtest.test_mask.detach().cpu().numpy()
        p_glob = predict_scores(global_model, gtest.x, gtest.edge_index, None)
        scores = {
            "y_val": y[vm].astype(np.int8), "y_test": y[tm].astype(np.int8),
            "p_val_global": p_glob[vm].astype(np.float32),
            "p_test_global": p_glob[tm].astype(np.float32),
        }
        if p_es is not None:
            scores["p_test_global_es"] = p_es[tm].astype(np.float32)
        if ex.eval_tuned_threshold:
            out["test_metrics_tuned"] = _jsonable(tuned_metrics_from_scores(y[vm], p_glob[vm], y[tm], p_glob[tm]))
        if ex.eval_local:
            p_loc = per_client_scores(global_model, clients_data, n_own, int(full_data.num_nodes), device)
            out["test_metrics_local"] = _jsonable(metrics_from_scores(y[tm], p_loc[tm]))
            if ex.eval_tuned_threshold:
                out["test_metrics_local_tuned"] = _jsonable(
                    tuned_metrics_from_scores(y[vm], p_loc[vm], y[tm], p_loc[tm]))
            scores["p_val_local"] = p_loc[vm].astype(np.float32)
            scores["p_test_local"] = p_loc[tm].astype(np.float32)
        out["_scores"] = scores
    return out

"""Lab 6 training pipeline: everything is driven by ONE YAML config object.
Seed, data, model, optimizer, scheduler, gradient accumulation, checkpoint/resume and
MLflow logging (params, per-epoch metrics, artifacts) all come from the config."""
import copy
import json
import os
import random
import resource
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset

LAB_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = LAB_DIR.parent


# ----------------------------------------------------------------------------- config
def load_config(path, overrides=None):
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = yaml.safe_load(value)          # "0.01" -> float, "null" -> None
    return cfg


def resolve(p):
    """Config paths are relative to the repository root."""
    p = Path(p)
    return p if p.is_absolute() else REPO_DIR / p


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------------------------------------------------------- model
class FashionCNN(nn.Module):
    """Best model from lab03 (lab03/src/lab03_architectures.py)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        return self.fc2(x)


# ----------------------------------------------------------------------------- data
def build_data(cfg, generator):
    from torchvision import datasets, transforms
    d = cfg["data"]
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    root = str(resolve(d["root"]))
    full = datasets.FashionMNIST(root, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(root, train=False, download=True, transform=tf)
    perm = torch.randperm(len(full), generator=torch.Generator().manual_seed(cfg["seed"]))
    val_idx, train_idx = perm[:d["val_size"]], perm[d["val_size"]:]
    train_ds, val_ds = Subset(full, train_idx.tolist()), Subset(full, val_idx.tolist())
    common = dict(num_workers=d["num_workers"], pin_memory=d["pin_memory"],
                  persistent_workers=d["num_workers"] > 0)
    train_loader = DataLoader(train_ds, batch_size=d["batch_size"], shuffle=True,
                              generator=generator, **common)
    val_loader = DataLoader(val_ds, batch_size=1000, shuffle=False, num_workers=0)
    test_loader = DataLoader(test, batch_size=1000, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


# ----------------------------------------------------------------------------- optim
def build_optimizer(cfg, model):
    o = cfg["optim"]
    if o["name"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    if o["name"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=o["lr"], momentum=o["momentum"],
                               weight_decay=o["weight_decay"])
    raise ValueError(o["name"])


def build_scheduler(cfg, opt):
    s = cfg["scheduler"]
    if s["name"] in (None, "none"):
        return None
    if s["name"] == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=s["step_size"], gamma=s["gamma"])
    if s["name"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])
    if s["name"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=s["gamma"],
                                                          patience=s["patience"])
    raise ValueError(s["name"])


@torch.no_grad()
def evaluate(model, loader, loss_fn):
    model.eval()
    total, correct, loss = 0, 0, 0.0
    for x, y in loader:
        out = model(x)
        loss += loss_fn(out, y).item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        total += len(y)
    return loss / total, correct / total


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024   # Linux: KB -> MB


# ----------------------------------------------------------------------------- checkpoints
def save_checkpoint(path, model, opt, sched, gen, epoch, history, best_val, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch, "model": model.state_dict(), "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict() if sched else None,
        "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                "python": random.getstate(), "loader": gen.get_state()},
        "history": history, "best_val_acc": best_val, "config": cfg,
    }, path)


# ----------------------------------------------------------------------------- train
def train(cfg, log_to_mlflow=True, verbose=True):
    import mlflow
    cfg = copy.deepcopy(cfg)
    set_seed(cfg["seed"])
    torch.set_num_threads(os.cpu_count())
    gen = torch.Generator().manual_seed(cfg["seed"])
    train_loader, val_loader, test_loader = build_data(cfg, gen)
    model = FashionCNN()
    opt = build_optimizer(cfg, model)
    sched = build_scheduler(cfg, opt)
    loss_fn = nn.CrossEntropyLoss()
    accum = cfg["optim"]["grad_accum_steps"]
    tr = cfg["train"]
    ckpt_dir = resolve(cfg["checkpoint"]["dir"]) / cfg["run_name"]

    start_epoch, history, best_val = 0, [], 0.0
    if tr.get("resume_from"):
        ck = torch.load(resolve(tr["resume_from"]), weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if sched and ck["scheduler"]:
            sched.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"]["torch"])
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
        gen.set_state(ck["rng"]["loader"])
        start_epoch, history, best_val = ck["epoch"], ck["history"], ck["best_val_acc"]
        if verbose:
            print(f"resumed from {tr['resume_from']} at epoch {start_epoch}")

    run = None
    if log_to_mlflow:
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"].replace(
            "sqlite:///lab06", f"sqlite:///{LAB_DIR}"))
        if mlflow.get_experiment_by_name(cfg["experiment"]) is None:
            mlflow.create_experiment(cfg["experiment"],
                                     artifact_location=resolve(cfg["mlflow"]["artifact_root"]).as_uri())
        mlflow.set_experiment(cfg["experiment"])
        run = mlflow.start_run(run_name=cfg["run_name"])
        mlflow.log_params({k: str(v) for k, v in flatten(cfg).items()})
        mlflow.set_tag("resumed", str(bool(tr.get("resume_from"))))

    rss_before_train = peak_rss_mb()      # model + data + libraries, before the first step
    t_run = time.perf_counter()
    for epoch in range(start_epoch, tr["epochs"]):
        model.train()
        t0 = time.perf_counter()
        n_seen, run_loss, run_correct = 0, 0.0, 0
        opt.zero_grad()
        for step, (x, y) in enumerate(train_loader):
            if tr["max_steps_per_epoch"] and step >= tr["max_steps_per_epoch"]:
                break
            out = model(x)
            loss = loss_fn(out, y)
            (loss / accum).backward()
            if (step + 1) % accum == 0:
                opt.step()
                opt.zero_grad()
            run_loss += loss.item() * len(y)
            run_correct += (out.argmax(1) == y).sum().item()
            n_seen += len(y)
        if (step + 1) % accum != 0:          # flush a last incomplete accumulation group
            opt.step()
            opt.zero_grad()
        epoch_time = time.perf_counter() - t0
        val_loss, val_acc = evaluate(model, val_loader, loss_fn)
        lr = opt.param_groups[0]["lr"]
        if sched is not None:
            sched.step(val_loss) if cfg["scheduler"]["name"] == "plateau" else sched.step()
        rec = {"epoch": epoch + 1, "train_loss": run_loss / n_seen, "train_acc": run_correct / n_seen,
               "val_loss": val_loss, "val_acc": val_acc, "lr": lr, "epoch_time_s": epoch_time,
               "throughput_samples_s": n_seen / epoch_time, "peak_rss_mb": peak_rss_mb(),
               "train_mem_delta_mb": peak_rss_mb() - rss_before_train}
        history.append(rec)
        best_val = max(best_val, val_acc)
        if verbose:
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
                  flush=True)
        if run:
            mlflow.log_metrics({k: v for k, v in rec.items() if k != "epoch"}, step=epoch + 1)
        if cfg["checkpoint"]["save_every_epoch"]:
            save_checkpoint(ckpt_dir / "last.pt", model, opt, sched, gen, epoch + 1, history, best_val, cfg)
            save_checkpoint(ckpt_dir / f"epoch_{epoch + 1}.pt", model, opt, sched, gen, epoch + 1,
                            history, best_val, cfg)
            if val_acc >= best_val:
                save_checkpoint(ckpt_dir / "best.pt", model, opt, sched, gen, epoch + 1, history,
                                best_val, cfg)
        if tr.get("stop_after_epoch") and epoch + 1 >= tr["stop_after_epoch"]:
            if verbose:
                print(f"!! simulated interruption after epoch {epoch + 1}")
            if run:
                mlflow.set_tag("status_note", f"interrupted after epoch {epoch + 1}")
                mlflow.end_run(status="KILLED")
            return {"history": history, "interrupted": True, "checkpoint": str(ckpt_dir / "last.pt")}

    test_loss, test_acc = evaluate(model, test_loader, loss_fn)
    result = {"history": history, "test_acc": test_acc, "test_loss": test_loss,
              "best_val_acc": best_val, "total_time_s": time.perf_counter() - t_run,
              "peak_rss_mb": peak_rss_mb(), "interrupted": False}
    if run:
        mlflow.log_metrics({"test_accuracy": test_acc, "test_loss": test_loss, "best_val_acc": best_val})
        _log_artifacts(cfg, history, ckpt_dir)
        result["mlflow_run_id"] = run.info.run_id
        mlflow.end_run()
    return result


def _log_artifacts(cfg, history, ckpt_dir):
    import mlflow
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tmp = LAB_DIR / "checkpoints" / "_tmp_artifacts" / cfg["run_name"]
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (tmp / "history.json").write_text(json.dumps(history, indent=2))
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_title("loss")
    ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in history], label="train")
    ax[1].plot(ep, [h["val_acc"] for h in history], label="val")
    ax[1].set_title("accuracy")
    ax[1].legend()
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    fig.suptitle(cfg["run_name"])
    fig.tight_layout()
    fig.savefig(tmp / "curves.png", dpi=110)
    plt.close(fig)
    mlflow.log_artifacts(str(tmp))
    if cfg["mlflow"]["log_checkpoint"] and (ckpt_dir / "best.pt").exists():
        mlflow.log_artifact(str(ckpt_dir / "best.pt"), artifact_path="checkpoint")

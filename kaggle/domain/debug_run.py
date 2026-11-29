# AUTO-GENERATED from build_notebook.py - code cells, for a local syntax check / DEBUG run
import matplotlib; matplotlib.use('Agg')

import os, sys, subprocess
IS_KAGGLE = os.path.exists("/kaggle/working")
if IS_KAGGLE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "captum", "sentencepiece", "tiktoken", "protobuf", "xgboost"], check=False)

import re, json, time, glob, random, copy, math, platform, warnings, gc
from pathlib import Path
from contextlib import contextmanager
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats
import torch, torch.nn as nn, torch.nn.functional as F
import sklearn, joblib, transformers, matplotlib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, f1_score,
                             roc_auc_score, confusion_matrix)
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import mcnemar
import xgboost as xgb
from captum.attr import IntegratedGradients
warnings.filterwarnings("ignore", category=UserWarning)
transformers.logging.set_verbosity_error()

def _ver(m):
    try: return __import__(m).__version__
    except Exception: return "not installed"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_GPU = torch.cuda.device_count() if DEVICE == "cuda" else 0
ENV = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__,
       "torch": torch.__version__, "transformers": transformers.__version__, "sklearn": sklearn.__version__,
       "xgboost": xgb.__version__, "captum": _ver("captum"),
       "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "none (CPU)", "n_gpu": N_GPU}
for k, v in ENV.items(): print(f"{k:<13}: {v}")

DEBUG = (not IS_KAGGLE) or os.environ.get("CB_DEBUG") == "1"
CFG = dict(
    SEEDS=[1, 2, 3, 4, 5], MAIN_SEED=42, TEST_SIZE=0.20, VAL_FRACTION_OF_REMAINDER=0.125, MAX_LEN=128,
    CTX_MODEL="roberta-base", EMO_MODEL="SamLowe/roberta-base-go_emotions", SENT_MODEL="cardiffnlp/twitter-roberta-base-sentiment",
    CLASSES=["not_cyberbullying", "ethnicity", "gender", "religion"],
    # fine-tuning (same as base implementation)
    FT_LR=2e-5, FT_BATCH=32, FT_MAX_EPOCHS=5, FT_WARMUP=0.06, FT_WD=0.01,
    # context compression and residual DNN (same as base implementation)
    LATENT=64, VAE_EPOCHS=30, VAE_LR=1e-3, VAE_BATCH=256, VAE_DROPOUT=0.1, VAE_BETA=1.0,
    DNN_LR=3e-4, DNN_WD=1e-5, DNN_BATCH=256, DNN_MAX_EPOCHS=100, PATIENCE=7, LABEL_SMOOTHING=0.1, MIXUP_ALPHA=0.4,
    LR_C=1.0, LR_MAX_ITER=1000,
    # baselines of the base paper (Table 5)
    TFIDF_MAX_FEATURES=20000, SVM_C=1.0, XGB_N_EST=1000, XGB_DEPTH=6, XGB_LR=0.1, XGB_EARLY_STOP=30,
    BASELINE_TRANSFORMERS={"BERT (fine-tuned)": ("bert-base-uncased", "seqcls"),
                           "DeBERTa-v3 (fine-tuned)": ("microsoft/deberta-v3-base", "seqcls"),
                           "RoBERTa+BiLSTM": ("roberta-base", "bilstm")},
    BASELINE_SEEDS=[1], BILSTM_HIDDEN=256,
    # evaluation and explanation
    N_BOOT=1000, TOST_MARGIN=0.005, IG_PER_CLASS=100, IG_STEPS=50, IG_VARIANTS=["V1", "V2", "V3", "V5"],
    AUDIT_PER_CLASS=25, OCCL_TEST_PER_CLASS=10, OCCL_MAX_WORDS=40,
    # switches
    RUN_FROZEN_TRACK=True, RUN_FT_TRACK=True, RUN_CLASSICAL_BASELINES=True, RUN_TRANSFORMER_BASELINES=True, RUN_OCCLUSION=True,
    SAVE_CTX=True, SAVE_LAST_ENCODER=False,
    DEBUG=DEBUG, DEBUG_N_PRIMARY=1200, DEBUG_N_EXTERNAL=500,
)
if DEBUG:
    CFG.update(SEEDS=[1, 2], FT_MAX_EPOCHS=1, VAE_EPOCHS=2, DNN_MAX_EPOCHS=3, PATIENCE=2, MAX_LEN=48, XGB_N_EST=20,
               IG_PER_CLASS=4, IG_STEPS=8, AUDIT_PER_CLASS=2, OCCL_TEST_PER_CLASS=1, OCCL_MAX_WORDS=6, N_BOOT=50, LR_MAX_ITER=200)
CLASSES = CFG["CLASSES"]; K = len(CLASSES)
VARIANTS = {"V1": ("vae", True, True), "V2": ("pca", True, True), "V3": ("raw", True, True), "V4": ("vae", False, False),
            "V5": (None, True, True), "V6": ("vae", True, False), "V7": ("vae", False, True)}
VARIANT_DESC = {"V1": "VAE64+Emo28+Sent1 (base model)", "V2": "PCA64+Emo28+Sent1", "V3": "Raw768+Emo28+Sent1", "V4": "VAE64 only",
                "V5": "Emo28+Sent1 only", "V6": "VAE64+Emo28 (no sentiment)", "V7": "VAE64+Sent1 (no emotion)",
                "LR_V1": "LogReg on V1 features", "LR_V3": "LogReg on V3 features"}
RUN_ORDER = list(VARIANTS) + ["LR_V1", "LR_V3"]
REPORTED_IN_PAPER = {"test_accuracy": 0.9949, "test_macro_f1": 0.9941, "ext4_accuracy": 0.9591, "ext4_macro_f1": 0.9412}

WORK = Path("/kaggle/working") if IS_KAGGLE else Path(os.environ.get("CB_ROOT", ".")) / "outputs" / "kaggle_debug"
for sub in ["results", "preds", "figures", "features", "models"]: (WORK / sub).mkdir(parents=True, exist_ok=True)
print("DEBUG" if DEBUG else "FULL RUN", "| output:", WORK)

# ---- settings of this notebook (everything else is the ablation run's config) ----
CFG.update(DOMAIN_MODEL="facebook/roberta-hate-speech-dynabench-r4-target", DOMAIN_TAG="HateRoBERTa",
           PREV_RUN="emotion-aware-ablation")
if not DEBUG: CFG["FT_MAX_EPOCHS"] = 3     # brief fine-tuning (base run: 5)
DT = "dom"                                 # track name of this notebook's runs
DOM_HEAD = f"{CFG['DOMAIN_TAG']} (fine-tuned)"
print("domain encoder:", CFG["DOMAIN_MODEL"], "| epochs:", CFG["FT_MAX_EPOCHS"])

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f: json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
def append_jsonl(obj, path):
    with open(path, "a", encoding="utf-8") as f: f.write(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if Path(path).exists() else []

TIMINGS = {}
@contextmanager
def Timer(name):
    t0 = time.time(); yield
    TIMINGS[name] = round(time.time() - t0, 1); print(f"[time] {name}: {TIMINGS[name]} s", flush=True)
    save_json(TIMINGS, WORK / "results" / "timings.json")

def free_gpu():
    gc.collect()
    if DEVICE == "cuda": torch.cuda.empty_cache()
def sync():
    if DEVICE == "cuda": torch.cuda.synchronize()
def to_t(a, dtype=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=DEVICE)
def count_params(m): return int(sum(p.numel() for p in m.parameters() if p.requires_grad))
def softmax_np(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def compute_metrics(y, p, proba=None):
    P, R, Fm, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0, labels=list(range(K)))
    out = {"accuracy": float(accuracy_score(y, p)), "balanced_accuracy": float(balanced_accuracy_score(y, p)),
           "macro_precision": float(P), "macro_recall": float(R), "macro_f1": float(Fm),
           "weighted_f1": float(f1_score(y, p, average="weighted", zero_division=0))}
    if proba is not None:
        try: out["macro_auc_ovr"] = float(roc_auc_score(y, proba / proba.sum(1, keepdims=True), multi_class="ovr", average="macro", labels=list(range(K))))
        except ValueError: out["macro_auc_ovr"] = None
    return out

def per_class_f1(y, p): return f1_score(y, p, average=None, labels=list(range(K)), zero_division=0).astype(float).tolist()

def _f1_from_cm(cm):
    tp = np.diag(cm).astype(float); den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0).mean())

def bootstrap_ci(y, p, n_boot, seed):
    rng = np.random.default_rng(seed); n = len(y); accs, f1s = [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n); cm = np.bincount(y[i] * K + p[i], minlength=K * K).reshape(K, K)
        accs.append(np.trace(cm) / n); f1s.append(_f1_from_cm(cm))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"accuracy_ci95": q(accs), "macro_f1_ci95": q(f1s)}

def paired_bootstrap_diff(y, pa, pb, n_boot, seed):
    # 95 % CI of macro-F1(a) - macro-F1(b) on the same test rows
    rng = np.random.default_rng(seed); n = len(y); d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        d.append(_f1_from_cm(np.bincount(y[i] * K + pa[i], minlength=K * K).reshape(K, K)) -
                 _f1_from_cm(np.bincount(y[i] * K + pb[i], minlength=K * K).reshape(K, K)))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

def binary_view(y_bin, pred4):
    bp = (pred4 != 0).astype(int)
    return {"accuracy": float(accuracy_score(y_bin, bp)), "macro_f1": float(f1_score(y_bin, bp, average="macro", zero_division=0)),
            "bullying_recall": float(((bp == 1) & (y_bin == 1)).sum() / max((y_bin == 1).sum(), 1)),
            "bullying_precision": float(((bp == 1) & (y_bin == 1)).sum() / max((bp == 1).sum(), 1))}

save_json(CFG, WORK / "results" / "config.json"); save_json(ENV, WORK / "results" / "environment.json")

if IS_KAGGLE:
    found = glob.glob("/kaggle/input/**/splits/clean_primary.parquet", recursive=True)
else:
    found = [str(Path(os.environ.get("CB_ROOT", ".")) / "data" / "base_run" / "splits" / "clean_primary.parquet")]
assert found and Path(found[0]).exists(), "Attach the output of muhammadfaizanrizwan/reproduce-musembi2026 (Add Input -> Notebooks)"
BASE = Path(found[0]).parent.parent
print("Base implementation output:", BASE)

prim = pd.read_parquet(BASE / "splits" / "clean_primary.parquet")
ext = pd.read_parquet(BASE / "splits" / "clean_external.parquet")
emo_raw, sent_raw = np.load(BASE / "features" / "primary_emo.npy"), np.load(BASE / "features" / "primary_sent.npy")
ext_emo, ext_sent = np.load(BASE / "features" / "external_emo.npy"), np.load(BASE / "features" / "external_sent.npy")
EMO_NAMES = json.load(open(BASE / "features" / "emotion_labels.json"))
assert len(prim) == len(emo_raw) and len(ext) == len(ext_emo)

def make_split(y, seed):
    idx = np.arange(len(y))
    trv, te = train_test_split(idx, test_size=CFG["TEST_SIZE"], stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=CFG["VAL_FRACTION_OF_REMAINDER"], stratify=y[trv], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)

y_all = prim["label_id"].to_numpy().astype(np.int64)
for name, a in zip(["train", "val", "test"], make_split(y_all, CFG["MAIN_SEED"])):
    assert np.array_equal(a, np.load(BASE / "splits" / f"main_{name}.npy")), f"seed-42 {name} split differs from the base implementation"
print("Sanity check passed: seed-42 split identical to the base implementation.")

if DEBUG:   # tiny stratified subsample, only to exercise the code
    keep = np.sort(train_test_split(np.arange(len(prim)), train_size=CFG["DEBUG_N_PRIMARY"], stratify=y_all, random_state=0)[0])
    prim, emo_raw, sent_raw = prim.iloc[keep].reset_index(drop=True), emo_raw[keep], sent_raw[keep]
    keep_e = np.sort(np.random.default_rng(0).choice(len(ext), CFG["DEBUG_N_EXTERNAL"], replace=False))
    ext, ext_emo, ext_sent = ext.iloc[keep_e].reset_index(drop=True), ext_emo[keep_e], ext_sent[keep_e]
    y_all = prim["label_id"].to_numpy().astype(np.int64)

TEXTS, EXT_TEXTS = prim["text_clean"].astype(str).tolist(), ext["text_clean"].astype(str).tolist()
EXT4 = ext["label4_id"].notna().to_numpy(); EXT_Y4 = ext.loc[EXT4, "label4_id"].astype(int).to_numpy()
EXT_YBIN = ext["binary"].to_numpy().astype(int)
SPLITS = {s: make_split(y_all, s) for s in CFG["SEEDS"]}
def seen_in_train(tr): return ext["text_clean"].isin(set(prim["text_clean"].iloc[tr])).to_numpy()

print(f"primary {len(prim):,} | external {len(ext):,} (4-class {EXT4.sum():,})")
print(pd.DataFrame({s: {"train": len(a), "val": len(b), "test": len(c), "ext4 posts seen in train": int(seen_in_train(a)[EXT4].sum())}
                    for s, (a, b, c) in SPLITS.items()}).T.to_string())

IDS_CACHE = {}
def get_ids(name):
    if name not in IDS_CACHE:
        tok = AutoTokenizer.from_pretrained(name)
        IDS_CACHE[name] = (tok, tok(TEXTS, truncation=True, max_length=CFG["MAX_LEN"])["input_ids"],
                           tok(EXT_TEXTS, truncation=True, max_length=CFG["MAX_LEN"])["input_ids"], tok.pad_token_id)
    return IDS_CACHE[name]

def make_batches(ids, order, bs, pad_id):
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]; m = max(max(len(ids[j]) for j in idx), 1)
        inp = np.full((len(idx), m), pad_id, dtype=np.int64); att = np.zeros((len(idx), m), dtype=np.int64)
        for r, j in enumerate(idx):
            inp[r, :len(ids[j])] = ids[j]; att[r, :len(ids[j])] = 1
        yield idx, torch.as_tensor(inp, device=DEVICE), torch.as_tensor(att, device=DEVICE)

def call_logits(m, inp, att):
    r = m(input_ids=inp, attention_mask=att); return r.logits if hasattr(r, "logits") else r

@torch.no_grad()
def predict_logits(model, ids, pad_id, bs=256):
    model.eval(); order = np.argsort([len(x) for x in ids]); out = np.zeros((len(ids), K), np.float32)
    for idx, inp, att in make_batches(ids, order, bs, pad_id):
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            out[idx] = call_logits(model, inp, att).float().cpu().numpy()
    return out

@torch.no_grad()
def context_vectors(encoder, ids, pad_id, bs=256):
    encoder.eval(); order = np.argsort([len(x) for x in ids]); out = np.zeros((len(ids), encoder.config.hidden_size), np.float32)
    for idx, inp, att in make_batches(ids, order, bs, pad_id):
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            h = torch.stack(encoder(input_ids=inp, attention_mask=att, output_hidden_states=True).hidden_states[-4:]).mean(0).float()
        m = att.unsqueeze(-1).float(); out[idx] = (0.5 * ((h * m).sum(1) / m.sum(1).clamp(min=1) + h[:, 0])).cpu().numpy()
    return out

@torch.no_grad()
def mean_pool_vectors(encoder, ids, pad_id, bs=256):
    encoder.eval(); order = np.argsort([len(x) for x in ids]); out = np.zeros((len(ids), encoder.config.hidden_size), np.float32)
    for idx, inp, att in make_batches(ids, order, bs, pad_id):
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            h = encoder(input_ids=inp, attention_mask=att).last_hidden_state.float()
        m = att.unsqueeze(-1).float(); out[idx] = ((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()
    return out

class TransformerBiLSTM(nn.Module):
    # baseline "RoBERTa + BiLSTM": encoder token states -> BiLSTM -> [masked mean ; masked max] -> linear
    def __init__(self, name, hidden):
        super().__init__(); self.enc = AutoModel.from_pretrained(name)
        self.lstm = nn.LSTM(self.enc.config.hidden_size, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.1); self.head = nn.Linear(4 * hidden, K)
    def forward(self, input_ids, attention_mask):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        self.lstm.flatten_parameters(); o, _ = self.lstm(h)
        m = attention_mask.unsqueeze(-1).to(o.dtype)
        mean = (o * m).sum(1) / m.sum(1).clamp(min=1); mx = o.masked_fill(m == 0, -1e4).max(1).values
        return self.head(self.drop(torch.cat([mean, mx], 1)))

def build_model(name, kind):
    # .float(): some checkpoints (e.g. deberta-v3-base) are stored in fp16 and newer transformers keep that dtype;
    # mixed precision needs fp32 master weights (GradScaler refuses fp16 gradients)
    if kind == "bilstm": return TransformerBiLSTM(name, CFG["BILSTM_HIDDEN"]).float()
    return AutoModelForSequenceClassification.from_pretrained(name, num_labels=K, ignore_mismatched_sizes=True).float()

class AmpLogits(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, input_ids, attention_mask):
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            return call_logits(self.m, input_ids, attention_mask).float()

def finetune(name, kind, ids, pad, tr, va, seed, tag):
    set_seed(seed); model = build_model(name, kind).to(DEVICE)
    fwd = AmpLogits(model); fwd = nn.DataParallel(fwd) if N_GPU > 1 else fwd
    nd = ["bias", "LayerNorm.weight", "layer_norm.weight", "LayerNorm.bias"]
    opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if not any(x in n for x in nd)], "weight_decay": CFG["FT_WD"]},
                             {"params": [p for n, p in model.named_parameters() if any(x in n for x in nd)], "weight_decay": 0.0}], lr=CFG["FT_LR"])
    bs, epochs = CFG["FT_BATCH"], CFG["FT_MAX_EPOCHS"]; steps = epochs * math.ceil(len(tr) / bs)
    sched = get_linear_schedule_with_warmup(opt, int(CFG["FT_WARMUP"] * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    ylab = torch.as_tensor(y_all, device=DEVICE); rng = np.random.default_rng(seed)
    hist, best_f1, best_state, best_ep, t_start = [], -1.0, None, 1, time.time()
    val_ids = [ids[j] for j in va]
    for ep in range(1, epochs + 1):
        fwd.train(); t0 = time.time(); tl, nb = 0.0, 0
        for idx, inp, att in make_batches(ids, rng.permutation(tr), bs, pad):
            loss = F.cross_entropy(fwd(inp, att), ylab[idx])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item(); nb += 1
        pv = predict_logits(model, val_ids, pad).argmax(1); mv = compute_metrics(y_all[va], pv)
        hist.append({"epoch": ep, "train_loss": tl / max(nb, 1), "val_macro_f1": mv["macro_f1"], "val_accuracy": mv["accuracy"],
                     "minutes": round((time.time() - t0) / 60, 2)})
        print(f"  [{tag}] epoch {ep}: train loss {hist[-1]['train_loss']:.4f} | val macro-F1 {mv['macro_f1']:.4f} | {hist[-1]['minutes']} min", flush=True)
        if mv["macro_f1"] > best_f1:
            best_f1, best_ep = mv["macro_f1"], ep; best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval(); del fwd, opt, best_state; free_gpu()
    return model, {"history": hist, "best_epoch": best_ep, "best_val_macro_f1": best_f1, "seconds": time.time() - t_start}

class VAE(nn.Module):
    def __init__(self, d_in=768, d_lat=64, drop=0.1):
        super().__init__()
        blk = lambda a, b: [nn.Linear(a, b), nn.BatchNorm1d(b), nn.LeakyReLU(0.2), nn.Dropout(drop)]
        self.enc = nn.Sequential(*blk(d_in, 512), *blk(512, 256))
        self.mu, self.logvar = nn.Linear(256, d_lat), nn.Linear(256, d_lat)
        self.dec = nn.Sequential(*blk(d_lat, 256), *blk(256, 512), nn.Linear(512, d_in))
    def encode(self, x):
        h = self.enc(x); return self.mu(h), self.logvar(h)
    def forward(self, x):
        mu, lv = self.encode(x); return self.dec(mu + torch.randn_like(mu) * torch.exp(0.5 * lv)), mu, lv

def vae_loss(x, xr, mu, lv, beta):
    recon = ((xr - x) ** 2).sum(1).mean(); kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
    return recon + beta * kl, recon, kl

def fit_vae(Xtr, Xva, seed):
    set_seed(seed); Xtr_t, Xva_t = to_t(Xtr), to_t(Xva)
    model = VAE(Xtr.shape[1], CFG["LATENT"], CFG["VAE_DROPOUT"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["VAE_LR"]); n, bs, hist = len(Xtr_t), CFG["VAE_BATCH"], []
    for ep in range(1, CFG["VAE_EPOCHS"] + 1):
        model.train(); perm = torch.randperm(n, device=DEVICE); acc = np.zeros(3); seen = 0
        for i in range(0, n, bs):
            xb = Xtr_t[perm[i:i + bs]]
            if len(xb) < 2: continue
            xr, mu, lv = model(xb); loss, rec, kl = vae_loss(xb, xr, mu, lv, CFG["VAE_BETA"])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            acc += np.array([loss.item(), rec.item(), kl.item()]) * len(xb); seen += len(xb)
        model.eval()
        with torch.no_grad():
            xr, mu, lv = model(Xva_t); l, r, k = vae_loss(Xva_t, xr, mu, lv, CFG["VAE_BETA"])
        hist.append({"epoch": ep, "train_total": acc[0] / seen, "train_recon": acc[1] / seen, "train_kl": acc[2] / seen,
                     "val_total": l.item(), "val_recon": r.item(), "val_kl": k.item()})
    return model, hist

@torch.no_grad()
def encode_mu(model, X):
    model.eval()
    return np.concatenate([model.encode(to_t(X[i:i + 4096]))[0].cpu().numpy() for i in range(0, len(X), 4096)]).astype(np.float32)

class ResDNN(nn.Module):
    def __init__(self, d_in, n_cls=4):
        super().__init__()
        self.bn, self.d0 = nn.BatchNorm1d(d_in), nn.Dropout(0.3)
        self.l1, self.d1 = nn.Linear(d_in, 512), nn.Dropout(0.5)
        self.l2, self.p1, self.d2 = nn.Linear(512, 256), nn.Linear(d_in, 256), nn.Dropout(0.4)
        self.l3, self.p2, self.d3 = nn.Linear(256, 128), nn.Linear(512, 128), nn.Dropout(0.3)
        self.out = nn.Linear(128, n_cls); self.silu, self.mish = nn.SiLU(), nn.Mish()
        for m in self.modules():
            if isinstance(m, nn.Linear): nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)
    def forward(self, x):
        x0 = self.d0(self.bn(x)); h1 = self.d1(self.silu(self.l1(x0)))
        h2 = self.d2(self.silu(self.l2(h1) + self.p1(x0))); h3 = self.d3(self.mish(self.l3(h2) + self.p2(h1)))
        return self.out(h3)

@torch.no_grad()
def predict_proba(model, X):
    model.eval(); return np.concatenate([F.softmax(model(to_t(X[i:i + 8192])), 1).cpu().numpy() for i in range(0, len(X), 8192)])

def fit_dnn(Xtr, ytr, Xva, yva, seed):
    set_seed(seed); Xtr_t, ytr_t = to_t(Xtr), to_t(ytr, torch.long)
    model = ResDNN(Xtr.shape[1], K).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["DNN_LR"], weight_decay=CFG["DNN_WD"])
    n, bs = len(Xtr_t), CFG["DNN_BATCH"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=CFG["DNN_LR"], epochs=CFG["DNN_MAX_EPOCHS"], steps_per_epoch=math.ceil(n / bs))
    eps, alpha, rng = CFG["LABEL_SMOOTHING"], CFG["MIXUP_ALPHA"], np.random.default_rng(seed)
    best_f1, best_state, best_ep, bad, hist = -1.0, None, 0, 0, []
    for ep in range(1, CFG["DNN_MAX_EPOCHS"] + 1):
        model.train(); perm = torch.randperm(n, device=DEVICE); tl, seen = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2: continue
            xb, yb = Xtr_t[idx], F.one_hot(ytr_t[idx], K).float()
            lam = float(rng.beta(alpha, alpha)); sh = torch.randperm(len(idx), device=DEVICE)
            xb = lam * xb + (1 - lam) * xb[sh]; yb = (lam * yb + (1 - lam) * yb[sh]) * (1 - eps) + eps / K
            loss = -(yb * F.log_softmax(model(xb), 1)).sum(1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(idx); seen += len(idx)
        m = compute_metrics(yva, predict_proba(model, Xva).argmax(1))
        hist.append({"epoch": ep, "train_loss": tl / seen, "val_macro_f1": m["macro_f1"]})
        if m["macro_f1"] > best_f1 + 1e-9: best_f1, best_ep, bad, best_state = m["macro_f1"], ep, 0, copy.deepcopy(model.state_dict())
        else: bad += 1
        if bad >= CFG["PATIENCE"]: break
    model.load_state_dict(best_state); model.eval()
    return model, {"best_epoch": best_ep, "epochs_run": len(hist), "best_val_macro_f1": best_f1}

RUNS_PATH, IG_PATH, COMP_PATH = WORK / "results" / "runs.jsonl", WORK / "results" / "ig.jsonl", WORK / "results" / "compression.jsonl"
FT_HIST_PATH = WORK / "results" / "finetune_histories.jsonl"
slug = lambda s: re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")

def record(track, model, seed, p_val, p_test, p_ext, **extra):
    tr, va, te = SPLITS[seed]; seen = seen_in_train(tr)
    pt, pe = p_test.argmax(1), p_ext.argmax(1); p4, s4 = pe[EXT4], seen[EXT4]
    row = {"track": track, "model": model, "seed": seed,
           "val": compute_metrics(y_all[va], p_val.argmax(1)),
           "test": compute_metrics(y_all[te], pt, p_test), "test_per_class_f1": per_class_f1(y_all[te], pt),
           "ext4": compute_metrics(EXT_Y4, p4, p_ext[EXT4]), "ext4_per_class_f1": per_class_f1(EXT_Y4, p4),
           "ext4_acc_unseen": float((p4[~s4] == EXT_Y4[~s4]).mean()), "ext4_n_unseen": int((~s4).sum()),
           "ext_bin": binary_view(EXT_YBIN, pe), **extra}
    np.savez_compressed(WORK / "preds" / f"{track}__{slug(model)}__s{seed}.npz", test_idx=te,
                        test_proba=p_test.astype(np.float32), ext_proba=p_ext.astype(np.float32))
    append_jsonl(row, RUNS_PATH)
    print(f"  {track:<8} {model:<26} s{seed} | val F1 {row['val']['macro_f1']:.4f} | test acc {row['test']['accuracy']:.4f} "
          f"F1 {row['test']['macro_f1']:.4f} | ext4 acc {row['ext4']['accuracy']:.4f} F1 {row['ext4']['macro_f1']:.4f} "
          f"| unseen {row['ext4_acc_unseen']:.4f}", flush=True)
    return row

class ContextReps:
    def __init__(self, ctx, ext_ctx, seed):
        tr, va, _ = SPLITS[seed]; self.info = {}
        t0 = time.time(); self.scaler = StandardScaler().fit(ctx[tr])
        c, ce = self.scaler.transform(ctx).astype(np.float32), self.scaler.transform(ext_ctx).astype(np.float32)
        self.prim, self.ext = {"raw": c}, {"raw": ce}; self.info["scale_seconds"] = time.time() - t0
        t0 = time.time(); self.pca = PCA(n_components=CFG["LATENT"], random_state=seed).fit(c[tr])
        self.prim["pca"], self.ext["pca"] = self.pca.transform(c).astype(np.float32), self.pca.transform(ce).astype(np.float32)
        self.info.update(pca_seconds=time.time() - t0, pca_explained_variance=float(self.pca.explained_variance_ratio_.sum()))
        t0 = time.time(); self.vae, self.vae_hist = fit_vae(c[tr], c[va], seed)
        self.prim["vae"], self.ext["vae"] = encode_mu(self.vae, c), encode_mu(self.vae, ce)
        self.info.update(vae_seconds=time.time() - t0, vae_active_dims=int((self.prim["vae"][tr].var(0) > 0.01).sum()),
                         vae_loss_first=self.vae_hist[0]["train_total"], vae_loss_last=self.vae_hist[-1]["train_total"])
        with torch.no_grad():
            rec_v = self.vae.dec(to_t(self.prim["vae"][va])).cpu().numpy()
        rec_p = self.pca.inverse_transform(self.prim["pca"][va]); xv = c[va]; ss = ((xv - xv.mean(0)) ** 2).sum()
        self.info.update(vae_val_r2=float(1 - ((rec_v - xv) ** 2).sum() / ss), pca_val_r2=float(1 - ((rec_p - xv) ** 2).sum() / ss))
        self.compressor_params = {"vae": count_params(self.vae), "pca": int(self.pca.components_.size + self.pca.mean_.size), "raw": 0, None: 0}
    def transform(self, raw, kind):
        c = self.scaler.transform(raw).astype(np.float32)
        return c if kind == "raw" else self.pca.transform(c).astype(np.float32) if kind == "pca" else encode_mu(self.vae, c)

def fuse(rep, emo, sent, spec):
    ctx_kind, use_emo, use_sent = spec
    parts = ([rep] if ctx_kind is not None else []) + ([emo] if use_emo else []) + ([sent[:, 3:4]] if use_sent else [])
    return np.concatenate(parts, axis=1).astype(np.float32)

def feature_types(spec):
    ctx_kind, use_emo, use_sent = spec
    n = 0 if ctx_kind is None else (768 if ctx_kind == "raw" else CFG["LATENT"])
    return (["context"] * n + ["emotion"] * (28 if use_emo else 0) + ["sentiment"] * (1 if use_sent else 0),
            [f"{ctx_kind}_{i}" for i in range(n)] + (EMO_NAMES if use_emo else []) + (["sentiment_polarity"] if use_sent else []))

def integrated_gradients(track, seed, variant, dnn, S_test, spec):
    _, _, te = SPLITS[seed]; rng = np.random.default_rng(seed); yt = y_all[te]
    pos = np.concatenate([rng.choice(np.where(yt == c)[0], min(CFG["IG_PER_CLASS"], int((yt == c).sum())), replace=False) for c in range(K)])
    x = to_t(S_test[pos]); dnn.eval()
    with torch.no_grad(): pred = dnn(x).argmax(1)
    attr, delta = IntegratedGradients(dnn).attribute(x, baselines=torch.zeros_like(x), target=pred, n_steps=CFG["IG_STEPS"],
                                                     internal_batch_size=4096, return_convergence_delta=True)
    A, pred = attr.detach().cpu().numpy(), pred.cpu().numpy(); types, names = feature_types(spec); types = np.array(types)
    mabs = np.abs(A).mean(0); named = types != "context"
    out = {"track": track, "seed": seed, "variant": variant, "n": int(len(pos)), "delta_mean_abs": float(np.abs(delta.cpu().numpy()).mean()),
           "share_by_type": {t: float(mabs[types == t].sum() / mabs.sum()) for t in ["context", "emotion", "sentiment"] if (types == t).any()},
           "named_features": [n for n, k in zip(names, named) if k],
           "named_signed_mean_by_pred_class": {CLASSES[c]: A[pred == c][:, named].mean(0).tolist() for c in range(K) if (pred == c).any()},
           "named_mean_abs_by_pred_class": {CLASSES[c]: np.abs(A[pred == c][:, named]).mean(0).tolist() for c in range(K) if (pred == c).any()}}
    append_jsonl(out, IG_PATH)

CURRENT = {}   # models of the most recent seed, used by occlusion
def run_variants(track, seed, ctx, ext_ctx):
    tr, va, te = SPLITS[seed]
    with Timer(f"{track}_s{seed}_compression"):
        reps = ContextReps(ctx, ext_ctx, seed)
    append_jsonl({"track": track, "seed": seed, **reps.info, "vae_history": reps.vae_hist}, COMP_PATH)
    print(f"  compression s{seed}: VAE active dims {reps.info['vae_active_dims']}/64, val R2 VAE {reps.info['vae_val_r2']:.3f} vs PCA {reps.info['pca_val_r2']:.3f}", flush=True)
    CURRENT.clear(); CURRENT["reps"] = reps
    for v in RUN_ORDER:
        spec = VARIANTS[v.replace("LR_", "")]; ck = spec[0]
        Xall = fuse(reps.prim.get(ck), emo_raw, sent_raw, spec); Xext = fuse(reps.ext.get(ck), ext_emo, ext_sent, spec)
        fsc = StandardScaler().fit(Xall[tr]); S = lambda X: fsc.transform(X).astype(np.float32)
        Str, Sva, Ste, Sext = S(Xall[tr]), S(Xall[va]), S(Xall[te]), S(Xext)
        t0 = time.time()
        if v.startswith("LR_"):
            clf = LogisticRegression(C=CFG["LR_C"], max_iter=CFG["LR_MAX_ITER"], random_state=seed).fit(Str, y_all[tr])
            prob = clf.predict_proba; params = int(clf.coef_.size + clf.intercept_.size); info = {}
        else:
            clf, info = fit_dnn(Str, y_all[tr], Sva, y_all[va], seed)
            prob = lambda X: predict_proba(clf, X); params = count_params(clf)
        train_s = time.time() - t0
        sync(); t1 = time.time()   # inference from the cached 768-d vector: compression + fusion + scaling + classifier
        rep_te = reps.transform(ctx[te], ck) if ck is not None else None
        p_test = prob(S(fuse(rep_te, emo_raw[te], sent_raw[te], spec))); sync()
        infer = 1e3 * (time.time() - t1) / len(te) * 1000
        record(track, v, seed, prob(Sva), p_test, prob(Sext), dim=int(Xall.shape[1]), params=params,
               compressor_params=reps.compressor_params[ck], train_seconds=train_s,
               compression_seconds={"vae": reps.info["vae_seconds"], "pca": reps.info["pca_seconds"], "raw": 0.0, None: 0.0}[ck],
               infer_ms_per_1000=infer, **info)
        if v in CFG["IG_VARIANTS"]:
            integrated_gradients(track, seed, v, clf, Ste, spec)
        CURRENT[v] = (fsc, clf)
    return reps

def select_proposed(track):
    # proposal: the variant with the best MEAN VALIDATION macro-F1 over seeds (test never used)
    rows = [r for r in read_jsonl(RUNS_PATH) if r["track"] == track and r["model"] in VARIANTS]
    s = pd.DataFrame([{"model": r["model"], "f1": r["val"]["macro_f1"]} for r in rows]).groupby("model")["f1"].mean()
    return s.idxmax(), s.round(5).to_dict()

import shutil
if not DEBUG:
    if IS_KAGGLE:
        hits = [p for p in glob.glob("/kaggle/input/**/results/runs.jsonl", recursive=True) if CFG["PREV_RUN"] in p and "debug" not in p]
    else:
        hits = [str(Path(os.environ.get("CB_ROOT", ".")) / "data" / "ablation_run" / "results" / "runs.jsonl")]
    assert hits and Path(hits[0]).exists(), "Attach the output of muhammadfaizanrizwan/emotion-aware-ablation (Add Input -> Notebooks)"
    PREV = Path(hits[0]).parent.parent; print("previous run:", PREV)
    prev_rows = [r for r in read_jsonl(PREV / "results" / "runs.jsonl") if r["track"] in ("ft", "baseline")]
    for r in prev_rows: append_jsonl(r, RUNS_PATH)
    n = 0
    for f in glob.glob(str(PREV / "preds" / "*.npz")):
        if Path(f).name.split("__")[0] in ("ft", "baseline"): shutil.copy(f, WORK / "preds"); n += 1
    print(f"copied {len(prev_rows)} result rows and {n} prediction files")
    # same splits => same test rows (checked again per comparison)
    for s in CFG["SEEDS"]:
        assert np.array_equal(np.load(WORK / "preds" / f"ft__V1__s{s}.npz")["test_idx"], SPLITS[s][2]), f"seed {s}: test rows differ from the ablation run"
    print("test rows identical to the ablation run for all seeds")
else:
    if IS_KAGGLE:   # read-only check that the full run's input is attached and readable (rows are not used in DEBUG)
        hits = [p for p in glob.glob("/kaggle/input/**/results/runs.jsonl", recursive=True) if CFG["PREV_RUN"] in p and "debug" not in p]
        print("previous-run input found:", hits[:1])
        if hits:
            P0 = Path(hits[0]).parent.parent; rows0 = read_jsonl(hits[0]); npz0 = sorted(glob.glob(str(P0 / "preds" / "ft__V1__s*.npz")))
            print(f"  {len(rows0)} rows, tracks {sorted({r['track'] for r in rows0})}, ft V1 preds {len(npz0)}, "
                  f"test rows per seed {len(np.load(npz0[0])['test_idx']) if npz0 else 'n/a'}")
    tok0, ids0_p, ids0_e, pad0 = get_ids(CFG["CTX_MODEL"])
    for seed in CFG["SEEDS"]:
        tr, va, te = SPLITS[seed]
        m0, fh0 = finetune(CFG["CTX_MODEL"], "seqcls", ids0_p, pad0, tr, va, seed, f"debug roberta s{seed}")
        lp, le = predict_logits(m0, ids0_p, pad0), predict_logits(m0, ids0_e, pad0)
        record("baseline", "RoBERTa (fine-tuned)", seed, softmax_np(lp[va]), softmax_np(lp[te]), softmax_np(le), params=count_params(m0))
        run_variants("ft", seed, context_vectors(m0.base_model, ids0_p, pad0), context_vectors(m0.base_model, ids0_e, pad0))
        del m0; free_gpu()

tokD, idsD_p, idsD_e, padD = get_ids(CFG["DOMAIN_MODEL"])
for seed in CFG["SEEDS"]:
    tr, va, te = SPLITS[seed]; print(f"\n=== {CFG['DOMAIN_TAG']}, seed {seed}", flush=True)
    with Timer(f"dom_s{seed}_finetune"):
        model, fh = finetune(CFG["DOMAIN_MODEL"], "seqcls", idsD_p, padD, tr, va, seed, f"{CFG['DOMAIN_TAG']} s{seed}")
    append_jsonl({"model": DOM_HEAD, "seed": seed, **fh}, FT_HIST_PATH)
    with Timer(f"dom_s{seed}_extract"):
        lp, le = predict_logits(model, idsD_p, padD), predict_logits(model, idsD_e, padD)
        t1 = time.time(); _ = predict_logits(model, [idsD_p[j] for j in te], padD); sync(); inf = 1e6 * (time.time() - t1) / len(te)
        record(DT, DOM_HEAD, seed, softmax_np(lp[va]), softmax_np(lp[te]), softmax_np(le),
               params=count_params(model), train_seconds=fh["seconds"], infer_ms_per_1000=inf, best_epoch=fh["best_epoch"])
        ctx, ext_ctx = context_vectors(model.base_model, idsD_p, padD), context_vectors(model.base_model, idsD_e, padD)
    with Timer(f"dom_s{seed}_variants"):
        run_variants(DT, seed, ctx, ext_ctx)
    del model, ctx, ext_ctx; free_gpu()

# proposed model: best MEAN VALIDATION macro-F1 over seeds among this notebook's candidates (test never used)
cand = pd.DataFrame([{"model": r["model"], "seed": r["seed"], "f1": r["val"]["macro_f1"]} for r in read_jsonl(RUNS_PATH) if r["track"] == DT])
val_means = cand.groupby("model")["f1"].mean().sort_values(ascending=False)
PROP = val_means.index[0]
save_json({"proposed": PROP, "track": DT, "mean_val_macro_f1": val_means.round(5).to_dict()}, WORK / "results" / "proposed_selection.json")
print("\nMean validation macro-F1:\n" + val_means.round(5).to_string() + f"\n-> proposed (chosen on validation): {DT} {PROP}")

def flat(r):
    return {"track": r["track"], "model": r["model"], "seed": r["seed"], "val_macro_f1": r["val"]["macro_f1"],
            "test_accuracy": r["test"]["accuracy"], "test_macro_f1": r["test"]["macro_f1"], "test_weighted_f1": r["test"]["weighted_f1"],
            "test_auc": r["test"].get("macro_auc_ovr"), "ext4_accuracy": r["ext4"]["accuracy"], "ext4_macro_f1": r["ext4"]["macro_f1"],
            "ext4_acc_unseen": r["ext4_acc_unseen"], "extbin_macro_f1": r["ext_bin"]["macro_f1"], "extbin_bullying_recall": r["ext_bin"]["bullying_recall"],
            "dim": r.get("dim"), "params": r.get("params"), "compressor_params": r.get("compressor_params", 0), "train_seconds": r.get("train_seconds"),
            "compression_seconds": r.get("compression_seconds", 0.0), "infer_ms_per_1000": r.get("infer_ms_per_1000"),
            **{f"test_f1_{c}": r["test_per_class_f1"][i] for i, c in enumerate(CLASSES)},
            **{f"ext4_f1_{c}": r["ext4_per_class_f1"][i] for i, c in enumerate(CLASSES)}}

RUNS = pd.DataFrame([flat(r) for r in read_jsonl(RUNS_PATH)]).drop_duplicates(["track", "model", "seed"], keep="last")
RUNS.to_csv(WORK / "results" / "runs_flat.csv", index=False)
METRICS = ["test_macro_f1", "test_accuracy", "test_auc", "ext4_macro_f1", "ext4_accuracy", "ext4_acc_unseen", "extbin_macro_f1"]

def tci(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2: return (float(x.mean()), float("nan"), float("nan"), float("nan"))
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n); return (float(x.mean()), float(x.std(ddof=1)), float(x.mean() - h), float(x.mean() + h))

summ = []
for (track, model), g in RUNS.groupby(["track", "model"], sort=False):
    row = {"track": track, "model": model, "description": VARIANT_DESC.get(model, ""), "n_seeds": len(g)}
    for m in METRICS:
        mu, sd, lo, hi = tci(g[m].dropna()) if g[m].notna().any() else (np.nan,) * 4
        row.update({f"{m}_mean": mu, f"{m}_sd": sd});
        if m == "test_macro_f1": row.update(test_macro_f1_ci_lo=lo, test_macro_f1_ci_hi=hi)
    for m in ["val_macro_f1", "dim", "params", "compressor_params", "train_seconds", "compression_seconds", "infer_ms_per_1000"]:
        row[m] = float(g[m].mean()) if g[m].notna().any() else np.nan
    summ.append(row)
SUMMARY = pd.DataFrame(summ); SUMMARY.to_csv(WORK / "results" / "summary_by_model.csv", index=False)

def load_pred(track, model, seed):
    p = WORK / "preds" / f"{track}__{slug(model)}__s{seed}.npz"
    return np.load(p) if p.exists() else None

def mcnemar_p(y, pa, pb):
    a, b = (pa == y), (pb == y); n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    if n01 + n10 == 0: return 1.0
    return float(mcnemar([[0, n01], [n10, 0]], exact=(n01 + n10) < 25, correction=True).pvalue)

def paired(track_a, a, track_b, b, metric):
    A = RUNS[(RUNS.track == track_a) & (RUNS.model == a)].set_index("seed")[metric]
    B = RUNS[(RUNS.track == track_b) & (RUNS.model == b)].set_index("seed")[metric]
    common = sorted(set(A.index) & set(B.index)); d = (A[common] - B[common]).to_numpy(); n = len(d)
    out = {"n_seeds": n, "mean_diff": float(d.mean()) if n else np.nan, "sd_diff": float(d.std(ddof=1)) if n > 1 else np.nan}
    if n > 1 and d.std(ddof=1) > 0:
        se = d.std(ddof=1) / np.sqrt(n); out["t_p"] = float(stats.ttest_rel(A[common], B[common]).pvalue)
        m = CFG["TOST_MARGIN"]; out["tost_p"] = float(max(1 - stats.t.cdf((d.mean() + m) / se, n - 1), stats.t.cdf((d.mean() - m) / se, n - 1)))
    else:
        out.update(t_p=np.nan, tost_p=np.nan)
    if metric == "test_macro_f1":
        ps, cis = [], []
        for s in common:
            pa_, pb_ = load_pred(track_a, a, s), load_pred(track_b, b, s)
            if pa_ is None or pb_ is None: continue
            te = pa_["test_idx"]; assert np.array_equal(te, pb_["test_idx"])
            ya, xa, xb = y_all[te], pa_["test_proba"].argmax(1), pb_["test_proba"].argmax(1)
            ps.append(mcnemar_p(ya, xa, xb))
            if s == common[0]: cis = paired_bootstrap_diff(ya, xa, xb, CFG["N_BOOT"], s)
        out.update(mcnemar_p_per_seed=[round(p, 5) for p in ps], mcnemar_n_sig=int(sum(p < 0.05 for p in ps)),
                   boot_ci_diff_first_seed=[round(c, 5) for c in cis])
    return out

comp = []
for track in RUNS.track.unique():
    if track == "baseline": continue
    others = [m for m in RUN_ORDER if m != "V1" and ((RUNS.track == track) & (RUNS.model == m)).any()]
    extra = [("baseline", "RoBERTa (fine-tuned)")] if track == "ft" else []
    for metric in ["test_macro_f1", "ext4_macro_f1"]:
        block = [{"track": track, "metric": metric, "model": m, "vs": "V1", **paired(track, m, track, "V1", metric)} for m in others]
        block += [{"track": track, "metric": metric, "model": f"{bm} [baseline]", "vs": "V1", **paired(bt, bm, track, "V1", metric)} for bt, bm in extra]
        ps = [r["t_p"] for r in block]; ok = [i for i, p in enumerate(ps) if not np.isnan(p)]
        if ok:
            adj = multipletests([ps[i] for i in ok], method="holm")[1]
            for i, a_ in zip(ok, adj): block[i]["t_p_holm"] = float(a_)
        comp += block
VS_BASE = pd.DataFrame(comp); VS_BASE.to_csv(WORK / "results" / "paired_vs_V1.csv", index=False)

refs = [("ft", "V1", "Base model V1 (roberta-base + VAE + emotion + sentiment)"),
        ("baseline", "RoBERTa (fine-tuned)", "RoBERTa-base fine-tuned (classifier alone)")]
refs += [("baseline", m, m) for m in RUNS[RUNS.track == "baseline"].model.unique() if m != "RoBERTa (fine-tuned)"]
refs += [(DT, "V1", f"{CFG['DOMAIN_TAG']} + V1 head (same encoder, hybrid features)")] if PROP != "V1" else []
refs += [(DT, DOM_HEAD, f"{CFG['DOMAIN_TAG']} classifier alone")] if PROP != DOM_HEAD else []
VS = []
for metric in ["test_macro_f1", "test_accuracy", "ext4_macro_f1", "ext4_acc_unseen"]:
    block = [{"proposed": f"{DT} {PROP}", "reference": lab, "metric": metric, **paired(DT, PROP, t, m, metric)}
             for t, m, lab in refs if ((RUNS.track == t) & (RUNS.model == m)).any()]
    ok = [i for i, r in enumerate(block) if not np.isnan(r["t_p"])]
    if ok:
        for i, a_ in zip(ok, multipletests([block[i]["t_p"] for i in ok], method="holm")[1]): block[i]["t_p_holm"] = float(a_)
    VS += block
VS = pd.DataFrame(VS); VS.to_csv(WORK / "results" / "proposed_vs_references.csv", index=False)
cols = ["reference", "metric", "n_seeds", "mean_diff", "sd_diff", "t_p", "t_p_holm", "tost_p", "mcnemar_n_sig", "boot_ci_diff_first_seed"]
with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
    print(f"Proposed ({DT} {PROP}) minus reference (positive = proposed better):")
    print(VS[[c for c in cols if c in VS]].round(5).to_string(index=False))

def pick(track, model):
    g = SUMMARY[(SUMMARY.track == track) & (SUMMARY.model == model)]
    return None if g.empty else g.iloc[0]
f4 = lambda m, s=None: "-" if m is None or (isinstance(m, float) and np.isnan(m)) else (f"{m:.4f}" if s is None or np.isnan(s) else f"{m:.4f} +/- {s:.4f}")
rows = [{"Model": "Reported in base paper (Musembi et al. 2026)", "Seeds": "1 split", "Test acc": f4(REPORTED_IN_PAPER["test_accuracy"]),
         "Test macro-F1": f4(REPORTED_IN_PAPER["test_macro_f1"]), "Ext acc": f4(REPORTED_IN_PAPER["ext4_accuracy"]),
         "Ext macro-F1": f4(REPORTED_IN_PAPER["ext4_macro_f1"]), "Ext acc (unseen)": "-"}]
entries = [(DT, PROP, f"Proposed: {CFG['DOMAIN_TAG']} {PROP} (chosen on validation)")]
entries += [(t, m, lab) for t, m, lab in refs]
entries += [(DT, m, f"{CFG['DOMAIN_TAG']} {m}") for m in RUNS[RUNS.track == DT].model.unique() if m != PROP]
seen_tm = set()
for track, model, label in entries:
    if (track, model) in seen_tm: continue      # keep the first (most descriptive) label of each model
    seen_tm.add((track, model)); r = pick(track, model)
    if r is None: continue
    rows.append({"Model": label, "Seeds": int(r["n_seeds"]), "Test acc": f4(r["test_accuracy_mean"], r["test_accuracy_sd"]),
                 "Test macro-F1": f4(r["test_macro_f1_mean"], r["test_macro_f1_sd"]), "Ext acc": f4(r["ext4_accuracy_mean"], r["ext4_accuracy_sd"]),
                 "Ext macro-F1": f4(r["ext4_macro_f1_mean"], r["ext4_macro_f1_sd"]), "Ext acc (unseen)": f4(r["ext4_acc_unseen_mean"])})
MAIN = pd.DataFrame(rows); MAIN.to_csv(WORK / "results" / "summary_main.csv", index=False)
with pd.option_context("display.width", 250, "display.max_colwidth", 70): print(MAIN.to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
show_m = [(DT, PROP, "Proposed"), ("ft", "V1", "Base V1"), ("baseline", "RoBERTa (fine-tuned)", "RoBERTa FT")] + \
         [("baseline", m, m.replace(" (fine-tuned)", "")) for m in RUNS[RUNS.track == "baseline"].model.unique() if m != "RoBERTa (fine-tuned)"]
for a, metric, title in [(ax[0], "test_macro_f1", "Internal test macro-F1"), (ax[1], "ext4_macro_f1", "External (4 classes) macro-F1")]:
    vals = [(lab, pick(t, m)) for t, m, lab in show_m if pick(t, m) is not None]
    a.bar(range(len(vals)), [r[f"{metric}_mean"] for _, r in vals], yerr=[np.nan_to_num(r[f"{metric}_sd"]) for _, r in vals], capsize=3,
          color=["#2e86ab"] + ["#9aa5b1"] * (len(vals) - 1))
    a.set_xticks(range(len(vals))); a.set_xticklabels([l for l, _ in vals], rotation=30, ha="right", fontsize=8); a.set_title(title)
    lo = min(r[f"{metric}_mean"] for _, r in vals); a.set_ylim(max(0, lo - 0.03), min(1, max(r[f"{metric}_mean"] for _, r in vals) + 0.02)); a.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(WORK / "figures" / "proposed_vs_references.png", dpi=150); plt.show(); plt.close(fig)
print("\nRuntime per stage (s):"); [print(f"  {k:<32} {v}") for k, v in TIMINGS.items()]
print("Done.")

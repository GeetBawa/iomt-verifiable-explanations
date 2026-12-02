"""Shared utilities for the leakage-controlled, explainable IoMT attack detection experiments."""
import re, os, glob, time, json, pickle, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

warnings.filterwarnings("ignore")
SEED = 42
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("IOMT_DATA_DIR", BASE / "data"))
RES = str(BASE / "results")
FIG_DIR = str(BASE / "figures")
os.makedirs(RES, exist_ok=True)


def find_data(patterns, what):
    for pat in patterns:
        hits = sorted(glob.glob(str(DATA_DIR / pat)))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{what} not found in {DATA_DIR}. See data/README.md for download instructions.")


def wustl_path():
    return find_data(["wustl-ehms-2020*.csv", "*WUSTL*EHMS*.csv"], "WUSTL-EHMS-2020 CSV")


def ecu_path():
    return find_data(["ECU*IoHT*.xlsx", "ECU*IoHT*.csv"], "ECU-IoHT file")


ECU_CACHE = os.path.join(RES, "ecu_cache.pkl")


# ----------------------------------------------------------------------------- data
class Data:
    """Container: X (all columns, numeric), y (int), classes, named feature groups."""
    def __init__(self, name, X, y, classes, groups, order):
        self.name, self.X, self.y, self.classes, self.groups, self.order = name, X, y, classes, groups, order


def load_wustl():
    df = pd.read_csv(wustl_path())
    classes = ["Normal", "Spoofing", "Data Alteration"]
    y = df["Attack Category"].map({"normal": 0, "Spoofing": 1, "Data Alteration": 2}).values
    X = df.drop(columns=["Attack Category", "Label"]).copy()
    cats = ["Dir", "Flgs", "SrcAddr", "DstAddr", "Sport", "SrcMac", "DstMac"]
    for c in cats:
        X[c] = pd.factorize(X[c].astype(str))[0]
    ids = ["SrcAddr", "DstAddr", "Sport", "SrcMac", "DstMac", "Packet_num"]
    bio = ["Temp", "SpO2", "Pulse_Rate", "SYS", "DIA", "Heart_rate", "Resp_Rate", "ST"]
    free = [c for c in X.columns if c not in ids]
    net = [c for c in free if c not in bio]
    groups = {"naive": list(X.columns), "free": free, "net_only": net, "bio_only": bio, "ids": ids}
    return Data("WUSTL-EHMS-2020", X.astype(float), y, classes, groups, np.arange(len(X)))


_ECU_ANNOT = {"annot_retrans": "Retransmission", "annot_dup_use": "duplicate use", "annot_no_resp": "no response found",
              "annot_dupack": "Dup ACK", "annot_spurious": "Spurious"}


def load_ecu():
    if os.path.exists(ECU_CACHE) and os.path.getmtime(ECU_CACHE) > os.path.getmtime(ecu_path()):
        df = pd.read_pickle(ECU_CACHE)
    else:
        p = ecu_path()
        df = pd.read_csv(p) if p.lower().endswith(".csv") else pd.read_excel(p)
        df.to_pickle(ECU_CACHE)
    classes = ["No Attack", "ARP Spoofing", "DoS Attack", "Nmap Port Scan", "Smurf Attack"]
    y = df["Type of attack"].map({c: i for i, c in enumerate(classes)}).values
    info = df["Info"].astype(str)
    F = pd.DataFrame(index=df.index)
    # header-level features (available from a single packet)
    F["Protocol"] = pd.factorize(df["Protocol"])[0]
    F["Length"] = df["Length"].astype(float)
    for nm in ["SYN", "ACK", "RST", "PSH", "FIN"]:
        F["tcp_" + nm] = info.str.contains(nm, regex=False).astype(int)
    ports = info.str.extract(r"(\d+)\s+>\s+(\d+)")
    F["dst_port"] = pd.to_numeric(ports[1], errors="coerce").fillna(-1)
    F["win"] = pd.to_numeric(info.str.extract(r"Win=(\d+)")[0], errors="coerce").fillna(-1)
    F["tcp_len"] = pd.to_numeric(info.str.extract(r"Len=(\d+)")[0], errors="coerce").fillna(-1)
    F["seq_is0"] = info.str.contains("Seq=0 ", regex=False).astype(int)
    F["ttl"] = pd.to_numeric(info.str.extract(r"ttl=(\d+)")[0], errors="coerce").fillna(-1)
    F["icmp_echo_req"] = info.str.contains("Echo (ping) request", regex=False).astype(int)
    F["icmp_echo_rep"] = info.str.contains("Echo (ping) reply", regex=False).astype(int)
    F["arp_who_has"] = info.str.contains("Who has", regex=False).astype(int)
    F["arp_is_at"] = info.str.contains(" is at ", regex=False).astype(int)
    F["dns_query"] = info.str.contains("Standard query", regex=False).astype(int)
    header = list(F.columns)
    # post-hoc capture annotations (Wireshark expert info) - not available from a single packet in real time
    for k, pat in _ECU_ANNOT.items():
        F[k] = info.str.contains(pat, regex=False).astype(int)
    annot = list(_ECU_ANNOT.keys())
    # identifiers / index fields
    F["No."] = df["No."].astype(float); F["Time"] = df["Time"].astype(float)
    F["Source"] = pd.factorize(df["Source"].astype(str))[0]; F["Destination"] = pd.factorize(df["Destination"].astype(str))[0]
    ids = ["No.", "Time", "Source", "Destination"]
    groups = {"naive": header + annot + ids, "free": header, "free_noproto": [c for c in header if c != "Protocol"],
              "ids": ids, "annot": annot}
    return Data("ECU-IoHT", F.astype(float), y, classes, groups, np.arange(len(F)))


# ----------------------------------------------------------------------------- split protocols
def dedup_mask(D, cols):
    """Keep first occurrence of every identical (feature vector, label). Returns boolean keep mask."""
    key = pd.DataFrame(D.X[cols].values).assign(_y=D.y)
    return ~key.duplicated().values


def random_folds(y, k=5, seed=SEED):
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def blocked_folds(n, k=5, n_chunks=50, gap=None, seed=SEED):
    """Chronological-block CV: contiguous chunks assigned to folds at random; training rows within `gap`
    positions of any test row are purged so that adjacent near-identical records cannot straddle the split."""
    chunk = int(np.ceil(n / n_chunks)); cid = np.arange(n) // chunk
    rng = np.random.RandomState(seed); uniq = np.unique(cid)
    assign = np.empty(len(uniq), int); assign[rng.permutation(len(uniq))] = np.arange(len(uniq)) % k
    fold_of = assign[cid]; gap = max(1, chunk // 10) if gap is None else gap
    out = []
    for f in range(k):
        test = fold_of == f
        near = np.convolve(test.astype(float), np.ones(2 * gap + 1), mode="same") > 0
        out.append((np.where(~near)[0], np.where(test)[0]))
    return out


# ----------------------------------------------------------------------------- models
def signed_log1p(x):
    x = np.asarray(x, float)
    return np.sign(x) * np.log1p(np.abs(x))


def make_model(name, seed=SEED):
    if name == "RF":
        return RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample", n_jobs=1, random_state=seed)
    if name == "HGB":
        return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, class_weight="balanced", random_state=seed)
    if name == "MLP":
        return make_pipeline(FunctionTransformer(signed_log1p), StandardScaler(),
                             MLPClassifier((64, 32), early_stopping=True, max_iter=60, n_iter_no_change=5, random_state=seed))
    raise ValueError(name)


# ----------------------------------------------------------------------------- metrics
def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labs = np.unique(y_true)
    a_t, a_p = y_true != 0, y_pred != 0
    tp = (a_t & a_p).sum(); fp = (~a_t & a_p).sum(); fn = (a_t & ~a_p).sum(); tn = (~a_t & ~a_p).sum()
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return dict(acc=accuracy_score(y_true, y_pred), macro_f1=f1_score(y_true, y_pred, labels=labs, average="macro", zero_division=0),
                att_prec=prec, att_rec=rec, att_f1=2 * prec * rec / max(prec + rec, 1e-12), fpr=fp / max(fp + tn, 1))


def per_class_recall(y_true, y_pred, n_classes):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    with np.errstate(all="ignore"):
        return np.diag(cm) / np.maximum(cm.sum(1), 1), cm

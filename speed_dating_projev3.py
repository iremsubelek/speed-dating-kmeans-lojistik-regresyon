#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VERİ MADENCİLİĞİ PROJESİ
Tanışma Tercihlerine Göre Gruplandırma ve Yeniden Görüşme (Match) Tahmini
Veri: Speed Dating Experiment (Kaggle: annavictoria/speed-dating-experiment)

Araştırma sorusu:
  Herkes için tek bir tahmin modeli kullanmak yerine, kişileri beyan ettikleri
  tercih gruplarına ayırmak "match" tahminini iyileştirir mi?

Kullanım:
  python speed_dating_proje.py --data "Speed Dating Data.csv" --out sonuclar
  (hızlı deneme: --repeats 1)

Metodolojik güvenceler:
  * Veri sızıntısı (leakage) yok: görüşme SONRASI değişkenler (dec, dec_o, like,
    prob, attr_o, match_es, follow-up anketleri vb.) kullanılmaz.
  * Aynı kişi / aynı çift train ve test'e bölünmez: çapraz doğrulama 'wave'
    (etkinlik) bazında gruplanır. (Bir kişi yalnızca tek wave'de bulunur.)
  * Kümeleme her katmanda (fold) SADECE eğitim kişileriyle öğrenilir,
    test kişileri sonradan atanır.
  * Kümeleme "kişi" düzeyinde yapılır (görüşme düzeyinde değil), böylece çok
    görüşme yapan kişi kümeyi domine etmez.
  * Rastgele-küme kontrolü: kazanç, "sadece sütun eklemekten" mi geliyor test edilir.

Senaryolar:
  A) Görüşme ÖNCESİ bilgiyle tahmin (M0-M5): gerçekçi, sızıntısız ana deney.
  EK) Cinsiyet kontrollü etkileşim analizi (gender_controlled_interaction): çekicilik tercihi
     yüksek/düşük gruplar cinsiyet İÇİNDE karşılaştırılır (bootstrap GA).
  B) "Popülerlik" senaryosu (S0-S3): partnerin / kişinin DİĞER kişilerden aldığı
     ortalama puanlar (kendi puanı hariç, leave-one-out) eklenir. Bu bilgi görüşme
     sonrası ölçüldüğü için ayrı bir "ek analiz" olarak raporlanmalıdır. Amaç:
     tercih kümeleri, partnerin özelliklerine farklı tepki veriyor mu?
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import chi2_contingency, wilcoxon
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, average_precision_score,
                             davies_bouldin_score, roc_auc_score,
                             silhouette_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# SABİTLER
# ----------------------------------------------------------------------------
# Kayıt sırasında "karşı cinste neyi ararsınız?" (100 puan dağıtımı / waves 6-9'da 1-10)
PREF6 = ["attr1_1", "sinc1_1", "intel1_1", "fun1_1", "amb1_1", "shar1_1"]
NORM6 = ["attr", "sinc", "intel", "fun", "amb", "shar"]
INTERESTS = ["sports", "tvsports", "exercise", "dining", "museums", "art",
             "hiking", "gaming", "clubbing", "reading", "tv", "theater",
             "movies", "concerts", "music", "shopping", "yoga"]
PERSON_COLS = (["gender", "age", "race", "imprace", "imprelig", "goal", "date",
                "go_out", "exphappy", "field_cd"] + INTERESTS)

BASE_NUM = (["gender", "age", "age_o", "age_diff", "age_diff_abs", "samerace",
             "int_corr", "imprace", "imprelig", "date", "go_out", "exphappy",
             "same_field"] + INTERESTS)
BASE_CAT = ["race", "race_o", "goal", "field_cd", "p_field_cd"]
RAW_NUM = ["s_" + n for n in NORM6] + ["p_" + n for n in NORM6]
RECV_RAW = [n + "_o" for n in NORM6]                 # attr_o, sinc_o, ... (görüşme sonrası puanlar)
RECV_NUM = ["p_recv_" + n for n in NORM6] + ["s_recv_" + n for n in NORM6]
TR = dict(attr="çekicilik", sinc="samimiyet", intel="zeka", fun="eğlence",
          amb="hırs", shar="ortak ilgi")

# model adı -> (sayısal sütunlar, kategorik sütunlar, kaynak çerçeve, tür)
CLU_CAT = BASE_CAT + ["c_self", "c_partner"]
SPECS = {
    "M0_Genel":            (BASE_NUM, BASE_CAT, "real", "plain"),
    "M1_HamTercih":        (BASE_NUM + RAW_NUM, BASE_CAT, "real", "plain"),
    "M2_KumeEtiketi":      (BASE_NUM + ["same_cluster"], CLU_CAT, "real", "plain"),
    "M3_HamTercih+Kume":   (BASE_NUM + RAW_NUM + ["same_cluster"], CLU_CAT, "real", "plain"),
    "M4_KumeBazliModel":   (BASE_NUM, BASE_CAT, "real", "percluster"),
    "M5_CinsiyetKume":     (BASE_NUM, CLU_CAT, "gender", "plain"),
    "K_RastgeleKume":      (BASE_NUM + ["same_cluster"], CLU_CAT, "rand", "plain"),
    # --- Senaryo B (görüşme sonrası popülerlik bilgisi) ---
    "S0_Populerlik":       (BASE_NUM + RECV_NUM, BASE_CAT, "real", "plain"),
    "S1_Pop+HamUyum":      (BASE_NUM + RECV_NUM + ["fit_raw"], BASE_CAT, "real", "plain"),
    "S2_Pop+KumeUyum":     (BASE_NUM + RECV_NUM + ["fit_cluster", "same_cluster"], CLU_CAT, "real", "plain"),
    "S3_Pop+RastgeleKume": (BASE_NUM + RECV_NUM + ["fit_cluster", "same_cluster"], CLU_CAT, "rand", "plain"),
}
MODELS_A = ["M0_Genel", "M1_HamTercih", "M2_KumeEtiketi", "M3_HamTercih+Kume",
            "M4_KumeBazliModel", "M5_CinsiyetKume", "K_RastgeleKume"]
MODELS_S = ["S0_Populerlik", "S1_Pop+HamUyum", "S2_Pop+KumeUyum", "S3_Pop+RastgeleKume"]
MODEL_ORDER = MODELS_A + MODELS_S
BASELINE = {m: ("S0_Populerlik" if m.startswith("S") else "M0_Genel") for m in MODEL_ORDER}
ESTIMATORS = ["LR", "RF"]


# ----------------------------------------------------------------------------
# VERİ HAZIRLAMA
# ----------------------------------------------------------------------------
def load_data(path):
    df = pd.read_csv(path, encoding="latin-1", low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    return df


def to_num(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan
    return df


def N_global_mean(persons):
    return persons[NORM6].mean()


def build_tables(df):
    """Görüşme (pair) tablosu ve kişi (person) tablosu üretir."""
    need = (["iid", "pid", "wave", "match", "age_o", "race_o", "samerace",
             "int_corr"] + PERSON_COLS + PREF6 + RECV_RAW)
    df = to_num(df.copy(), need)
    n0 = len(df)
    df = df[df["pid"].notna() & df["match"].notna() & df["iid"].notna()].copy()
    print(f"[VERİ] Ham satır: {n0} | Partner/etiket bilgisi eksik olup atılan: {n0 - len(df)}")

    # --- Kişi tablosu (kişi başına tek satır; ilk dolu değer) ---
    persons = df.groupby("iid")[PERSON_COLS + PREF6].first()
    P = persons[PREF6].copy()
    ok = P.notna().all(axis=1)
    s = P.sum(axis=1)
    ok &= s > 0
    # Waves 6-9 ölçeği 1-10, diğerleri 100 puan dağıtımı -> satır toplamına göre yüzdeye çevir
    N = P.div(s.replace(0, np.nan), axis=0) * 100
    N.loc[~ok] = np.nan
    N.columns = NORM6
    persons = persons.join(N)
    print(f"[VERİ] Kişi sayısı: {len(persons)} | Tercih bilgisi eksik kişi: {int((~ok).sum())}")

    # --- Görüşme tablosu ---
    pairs = df[["iid", "pid", "wave", "match", "age_o", "race_o", "samerace",
                "int_corr"]].copy()
    pairs = pairs[pairs["pid"].isin(persons.index)].copy()
    pairs = pairs.join(persons[PERSON_COLS], on="iid")
    pairs = pairs.join(persons[NORM6].add_prefix("s_"), on="iid")
    pairs = pairs.join(persons[NORM6].add_prefix("p_"), on="pid")
    pairs = pairs.join(persons[["field_cd"]].rename(columns={"field_cd": "p_field_cd"}),
                       on="pid")
    pairs["age_diff"] = pairs["age"] - pairs["age_o"]
    pairs["age_diff_abs"] = pairs["age_diff"].abs()
    sf = (pairs["field_cd"] == pairs["p_field_cd"]).astype(float)
    sf[pairs["field_cd"].isna() | pairs["p_field_cd"].isna()] = np.nan
    pairs["same_field"] = sf
    pairs["match"] = pairs["match"].astype(int)

    # --- Senaryo B: leave-one-out "alınan ortalama puan" (görüşme sonrası bilgi) ---
    # df'de satır (iid=j, pid=i): attr_o = i'nin j'ye verdiği puan.
    rec = df[["iid", "pid"] + RECV_RAW].copy()
    gsum = rec.groupby("iid")[RECV_RAW].sum()
    gcnt = rec.groupby("iid")[RECV_RAW].count()
    # (iid=i, pid=j) satırı için: j'nin aldığı puanlar (i'nin verdiği hariç)
    gv = pairs[["iid", "pid"]].merge(rec.rename(columns={"iid": "pid", "pid": "iid"}),
                                     on=["iid", "pid"], how="left")
    own = pairs[["iid", "pid"]].merge(rec, on=["iid", "pid"], how="left")  # (iid=i,pid=j): j'nin i'ye puanı
    for n, rc in zip(NORM6, RECV_RAW):
        # partner (j) için: j'nin tüm alınanları - i'nin j'ye verdiği
        sj = pairs["pid"].map(gsum[rc]).values
        cj = pairs["pid"].map(gcnt[rc]).values
        vj = gv[rc].values
        has = ~np.isnan(vj)
        pr = np.where(has, (sj - np.nan_to_num(vj)) / np.where(cj - 1 > 0, cj - 1, np.nan), sj / np.where(cj > 0, cj, np.nan))
        pairs["p_recv_" + n] = pr
        # kişi (i) için: i'nin tüm alınanları - j'nin i'ye verdiği
        si = pairs["iid"].map(gsum[rc]).values
        ci = pairs["iid"].map(gcnt[rc]).values
        vi = own[rc].values
        hasi = ~np.isnan(vi)
        sr = np.where(hasi, (si - np.nan_to_num(vi)) / np.where(ci - 1 > 0, ci - 1, np.nan), si / np.where(ci > 0, ci, np.nan))
        pairs["s_recv_" + n] = sr
    # z-skor (etiket kullanılmadan, yalnızca betimsel standardizasyon)
    for pre in ("p_recv_", "s_recv_"):
        for n in NORM6:
            col = pairs[pre + n]
            sd = col.std()
            pairs["z" + pre + n] = ((col - col.mean()) / (sd if sd > 0 else 1)).fillna(0.0)
    # Bireysel tercihe göre uyum skoru: kişinin tercih payı x partnerin z-popülerliği (+ ters yön)
    gm = N_global_mean(persons)
    sp = np.column_stack([pairs["s_" + n].fillna(gm[n]) for n in NORM6]) / 100.0
    pp_ = np.column_stack([pairs["p_" + n].fillna(gm[n]) for n in NORM6]) / 100.0
    zp = pairs[["zp_recv_" + n for n in NORM6]].values
    zs = pairs[["zs_recv_" + n for n in NORM6]].values
    pairs["fit_raw"] = (sp * zp).sum(1) + (pp_ * zs).sum(1)
    pairs = pairs.reset_index(drop=True)
    print(f"[VERİ] Görüşme sayısı: {len(pairs)} | Match oranı: {pairs['match'].mean():.3f}")
    return pairs, persons, persons[NORM6]


# ----------------------------------------------------------------------------
# KEŞİFSEL KÜMELEME (tüm veri; yalnızca betimleme / k seçimi)
# ----------------------------------------------------------------------------
def select_k(N, out, kmin=2, kmax=8, seed=42):
    X = N.dropna().values
    rows = []
    for k in range(kmin, kmax + 1):
        km = KMeans(k, n_init=20, random_state=seed).fit(X)
        rows.append(dict(k=k, inertia=km.inertia_,
                         silhouette=silhouette_score(X, km.labels_),
                         davies_bouldin=davies_bouldin_score(X, km.labels_)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "k_secimi.csv"), index=False)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(t.k, t.inertia, "o-"); ax[0].set_title("Dirsek (Inertia)")
    ax[1].plot(t.k, t.silhouette, "o-", c="g"); ax[1].set_title("Silhouette (yüksek iyi)")
    ax[2].plot(t.k, t.davies_bouldin, "o-", c="r"); ax[2].set_title("Davies-Bouldin (düşük iyi)")
    for a in ax:
        a.set_xlabel("k")
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig1_k_secimi.png"), dpi=150); plt.close()
    # k=2 genelde yalnızca cinsiyet ayrımını yakalar; yorumlanabilirlik için 3-6 arasında seç
    cand = t[(t.k >= 3) & (t.k <= 6)]
    best = int(cand.loc[cand.silhouette.idxmax(), "k"])
    print("[KÜME] k seçim tablosu:\n", t.round(3).to_string(index=False))
    print(f"[KÜME] Otomatik seçilen k (3-6 arası en yüksek silhouette): {best}")
    return best


def describe_clusters(pairs, persons, N, k, out, seed=42):
    ok = N.notna().all(axis=1)
    X = N[ok].values
    ref = KMeans(k, n_init=50, random_state=seed).fit(X)
    lab = pd.Series(-1, index=N.index)
    lab[ok] = ref.labels_
    # Sağlamlık: Ward hiyerarşik kümeleme ile uyum
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    ari = adjusted_rand_score(ref.labels_, ward)
    print(f"[KÜME] KMeans vs Ward uyumu (ARI): {ari:.3f}")

    prof = N[ok].groupby(ref.labels_).mean()
    overall = N[ok].mean()
    names = {}
    zsc = (prof - overall) / N[ok].std()
    for c in prof.index:
        zc = zsc.loc[c].sort_values(ascending=False)
        hi = [a for a in zc.index if zc[a] >= 0.5][:2]
        lo = [a for a in zc.index[::-1] if zc[a] <= -0.5][:1]
        parts = ["+" + TR[a] for a in hi] + ["-" + TR[a] for a in lo]
        names[c] = f"K{c}: " + (" ".join(parts) if parts else "dengeli")
    names[-1] = "K-1: bilinmiyor"

    # Kişi bazlı profil tablosu
    pp = persons.join(lab.rename("cluster"))
    pm = pairs.groupby("iid")["match"].mean().rename("match_orani")
    pp = pp.join(pm)
    rows = []
    for c in sorted(pp["cluster"].unique()):
        sub = pp[pp.cluster == c]
        r = dict(kume=names[c], kisi=len(sub), erkek_orani=sub["gender"].mean(),
                 ort_yas=sub["age"].mean(), ort_match_orani=sub["match_orani"].mean())
        for n in NORM6:
            r["pay_" + n] = sub[n].mean()
        rows.append(r)
    prof_tbl = pd.DataFrame(rows)
    prof_tbl.to_csv(os.path.join(out, "kume_profilleri.csv"), index=False)
    print("[KÜME] Küme profilleri:\n", prof_tbl.round(2).to_string(index=False))

    # Isı haritası
    fig, ax = plt.subplots(figsize=(8.5, 0.7 * k + 1.8))
    M = prof.values
    im = ax.imshow(M, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(6)); ax.set_xticklabels([TR[n] for n in NORM6])
    ax.set_yticks(range(len(prof))); ax.set_yticklabels([names[c] for c in prof.index])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=9)
    plt.colorbar(im, label="Ortalama puan payı (%)")
    ax.set_title("Küme profilleri: karşı cinste aranan özellikler")
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig2_kume_profil.png"), dpi=150); plt.close()

    # PCA gösterimi
    pca = PCA(2, random_state=seed).fit(X)
    Z = pca.transform(X)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for c in prof.index:
        m = ref.labels_ == c
        ax.scatter(Z[m, 0], Z[m, 1], s=14, alpha=.7, label=names[c])
    ax.set_xlabel(f"PC1 (%{pca.explained_variance_ratio_[0]*100:.0f})")
    ax.set_ylabel(f"PC2 (%{pca.explained_variance_ratio_[1]*100:.0f})")
    ax.legend(fontsize=8); ax.set_title("Kişiler: tercih uzayında PCA")
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig3_pca.png"), dpi=150); plt.close()

    # Küme x Küme match oranı (çift başına tek satır: iid < pid)
    pr = pairs[pairs["iid"] < pairs["pid"]].copy()
    pr["cs"] = pr["iid"].map(lab); pr["cp"] = pr["pid"].map(lab)
    pr = pr[(pr.cs >= 0) & (pr.cp >= 0)]
    # simetrik tablo: (a,b) ve (b,a) birleştirilir
    a = np.minimum(pr.cs, pr.cp); b = np.maximum(pr.cs, pr.cp)
    ct = pd.crosstab(a, b, values=pr["match"], aggfunc="mean")
    cn = pd.crosstab(a, b)
    ct.to_csv(os.path.join(out, "kume_cifti_match_orani.csv"))
    chi_tbl = pd.crosstab(a.astype(str) + "-" + b.astype(str), pr["match"])
    chi2, p, dof, _ = chi2_contingency(chi_tbl)
    print(f"[KÜME] Küme-çifti x match ki-kare: chi2={chi2:.2f}, sd={dof}, p={p:.4f}")
    fig, ax = plt.subplots(figsize=(5.8, 5))
    Mx = ct.reindex(index=range(k), columns=range(k)).values.astype(float)
    im = ax.imshow(Mx, cmap="Blues")
    ax.set_xticks(range(k)); ax.set_yticks(range(k))
    ax.set_xticklabels([names[c] for c in range(k)], rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels([names[c] for c in range(k)], fontsize=8)
    for i in range(k):
        for j in range(k):
            if not np.isnan(Mx[i, j]):
                ax.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im, label="Match oranı")
    ax.set_title("Küme çiftlerine göre match oranı")
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig4_kume_cifti_match.png"), dpi=150); plt.close()
    return ref, names, dict(ari=ari, chi2=chi2, chi_p=p)


# ----------------------------------------------------------------------------
# MODELLEME
# ----------------------------------------------------------------------------
def make_pre(num, cat):
    tr = []
    if num:
        tr.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                    ("sc", StandardScaler())]), num))
    if cat:
        tr.append(("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=-1)),
                                    ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat))
    return ColumnTransformer(tr)


def make_est(name, seed):
    if name == "LR":
        return LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5)
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                  max_features="sqrt", class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=seed)


def lift_at(y, p, frac=0.10):
    n = max(1, int(len(y) * frac))
    idx = np.argsort(-p)[:n]
    base = y.mean()
    return float(y[idx].mean() / base) if base > 0 else np.nan


def metrics(y, p):
    if len(np.unique(y)) < 2:
        return dict(auc=np.nan, ap=np.nan, lift=np.nan)
    return dict(auc=roc_auc_score(y, p), ap=average_precision_score(y, p),
                lift=lift_at(y, p))


def cluster_labels(N, km, ref):
    """Fold içinde öğrenilen kümeleri referans küme numaralarına hizalar (Macar algoritması)."""
    D = cdist(km.cluster_centers_, ref.cluster_centers_)
    r, c = linear_sum_assignment(D)
    mp = dict(zip(r, c))
    centers = np.zeros_like(ref.cluster_centers_)
    for a_, b_ in mp.items():
        centers[b_] = km.cluster_centers_[a_]
    lab = pd.Series(-1, index=N.index)
    ok = N.notna().all(axis=1)
    if ok.any():
        raw = km.predict(N[ok].values)
        lab[ok] = [mp[x] for x in raw]
    return lab, centers


def gender_cluster_labels(N, gender, tr_iids, kg, seed):
    """Cinsiyete göre AYRI kümeleme (yalnızca eğitim kişileriyle öğrenilir)."""
    ok = N.notna().all(axis=1).values
    intr = N.index.isin(tr_iids)
    lab = pd.Series(-1, index=N.index)
    for g in (0, 1):
        m_tr = ok & intr & (gender == g)
        m_all = ok & (gender == g)
        if m_tr.sum() < kg * 5:
            continue
        km = KMeans(kg, n_init=10, random_state=seed).fit(N.values[m_tr])
        lab[m_all] = g * 10 + km.predict(N.values[m_all])
    return lab


def add_cluster_cols(pairs, lab, centers=None, default_center=None):
    F = pairs.copy()
    F["c_self"] = F["iid"].map(lab).astype(float)
    F["c_partner"] = F["pid"].map(lab).astype(float)
    F["same_cluster"] = ((F["c_self"] == F["c_partner"]) & (F["c_self"] >= 0)).astype(float)
    if centers is not None:
        cs = F["c_self"].values.astype(int)
        cp = F["c_partner"].values.astype(int)
        Cs = np.where((cs >= 0)[:, None], centers[np.clip(cs, 0, None)], default_center)
        Cp = np.where((cp >= 0)[:, None], centers[np.clip(cp, 0, None)], default_center)
        zp = F[["zp_recv_" + n for n in NORM6]].values
        zs = F[["zs_recv_" + n for n in NORM6]].values
        F["fit_cluster"] = (Cs / 100.0 * zp).sum(1) + (Cp / 100.0 * zs).sum(1)
    return F


def fit_predict(spec, est_name, F, y, tr, te, seed, min_rows=300, min_pos=30):
    num, cat, _, kind = spec
    cols = num + cat
    if kind == "plain":
        pipe = Pipeline([("pre", make_pre(num, cat)), ("m", make_est(est_name, seed))])
        pipe.fit(F.iloc[tr][cols], y[tr])
        return pipe.predict_proba(F.iloc[te][cols])[:, 1]
    # küme bazlı modeller: her self-kümesi için ayrı model, yetersiz veride genel modele düş
    glob = Pipeline([("pre", make_pre(num, cat)), ("m", make_est(est_name, seed))])
    glob.fit(F.iloc[tr][cols], y[tr])
    pred = glob.predict_proba(F.iloc[te][cols])[:, 1]
    cs_tr = F.iloc[tr]["c_self"].values
    cs_te = F.iloc[te]["c_self"].values
    for c in np.unique(cs_tr):
        mtr = cs_tr == c
        if mtr.sum() < min_rows or y[tr][mtr].sum() < min_pos or (len(mtr) - y[tr][mtr].sum()) < min_pos:
            continue
        mte = cs_te == c
        if not mte.any():
            continue
        m = Pipeline([("pre", make_pre(num, cat)), ("m", make_est(est_name, seed))])
        idx_tr = tr[mtr]
        m.fit(F.iloc[idx_tr][cols], y[idx_tr])
        pred[mte] = m.predict_proba(F.iloc[te[mte]][cols])[:, 1]
    return pred


def run_cv(pairs, N, ref, k, gender, model_names, ests, repeats, seed0=0,
           keep_oof=False, n_splits=5, kg=3):
    y = pairs["match"].values
    groups = pairs["wave"].values
    dcen = N.mean().values
    res, oof = [], []
    need_gender = any(SPECS[m][2] == "gender" for m in model_names)
    for rep in range(repeats):
        seed = seed0 + rep
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(pairs, y, groups)):
            tr_iids = pairs.iloc[tr]["iid"].unique()
            Ntr = N.loc[tr_iids].dropna()
            km = KMeans(k, n_init=10, random_state=seed).fit(Ntr.values)
            lab, centers = cluster_labels(N, km, ref)
            frames = {"real": add_cluster_cols(pairs, lab, centers, dcen)}
            # rastgele kontrol: etiketler kişiler arasında karıştırılır
            rng = np.random.RandomState(seed * 100 + fold)
            lab_r = pd.Series(rng.permutation(lab.values), index=lab.index)
            frames["rand"] = add_cluster_cols(pairs, lab_r, centers, dcen)
            if need_gender:
                lab_g = gender_cluster_labels(N, gender, tr_iids, kg, seed)
                frames["gender"] = add_cluster_cols(pairs, lab_g)
            for mname in model_names:
                spec = SPECS[mname]
                F = frames[spec[2]]
                for en in ests:
                    p = fit_predict(spec, en, F, y, tr, te, seed)
                    mt = metrics(y[te], p)
                    res.append(dict(rep=rep, fold=fold, model=mname, est=en, **mt))
                    if keep_oof and rep == 0:
                        oof.append(pd.DataFrame(dict(idx=te, model=mname, est=en, p=p,
                                                     c_self=frames["real"].iloc[te]["c_self"].values)))
        print(f"[CV] tekrar {rep + 1}/{repeats} tamam")
    res = pd.DataFrame(res)
    oof = pd.concat(oof) if oof else None
    return res, oof


def summarize(res, out):
    g = res.groupby(["est", "model"])[["auc", "ap", "lift"]].agg(["mean", "std"])
    g.columns = ["_".join(c) for c in g.columns]
    g = g.reset_index()
    g["model"] = pd.Categorical(g["model"], MODEL_ORDER, ordered=True)
    g = g.sort_values(["est", "model"])
    g.to_csv(os.path.join(out, "cv_ozet.csv"), index=False)

    rows = []
    for en in res["est"].unique():
        for m in MODEL_ORDER:
            bname = BASELINE[m]
            if m == bname or m not in res.model.unique() or bname not in res.model.unique():
                continue
            base = res[(res.est == en) & (res.model == bname)].set_index(["rep", "fold"])
            cur = res[(res.est == en) & (res.model == m)].set_index(["rep", "fold"])
            r = dict(est=en, model=m, referans=bname)
            for met in ["auc", "ap", "lift"]:
                d = (cur[met] - base[met]).dropna()
                r[f"{met}_fark"] = d.mean()
                r[f"{met}_iyilesen_fold_orani"] = (d > 0).mean()
                try:
                    r[f"{met}_wilcoxon_p"] = wilcoxon(d).pvalue
                except Exception:
                    r[f"{met}_wilcoxon_p"] = np.nan
            rows.append(r)
    tests = pd.DataFrame(rows)
    tests.to_csv(os.path.join(out, "cv_karsilastirma_testleri.csv"), index=False)

    # Grafik
    fig, axes = plt.subplots(1, len(g["est"].unique()), figsize=(8 * len(g["est"].unique()), 4.8),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, en in zip(axes, sorted(g["est"].unique())):
        s = g[g.est == en]
        ax.bar(range(len(s)), s["auc_mean"], yerr=s["auc_std"], capsize=3, color="#4C72B0")
        ax.set_xticks(range(len(s))); ax.set_xticklabels(s["model"].astype(str), rotation=40, ha="right", fontsize=8)
        ax.axhline(0.5, color="gray", ls="--", lw=.8)
        lo = 0.5
        hi = float((s["auc_mean"] + s["auc_std"]).max()) + 0.03
        ax.set_ylim(lo, hi)
        ax.set_title(f"{en}: ROC-AUC (ort ± sd [fold], wave-gruplu CV)")
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig5_model_karsilastirma.png"), dpi=150); plt.close()
    return g, tests


def per_cluster_auc(pairs, oof, names, out):
    y = pairs["match"].values
    rows = []
    for (m, en, c), s in oof.groupby(["model", "est", "c_self"]):
        yy = y[s["idx"].values]
        if len(np.unique(yy)) < 2:
            continue
        rows.append(dict(model=m, est=en, kume=names.get(int(c), str(c)), n=len(s),
                         auc=roc_auc_score(yy, s["p"].values)))
    t = pd.DataFrame(rows)
    if len(t):
        piv = t.pivot_table(index=["est", "kume"], columns="model", values="auc")
        cols = [m for m in MODEL_ORDER if m in piv.columns]
        piv = piv[cols]
        piv.to_csv(os.path.join(out, "kume_bazli_auc.csv"))
        print("[SONUÇ] Küme bazında AUC (ilk tekrar, OOF):\n", piv.round(3).to_string())
    return t


def lr_cluster_effects(pairs, N, ref, k, names, out, seed=0):
    """Yorumlama: M2 lojistik regresyonunda küme değişkenlerinin etkisi (tüm veriyle, betimsel)."""
    ok = N.notna().all(axis=1)
    lab = pd.Series(-1, index=N.index)
    lab[ok] = ref.predict(N[ok].values)
    F = add_cluster_cols(pairs, lab)
    num, cat, _, _ = SPECS["M2_KumeEtiketi"]
    pre = make_pre(num, cat)
    X = pre.fit_transform(F[num + cat])
    lr = LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5).fit(X, F["match"].values)
    fn = pre.get_feature_names_out()
    coef = pd.DataFrame(dict(ozellik=fn, katsayi=lr.coef_[0], odds_orani=np.exp(lr.coef_[0])))
    coef["ozellik"] = coef["ozellik"].str.replace("num__", "").str.replace("cat__", "")
    kc = coef[coef["ozellik"].str.startswith(("c_self", "c_partner", "same_cluster"))].copy()
    kc.to_csv(os.path.join(out, "lr_kume_katsayilari.csv"), index=False)
    print("[YORUM] LR küme katsayıları (betimsel):\n", kc.round(3).to_string(index=False))


def describe_gender_clusters(N, persons, out, kg=3, seed=42):
    rows = []
    for g, gname in ((0, "Kadın"), (1, "Erkek")):
        sub = N[(persons["gender"].reindex(N.index) == g).values].dropna()
        km = KMeans(kg, n_init=30, random_state=seed).fit(sub.values)
        sil = silhouette_score(sub.values, km.labels_)
        prof = sub.groupby(km.labels_).mean()
        for c in prof.index:
            r = dict(cinsiyet=gname, kume=c, kisi=int((km.labels_ == c).sum()), silhouette=sil)
            for n in NORM6:
                r["pay_" + n] = prof.loc[c, n]
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "cinsiyet_kume_profilleri.csv"), index=False)
    print("[KÜME] Cinsiyete göre ayrı kümeleme profilleri:\n", t.round(2).to_string(index=False))


def interaction_analysis(pairs, N, ref, names, out, n_perm=1000, seed=0):
    """Küme tipleri partnerin aldığı ortalama puana farklı mı tepki veriyor?
    Her küme için match ile partnerin (LOO) ortalama puanı arasındaki korelasyon;
    kümeler arası farkın anlamlılığı kişi düzeyinde etiket permütasyonuyla sınanır."""
    ok = N.notna().all(axis=1)
    lab = pd.Series(-1, index=N.index)
    lab[ok] = ref.predict(N[ok].values)
    clusters = [c for c in sorted(lab.unique()) if c >= 0]
    X = pairs[["p_recv_" + n for n in NORM6]].values
    y = pairs["match"].values.astype(float)
    idx = N.index.get_indexer(pairs["iid"])

    def corr_table(lab_arr):
        cs = lab_arr[idx]
        T = np.full((len(clusters), 6), np.nan)
        for i, c in enumerate(clusters):
            m = cs == c
            for j in range(6):
                v = m & ~np.isnan(X[:, j])
                if v.sum() >= 200 and X[v, j].std() > 0 and y[v].std() > 0:
                    T[i, j] = np.corrcoef(X[v, j], y[v])[0, 1]
        return T

    base_lab = lab.values.copy()
    T = corr_table(base_lab)
    stat = np.nanmax(T, 0) - np.nanmin(T, 0)
    rng = np.random.RandomState(seed)
    pid_ = np.where(base_lab >= 0)[0]
    cnt = np.zeros(6)
    for _ in range(n_perm):
        pl = base_lab.copy()
        pl[pid_] = rng.permutation(base_lab[pid_])
        Tp = corr_table(pl)
        sp = np.nanmax(Tp, 0) - np.nanmin(Tp, 0)
        cnt += (np.nan_to_num(sp) >= np.nan_to_num(stat))
    pv = (cnt + 1) / (n_perm + 1)
    tab = pd.DataFrame(T, index=[names[c] for c in clusters], columns=[TR[n] for n in NORM6])
    tab.loc["Kümeler arası fark (max-min)"] = stat
    tab.loc["Permütasyon p"] = pv
    tab.to_csv(os.path.join(out, "etkilesim_korelasyon.csv"))
    print("[ETKİLEŞİM] match ile partnerin aldığı ortalama puan korelasyonu (kümelere göre):\n",
          tab.round(3).to_string())
    fig, ax = plt.subplots(figsize=(8.5, 0.7 * len(clusters) + 2))
    M = T
    im = ax.imshow(M, cmap="RdBu_r", vmin=-0.35, vmax=0.35, aspect="auto")
    ax.set_xticks(range(6)); ax.set_xticklabels([TR[n] for n in NORM6])
    ax.set_yticks(range(len(clusters))); ax.set_yticklabels([names[c] for c in clusters], fontsize=8)
    for i in range(M.shape[0]):
        for j in range(6):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9)
    plt.colorbar(im, label="Korelasyon (match ~ partnerin aldığı ort. puan)")
    ax.set_title("Kümelere göre: partner puanı ile match ilişkisi")
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig7_etkilesim.png"), dpi=150); plt.close()


def gender_controlled_interaction(pairs, out, n_boot=1000, seed=0):
    """EK KONTROL: Etkileşim bulgusu cinsiyetten mi geliyor?
    Cinsiyet İÇİNDE, çekicilik tercih payı en yüksek üçte bir ile en düşük üçte birin,
    partnerin aldığı ortalama puan ile match arasındaki korelasyonları karşılaştırılır.
    Fark için kişi düzeyinde bootstrap %95 güven aralığı (aynı kişinin satırları birlikte örneklenir).
    Hipotez (çekicilik tercihi x partner çekiciliği) baştan belirlidir; diğer 5 özellik
    "özgüllük kontrolü"dür. Görüşme sonrası puan kullanıldığı için EK ANALİZ olarak raporlanmalıdır."""
    def corr(x, y):
        v = ~np.isnan(x)
        if v.sum() < 50 or x[v].std() == 0 or y[v].std() == 0:
            return np.nan
        return float(np.corrcoef(x[v], y[v])[0, 1])

    pr = pairs[pairs["s_attr"].notna()].reset_index(drop=True)
    rng = np.random.RandomState(seed)
    rows = []
    for g, gname in ((0, "Kadın"), (1, "Erkek")):
        sub = pr[pr["gender"] == g].reset_index(drop=True)
        pref = sub.groupby("iid")["s_attr"].first()
        q33, q67 = pref.quantile([1 / 3, 2 / 3])
        hi_ids = pref.index[pref >= q67].values
        lo_ids = pref.index[pref <= q33].values
        iid_arr = sub["iid"].values
        by_id = {i: np.where(iid_arr == i)[0] for i in np.concatenate([hi_ids, lo_ids])}
        y = sub["match"].values.astype(float)
        for n in NORM6:
            x = sub["p_recv_" + n].values.astype(float)

            def stat(hi, lo):
                ih = np.concatenate([by_id[i] for i in hi])
                il = np.concatenate([by_id[i] for i in lo])
                return corr(x[ih], y[ih]), corr(x[il], y[il])
            ch, cl = stat(hi_ids, lo_ids)
            diffs = []
            for _ in range(n_boot):
                bh = rng.choice(hi_ids, len(hi_ids), replace=True)
                bl = rng.choice(lo_ids, len(lo_ids), replace=True)
                h, l = stat(bh, bl)
                diffs.append(h - l)
            lo_ci, hi_ci = np.nanpercentile(diffs, [2.5, 97.5])
            rows.append(dict(cinsiyet=gname, partner_ozelligi=TR[n],
                             kisi_yuksek_cekicilik_tercihi=len(hi_ids), kisi_dusuk=len(lo_ids),
                             korelasyon_yuksek=ch, korelasyon_dusuk=cl, fark=ch - cl,
                             ci_alt=lo_ci, ci_ust=hi_ci,
                             ci_sifiri_icermiyor=bool(lo_ci > 0 or hi_ci < 0)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "ek_cinsiyet_ici_etkilesim.csv"), index=False)
    print("[EK KONTROL] Cinsiyet içinde: çekicilik tercihi YÜKSEK - DÜŞÜK grup korelasyon farkı\n",
          t.round(3).to_string(index=False))

    # Orman grafiği (forest plot)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for ax, gname in zip(axes, ["Kadın", "Erkek"]):
        s_ = t[t.cinsiyet == gname].reset_index(drop=True)
        yy = np.arange(len(s_))[::-1]
        ax.errorbar(s_["fark"], yy, xerr=[s_["fark"] - s_["ci_alt"], s_["ci_ust"] - s_["fark"]],
                    fmt="o", capsize=3, color="#4C72B0")
        ax.axvline(0, color="gray", ls="--")
        ax.set_yticks(yy); ax.set_yticklabels(s_["partner_ozelligi"])
        ax.set_title(f"{gname}: korelasyon farkı (yüksek - düşük çekicilik tercihi)", fontsize=9)
        ax.set_xlabel("Fark (%95 bootstrap GA)")
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig8_cinsiyet_ici_etkilesim.png"), dpi=150); plt.close()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Speed Dating Data.csv yolu")
    ap.add_argument("--out", default="sonuclar")
    ap.add_argument("--k", type=int, default=None, help="Küme sayısı (boşsa otomatik)")
    ap.add_argument("--repeats", type=int, default=5, help="Tekrarlı CV sayısı")
    ap.add_argument("--sens_repeats", type=int, default=2, help="k-duyarlılık analizi tekrar sayısı")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--boot", type=int, default=1000, help="Ek kontrol bootstrap sayısı")
    ap.add_argument("--no_scenario", action="store_true", help="Senaryo B (S modelleri) atlanır")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    np.random.seed(a.seed)

    df = load_data(a.data)
    pairs, persons, N = build_tables(df)

    k = a.k if a.k else select_k(N, a.out, seed=a.seed)
    ref, names, info = describe_clusters(pairs, persons, N, k, a.out, seed=a.seed)

    print("\n[MODEL] Ana karşılaştırma başlıyor ...")
    gender = persons["gender"].reindex(N.index).values
    describe_gender_clusters(N, persons, a.out, kg=3, seed=a.seed)
    interaction_analysis(pairs, N, ref, names, a.out, seed=a.seed)
    gender_controlled_interaction(pairs, a.out, n_boot=a.boot, seed=a.seed)
    models = MODELS_A if a.no_scenario else MODEL_ORDER
    res, oof = run_cv(pairs, N, ref, k, gender, models, ESTIMATORS, a.repeats, seed0=0, keep_oof=True)
    res.to_csv(os.path.join(a.out, "cv_ham_sonuclar.csv"), index=False)
    g, tests = summarize(res, a.out)
    print("\n[SONUÇ] CV özeti:\n", g.round(4).to_string(index=False))
    print("\n[SONUÇ] M0 (genel model) ile fark ve Wilcoxon testi:\n", tests.round(4).to_string(index=False))
    per_cluster_auc(pairs, oof, names, a.out)
    lr_cluster_effects(pairs, N, ref, k, names, a.out)

    # k duyarlılık analizi
    if a.sens_repeats > 0:
        print("\n[DUYARLILIK] Farklı k değerleri için M2 - M0 AUC farkı")
        rows = []
        for kk in range(2, 7):
            refk = KMeans(kk, n_init=30, random_state=a.seed).fit(N.dropna().values)
            r2, _ = run_cv(pairs, N, refk, kk, gender, ["M0_Genel", "M2_KumeEtiketi"], ESTIMATORS,
                           a.sens_repeats, seed0=100)
            for en in ESTIMATORS:
                b = r2[(r2.est == en) & (r2.model == "M0_Genel")].set_index(["rep", "fold"])["auc"]
                c = r2[(r2.est == en) & (r2.model == "M2_KumeEtiketi")].set_index(["rep", "fold"])["auc"]
                d = c - b
                rows.append(dict(k=kk, est=en, auc_M0=b.mean(), auc_M2=c.mean(), fark=d.mean(),
                                 fark_sd=d.std()))
        sens = pd.DataFrame(rows)
        sens.to_csv(os.path.join(a.out, "k_duyarlilik.csv"), index=False)
        print(sens.round(4).to_string(index=False))
        fig, ax = plt.subplots(figsize=(6, 4))
        for en in ESTIMATORS:
            s = sens[sens.est == en]
            ax.errorbar(s.k, s.fark, yerr=s.fark_sd, marker="o", capsize=3, label=en)
        ax.axhline(0, color="gray", ls="--")
        ax.set_xlabel("k"); ax.set_xticks(range(2, 7)); ax.set_ylabel("AUC farkı (M2 - M0)")
        ax.set_title("Küme sayısına duyarlılık"); ax.legend()
        plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig6_k_duyarlilik.png"), dpi=150); plt.close()

    print(f"\n[BİTTİ] Tüm tablo ve grafikler '{a.out}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()

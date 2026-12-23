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

# model adı -> (sayısal sütunlar, kategorik sütunlar, kaynak çerçeve, tür)
SPECS = {
    "M0_Genel":            (BASE_NUM, BASE_CAT, "real", "plain"),
    "M1_HamTercih":        (BASE_NUM + RAW_NUM, BASE_CAT, "real", "plain"),
    "M2_KumeEtiketi":      (BASE_NUM + ["same_cluster"],
                            BASE_CAT + ["c_self", "c_partner"], "real", "plain"),
    "M3_HamTercih+Kume":   (BASE_NUM + RAW_NUM + ["same_cluster"],
                            BASE_CAT + ["c_self", "c_partner"], "real", "plain"),
    "M4_KumeBazliModel":   (BASE_NUM, BASE_CAT, "real", "percluster"),
    "K_RastgeleKume":      (BASE_NUM + ["same_cluster"],
                            BASE_CAT + ["c_self", "c_partner"], "rand", "plain"),
}
MODEL_ORDER = list(SPECS.keys())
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


def build_tables(df):
    """Görüşme (pair) tablosu ve kişi (person) tablosu üretir."""
    need = (["iid", "pid", "wave", "match", "age_o", "race_o", "samerace",
             "int_corr"] + PERSON_COLS + PREF6)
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
    for c in prof.index:
        top = (prof.loc[c] - overall).idxmax()
        names[c] = f"K{c}-{top}"
    names[-1] = "K-1-bilinmiyor"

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
    fig, ax = plt.subplots(figsize=(7, 0.7 * k + 1.8))
    M = prof.values
    im = ax.imshow(M, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(6)); ax.set_xticklabels(NORM6)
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
    lab = pd.Series(-1, index=N.index)
    ok = N.notna().all(axis=1)
    if ok.any():
        raw = km.predict(N[ok].values)
        lab[ok] = [mp[x] for x in raw]
    return lab


def add_cluster_cols(pairs, lab):
    F = pairs.copy()
    F["c_self"] = F["iid"].map(lab).astype(float)
    F["c_partner"] = F["pid"].map(lab).astype(float)
    F["same_cluster"] = ((F["c_self"] == F["c_partner"]) & (F["c_self"] >= 0)).astype(float)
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


def run_cv(pairs, N, ref, k, model_names, ests, repeats, seed0=0, keep_oof=False, n_splits=5):
    y = pairs["match"].values
    groups = pairs["wave"].values
    res, oof = [], []
    for rep in range(repeats):
        seed = seed0 + rep
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(pairs, y, groups)):
            tr_iids = pairs.iloc[tr]["iid"].unique()
            Ntr = N.loc[tr_iids].dropna()
            km = KMeans(k, n_init=10, random_state=seed).fit(Ntr.values)
            lab = cluster_labels(N, km, ref)
            F_real = add_cluster_cols(pairs, lab)
            # rastgele kontrol: etiketler kişiler arasında karıştırılır
            rng = np.random.RandomState(seed * 100 + fold)
            lab_r = pd.Series(rng.permutation(lab.values), index=lab.index)
            F_rand = add_cluster_cols(pairs, lab_r)
            frames = {"real": F_real, "rand": F_rand}
            for mname in model_names:
                spec = SPECS[mname]
                F = frames[spec[2]]
                for en in ests:
                    p = fit_predict(spec, en, F, y, tr, te, seed)
                    mt = metrics(y[te], p)
                    res.append(dict(rep=rep, fold=fold, model=mname, est=en, **mt))
                    if keep_oof and rep == 0:
                        oof.append(pd.DataFrame(dict(idx=te, model=mname, est=en, p=p,
                                                     c_self=F_real.iloc[te]["c_self"].values)))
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
        base = res[(res.est == en) & (res.model == "M0_Genel")].set_index(["rep", "fold"])
        for m in MODEL_ORDER:
            if m == "M0_Genel" or m not in res.model.unique():
                continue
            cur = res[(res.est == en) & (res.model == m)].set_index(["rep", "fold"])
            r = dict(est=en, model=m)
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
    fig, axes = plt.subplots(1, len(g["est"].unique()), figsize=(6.5 * len(g["est"].unique()), 4.2),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, en in zip(axes, sorted(g["est"].unique())):
        s = g[g.est == en]
        ax.bar(range(len(s)), s["auc_mean"], yerr=s["auc_std"], capsize=3, color="#4C72B0")
        ax.set_xticks(range(len(s))); ax.set_xticklabels(s["model"].astype(str), rotation=40, ha="right", fontsize=8)
        ax.axhline(0.5, color="gray", ls="--", lw=.8)
        lo = max(0.45, float((s["auc_mean"] - s["auc_std"]).min()) - 0.03)
        hi = float((s["auc_mean"] + s["auc_std"]).max()) + 0.03
        ax.set_ylim(lo, hi)
        ax.set_title(f"{en}: ROC-AUC (ort ± sd, wave-gruplu CV)")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Speed Dating Data.csv yolu")
    ap.add_argument("--out", default="sonuclar")
    ap.add_argument("--k", type=int, default=None, help="Küme sayısı (boşsa otomatik)")
    ap.add_argument("--repeats", type=int, default=5, help="Tekrarlı CV sayısı")
    ap.add_argument("--sens_repeats", type=int, default=2, help="k-duyarlılık analizi tekrar sayısı")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    np.random.seed(a.seed)

    df = load_data(a.data)
    pairs, persons, N = build_tables(df)

    k = a.k if a.k else select_k(N, a.out, seed=a.seed)
    ref, names, info = describe_clusters(pairs, persons, N, k, a.out, seed=a.seed)

    print("\n[MODEL] Ana karşılaştırma başlıyor ...")
    res, oof = run_cv(pairs, N, ref, k, MODEL_ORDER, ESTIMATORS, a.repeats, seed0=0, keep_oof=True)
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
            r2, _ = run_cv(pairs, N, refk, kk, ["M0_Genel", "M2_KumeEtiketi"], ESTIMATORS,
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
        ax.set_xlabel("k"); ax.set_ylabel("AUC farkı (M2 - M0)")
        ax.set_title("Küme sayısına duyarlılık"); ax.legend()
        plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig6_k_duyarlilik.png"), dpi=150); plt.close()

    print(f"\n[BİTTİ] Tüm tablo ve grafikler '{a.out}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()

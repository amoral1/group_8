#!/usr/bin/env python
"""Train and EVALUATE the headline model on the practice set, then write the artifact the bot loads.

    python scripts/train_news.py finale_headlines_practice.csv [--zeroshot-csv finbert_scores.csv]

The practice headlines come from templates ("{co} lifts long-term margin target at investor day"): the same wording
appears again with another company name. A random split would let the model memorise the templates, so every score
here uses GROUPED folds: all headlines of one template are held out together, the way a new wording would be.

Scored the way the finale scores the bot:
  * direction accuracy: of the DIRECTIONAL headlines the bot trades, the share where its side agrees (bar: 65%, at least 20),
  * coverage: the share of directional headlines it trades at all,
  * neutral trade rate: the share of NEUTRAL headlines it trades (bar: stay under 40%).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from team.news import lexicon_score  # noqa: E402

NAMES = ["AMD", "NFLX", "META", "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "Netflix", "Meta", "Apple", "Microsoft",
         "Nvidia", "NVIDIA", "Tesla", "Amazon", "Alphabet", "Google", "Advanced Micro Devices"]


def template(h: str) -> str:
    for n in NAMES:
        h = h.replace(n, "{co}")
    return re.sub(r"\d+(\.\d+)?", "#", h)


def score(direction: np.ndarray, tone: np.ndarray) -> dict:
    dirm = tone != "neutral"
    traded = direction != 0
    right = (direction == np.where(tone == "positive", 1, -1))
    return {"direction_acc": float(right[traded & dirm].mean()) if (traded & dirm).any() else float("nan"),
            "coverage": float((traded & dirm).sum() / dirm.sum()), "n_traded": int((traded & dirm).sum()),
            "neutral_traded": float((traded & ~dirm).sum() / (~dirm).sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--zeroshot-csv", help="optional: id,p_pos,p_neg,p_neu from FinBERT zero-shot (Colab), scored the same way")
    ap.add_argument("--finbert-oof", help="optional: id,p_pos,p_neg,p_neu from the fine-tuned FinBERT, out-of-fold by template (Colab)")
    a = ap.parse_args()
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline, make_union

    d = pd.read_csv(a.csv)
    d["t"] = d.headline.map(template)
    tone = d.tone.to_numpy()
    mk = lambda: make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True),
                                          TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                               LogisticRegression(C=10, max_iter=3000))
    P = np.zeros((len(d), 3))
    for tr, te in GroupKFold(5).split(d, tone, d.t):
        m = mk().fit(d.headline.iloc[tr], tone[tr])
        cls = list(m.classes_)
        P[te] = m.predict_proba(d.headline.iloc[te])[:, [cls.index("positive"), cls.index("negative"), cls.index("neutral")]]
    pp, pn, pz = P.T
    lex = np.array([lexicon_score(h) for h in d.headline])

    def gate(thr):
        s = pp - pn
        return np.where((np.abs(s) >= thr) & (np.maximum(pp, pn) > pz), np.sign(s), 0).astype(int)

    rows = []
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        ml = gate(thr)
        for lthr in (0.3, 0.34):
            ld = np.where(np.abs(lex) < lthr, 0, np.sign(lex)).astype(int)
            for name, dirn in (("tfidf", ml), ("lexicon", ld), ("agree", np.where(ld == ml, ld, 0)),
                               ("lexicon_then_tfidf", np.where(ld != 0, ld, ml))):
                rows.append({"policy": name, "ml_thr": thr, "lex_thr": lthr, **score(dirn, tone)})
    R = pd.DataFrame(rows).drop_duplicates(["policy", "ml_thr", "lex_thr", "direction_acc", "coverage"])
    show = R[(R.lex_thr == 0.3)].round(3)
    print(show.to_string(index=False))
    if a.finbert_oof:
        z = d[["id"]].merge(pd.read_csv(a.finbert_oof), on="id", how="left")
        fs = (z.p_pos - z.p_neg).to_numpy()
        for thr in (0.3, 0.5, 0.7, 0.9):
            fb = np.where((np.abs(fs) >= thr) & (np.maximum(z.p_pos, z.p_neg) > z.p_neu), np.sign(fs), 0).astype(int)
            ld = np.where(np.abs(lex) < 0.3, 0, np.sign(lex)).astype(int)
            for name, dirn in (("finbert", fb), ("finbert_agree_lex", np.where((ld == 0) | (ld == fb), fb, 0)),
                               ("lexicon_then_finbert", np.where(ld != 0, ld, fb))):
                rows.append({"policy": name, "ml_thr": thr, "lex_thr": 0.3, **score(dirn, tone)})
        R = pd.DataFrame(rows).drop_duplicates(["policy", "ml_thr", "lex_thr", "direction_acc", "coverage"])
        show = R[(R.lex_thr == 0.3)].round(3)
        print(show[show.policy.str.contains("finbert")].to_string(index=False))
    # choose: the most coverage among policies with >= 80 % direction accuracy and < 10 % neutral trades; ties -> simpler
    ok = R[(R.direction_acc >= 0.80) & (R.neutral_traded < 0.10)].sort_values(["coverage", "direction_acc"], ascending=False)
    best = (ok.iloc[0] if len(ok) else R.sort_values("direction_acc", ascending=False).iloc[0]).to_dict()
    print("\nchosen:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in best.items()})

    lines = ["# Headline model: grouped cross-validation on the practice set", "",
             f"{len(d)} labelled headlines, {d.t.nunique()} templates; folds hold out whole templates. Bars: direction >= 65% on >= 20 traded, neutral traded < 40%.", "",
             "| policy | tf-idf threshold | direction accuracy | coverage of directional | neutral traded |", "|---|---|---|---|---|"]
    for _, r in show.iterrows():
        lines.append(f"| {r.policy} | {r.ml_thr} | {r.direction_acc:.1%} (n={int(r.n_traded)}) | {r.coverage:.0%} | {r.neutral_traded:.1%} |")
    lines += ["", f"Chosen: **{best['policy']}**, tf-idf threshold {best['ml_thr']}, word-list threshold {best['lex_thr']}: "
              f"{best['direction_acc']:.1%} direction accuracy on {int(best['n_traded'])} directional headlines, {best['neutral_traded']:.1%} of neutral ones traded.",
              "", "Caveat: the word list was written after reading some of these headlines, so its row is optimistic; the tf-idf rows are honest (grouped folds)."]
    if a.zeroshot_csv:
        z = pd.read_csv(a.zeroshot_csv).merge(d[["id", "tone"]], on="id")
        s = z.p_pos - z.p_neg
        for thr in (0.3, 0.5, 0.7, 0.9):
            dirn = np.where((np.abs(s) >= thr) & (np.maximum(z.p_pos, z.p_neg) > z.p_neu), np.sign(s), 0).astype(int)
            r = score(dirn, z.tone.to_numpy())
            lines.append(f"\nFinBERT (zero-shot) at threshold {thr}: direction {r['direction_acc']:.1%}, coverage {r['coverage']:.0%}, neutral traded {r['neutral_traded']:.1%}")
    (ROOT / "evidence").mkdir(exist_ok=True)
    (ROOT / "evidence" / "news_eval.md").write_text("\n".join(lines) + "\n")

    final = mk().fit(d.headline, tone)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(final, ROOT / "models" / "news_tfidf_v1.joblib")
    (ROOT / "models" / "news_policy.json").write_text(json.dumps(
        {"policy": best["policy"], "ml_thr": float(best["ml_thr"]), "lex_thr": float(best["lex_thr"]),
         "cv_direction_acc": round(float(best["direction_acc"]), 4), "cv_coverage": round(float(best["coverage"]), 4),
         "cv_neutral_traded": round(float(best["neutral_traded"]), 4), "n_headlines": int(len(d)), "n_templates": int(d.t.nunique())}, indent=1))
    print("wrote models/news_tfidf_v1.joblib, models/news_policy.json, evidence/news_eval.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())

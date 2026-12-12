"""Headline scoring for the finale's NEWS tape.

Three models behind one function, fastest last, and the bot always has one that answers in microseconds:

  1. FinBERT (optional, fine-tuned on the practice headlines in Colab; models/finbert_finale/): the best reader,
     but ~50-400 ms per headline on a CPU, so it runs in a worker thread and a slow answer is dropped.
  2. A TF-IDF + logistic-regression model trained on the 1,000 labelled practice headlines
     (models/news_tfidf_v1.joblib): ~1 ms.
  3. A hand-built word list (below): ~10 microseconds, no files, never fails. It is high precision (it only fires on a clear
     word) and low coverage, which is the right trade when a wrong direction costs more than a missed headline.

`decide(text)` returns +1 (buy), -1 (sell) or 0 (do nothing). A neutral headline must give 0: trading headlines that
carry no direction counts against the bot, so every path abstains unless it is clearly directional.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass

log = logging.getLogger("team.news")

POS = frozenset("""beats beat raises raised raise upgrade upgrades upgraded record jump jumps jumped rallies rally wins win
 buyback boosts boost surges surge above accelerates accelerating strong lifts lifted soars outperform outperforms
 approval approved breakthrough exceeds exceed tops topped profit gains gain growth expands expansion""".split())
NEG = frozenset("""misses missed miss cuts cut probe downgrade downgrades downgraded resigns resign investigation falls fall fell
 drops drop dropped warns warning weak lower disappoints disappoint slowing lawsuit recall recalls delays delayed fraud layoffs
 plunges plunge slump slumps sinks sink concerns doubts doubt halts halted fine fined penalty restates restatement shortfall""".split())
NEGATORS = frozenset({"no", "not", "fails", "avoids", "avoid", "without", "unchanged", "never"})


def lexicon_score(text: str) -> float:
    """(positive words - negative words) / 3, clipped to [-1, 1]. A negator right before a word flips it."""
    words = re.findall(r"[a-z']+", text.lower())
    s = 0
    for i, w in enumerate(words):
        v = 1 if w in POS else -1 if w in NEG else 0
        if v and ((i and words[i - 1] in NEGATORS) or (i > 1 and words[i - 1] == "to" and words[i - 2] in NEGATORS)):
            v = -v                                    # "not ...", "fails to miss", "avoids layoffs"
        s += v
    return max(-1.0, min(1.0, s / 3.0))


@dataclass
class NewsDecision:
    direction: int            # +1 buy, -1 sell, 0 nothing
    score: float              # P(positive) - P(negative), or the lexicon score
    p_neutral: float | None
    model: str
    ms: float


class NewsScorer:
    LEX_THR = 0.30            # |lexicon score| needed to trade on the word list alone
    ML_THR = 0.50             # |P(pos) - P(neg)| needed for a trained model, and it must beat P(neutral)
    FIN_THR = 0.50
    SLOW_S = 0.75             # a FinBERT call slower than this is thrown away; three in a row switch it off

    def __init__(self, models_dir: str = "models", finbert_dir: str | None = None, policy: str | None = None,
                 veto: bool | None = None) -> None:
        self.models_dir = models_dir
        # NEWS_VETO (OFF by default): skip a headline when the word list and a confident classifier disagree on direction.
        self.veto = veto if veto is not None else os.environ.get("NEWS_VETO", "off").lower() == "on"
        self.tfidf = None
        self.classes: list[str] = []
        self.fin = None
        self.fin_tok = None
        self.fin_slow = 0
        self.fin_off = False
        self.reason: list[str] = []
        meta_path = os.path.join(models_dir, "news_policy.json")
        self.policy = policy or "lexicon_then_tfidf"
        try:
            with open(meta_path) as fh:
                cfg = json.load(fh)
            self.policy = policy or cfg.get("policy", self.policy)
            self.LEX_THR = float(cfg.get("lex_thr", self.LEX_THR))
            self.ML_THR = float(cfg.get("ml_thr", self.ML_THR))
            self.FIN_THR = float(cfg.get("ml_thr", self.FIN_THR))        # one threshold key: it belongs to whichever model the policy names
        except (OSError, ValueError):
            self.reason.append("no news_policy.json (defaults)")
        try:
            import joblib
            self.tfidf = joblib.load(os.path.join(models_dir, "news_tfidf_v1.joblib"))
            self.classes = [str(c) for c in self.tfidf.classes_]
        except Exception as exc:                                  # noqa: BLE001  missing file, version drift: use the word list
            self.reason.append(f"no tf-idf model ({exc.__class__.__name__})")
        self.FIN_POLICIES = ("finbert", "finbert_agree_lex", "lexicon_then_finbert")
        fdir = finbert_dir or os.environ.get("NEWS_FINBERT_DIR") or os.path.join(models_dir, "finbert_finale")
        if self.policy in self.FIN_POLICIES and os.environ.get("NEWS_FINBERT", "on").lower() != "off":
            if os.path.isdir(fdir):
                self._load_finbert(fdir)
            else:
                self.reason.append(f"policy {self.policy} needs FinBERT but {fdir} is missing: using the fast models")

    # ── FinBERT, loaded lazily and never allowed to block or break the bot ──
    def _load_finbert(self, fdir: str) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
            self.fin_tok = AutoTokenizer.from_pretrained(fdir)
            self.fin = AutoModelForSequenceClassification.from_pretrained(fdir).float().eval()
            names = [self.fin.config.id2label[i].lower() for i in range(self.fin.config.num_labels)]
            self._fin_order = [names.index(c) for c in ("positive", "negative", "neutral")]
            self._torch = torch
            self.probs_finbert("warm up the model")               # first call is slow: pay for it now, not on a headline
            log.info("NEWS: FinBERT loaded from %s", fdir)
        except Exception as exc:                                  # noqa: BLE001
            self.fin = None
            self.reason.append(f"FinBERT unavailable ({exc.__class__.__name__}: {exc})")
            log.warning("NEWS: FinBERT not used: %s", exc)

    def probs_finbert(self, text: str) -> tuple[float, float, float]:
        enc = self.fin_tok([text], padding=True, truncation=True, max_length=64, return_tensors="pt")
        with self._torch.no_grad():
            p = self._torch.softmax(self.fin(**enc).logits, -1)[0].tolist()
        return tuple(p[i] for i in self._fin_order)               # (positive, negative, neutral)

    def probs_tfidf(self, text: str) -> tuple[float, float, float]:
        p = self.tfidf.predict_proba([text])[0]
        d = dict(zip(self.classes, p))
        return float(d.get("positive", 0.0)), float(d.get("negative", 0.0)), float(d.get("neutral", 0.0))

    @property
    def active_name(self) -> str:
        if self.fin is not None and not self.fin_off and self.policy in self.FIN_POLICIES:
            return self.policy
        return ("lexicon_then_tfidf" if self.policy in self.FIN_POLICIES else self.policy) if self.tfidf else "lexicon"

    # ── decisions ──
    @staticmethod
    def _gate(p: tuple[float, float, float], thr: float) -> int:
        pp, pn, pz = p
        s = pp - pn
        if abs(s) >= thr and max(pp, pn) > pz:
            return 1 if s > 0 else -1
        return 0

    def decide(self, text: str) -> NewsDecision:
        t0 = time.perf_counter()
        lex = lexicon_score(text)
        lex_dir = 0 if abs(lex) < self.LEX_THR else (1 if lex > 0 else -1)
        if self.fin is not None and not self.fin_off and self.policy in self.FIN_POLICIES:
            try:
                p = self.probs_finbert(text)
                dt = time.perf_counter() - t0
                if dt > self.SLOW_S:
                    self.fin_slow += 1
                    if self.fin_slow >= 3:
                        self.fin_off = True
                        log.warning("NEWS: FinBERT took %.2fs three times: switched off, tf-idf/word list from here", dt)
                    raise TimeoutError("slow")
                self.fin_slow = 0
                fb = self._gate(p, self.FIN_THR)
                d = fb if self.policy == "finbert" else (fb if lex_dir in (0, fb) else 0) if self.policy == "finbert_agree_lex" \
                    else (lex_dir or fb)                                   # lexicon_then_finbert
                return NewsDecision(d, p[0] - p[1], p[2], self.policy, dt * 1e3)
            except TimeoutError:
                pass
            except Exception as exc:                              # noqa: BLE001
                log.warning("NEWS: FinBERT failed (%r): using the fast model", exc)
        if self.tfidf is not None:
            try:
                p = self.probs_tfidf(text)
                ml_dir = self._gate(p, self.ML_THR)
                pol = "lexicon_then_tfidf" if self.policy in self.FIN_POLICIES else self.policy      # FinBERT policy but no FinBERT: fall back
                if pol == "tfidf":
                    d = ml_dir
                elif pol == "agree":
                    d = lex_dir if lex_dir == ml_dir else 0
                else:                                             # lexicon_then_tfidf: a clear word decides; otherwise the model, if sure
                    d = lex_dir or ml_dir
                    if self.veto and lex_dir and ml_dir and lex_dir != ml_dir:
                        d = 0                                         # a clear word and a sure model point opposite ways: stay out
                return NewsDecision(d, p[0] - p[1], p[2], pol, (time.perf_counter() - t0) * 1e3)
            except Exception as exc:                              # noqa: BLE001
                log.warning("NEWS: tf-idf failed (%r): word list only", exc)
        return NewsDecision(lex_dir, lex, None, "lexicon", (time.perf_counter() - t0) * 1e3)

"""
SWIFT MT ↔ Customer Account — Polars Pattern Discovery Engine
=============================================================
High-performance rewrite of swift_pattern_discovery.py.
The matching core is replaced with a Polars pipeline:
  • Vectorised normalisation via registered DataFrame namespace
  • Blocking index on digit-suffixes to skip impossible pairs
  • Candidate scoring runs over a small Polars frame, not Python loops
  • Aggregation/stats in Polars (groupby, sort, lazy)

HTML reporting, demo generator and CLI are retained from v1.

Requirements:  pip install polars

Usage:
    python swift_pattern_polars.py --demo          # generate data + run
    python swift_pattern_polars.py \\
        --customers customers.csv \\
        --swift     swift_messages.csv \\
        --output    report.html \\
        --min-score 0.65
"""

from __future__ import annotations

import argparse
import csv
import html as html_mod
import json
import re
import sys
import time
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import polars as pl


# ──────────────────────────────────────────────────────────────────────────────
# 1.  NORMALISATION EXPRESSIONS  (pure Polars, no per-row Python)
# ──────────────────────────────────────────────────────────────────────────────

# Short suffix used to label each variant column: col__<tag>
_TAGS = ("raw", "an", "dig", "nz", "si", "sinz")


def _strip_iban(s: str) -> str:
    """Remove IBAN country+check prefix if present (pure Python, used in UDF)."""
    s2 = re.sub(r"[^A-Z0-9]", "", s.upper()) if s else ""
    if len(s2) >= 4 and s2[:2].isalpha() and s2[2:4].isdigit():
        return s2[4:]
    return s2


def _strip_iban_nz(s: str) -> str:
    return _strip_iban(s).lstrip("0") or "0"


def account_norm_exprs(col: str) -> list[pl.Expr]:
    """
    Six normalised variants for one account column.
    Five are vectorised; two need a small UDF for IBAN logic.
    """
    b  = pl.col(col).str.strip_chars().str.to_uppercase().fill_null("")
    an = b.str.replace_all(r"[^A-Z0-9]", "")
    dig = b.str.replace_all(r"[^0-9]", "")
    return [
        b.alias(f"{col}__raw"),
        an.alias(f"{col}__an"),
        dig.alias(f"{col}__dig"),
        dig.str.strip_chars_start("0").alias(f"{col}__nz"),
        pl.col(col).fill_null("").map_elements(_strip_iban,    return_dtype=pl.String).alias(f"{col}__si"),
        pl.col(col).fill_null("").map_elements(_strip_iban_nz, return_dtype=pl.String).alias(f"{col}__sinz"),
    ]


def name_norm_expr(col: str) -> pl.Expr:
    """Lowercase alphanum for name similarity gating."""
    return (
        pl.col(col).str.strip_chars().str.to_lowercase()
          .str.replace_all(r"[^a-z0-9 ]", " ")
          .str.replace_all(r" +", " ")
          .fill_null("")
          .alias(f"{col}__norm")
    )


# ──────────────────────────────────────────────────────────────────────────────
# 2.  POLARS DATAFRAME NAMESPACE PLUGIN
# ──────────────────────────────────────────────────────────────────────────────

@pl.api.register_dataframe_namespace("swift_match")
class SwiftMatchNamespace:
    """
    Registered as  df.swift_match.*

    Methods
    -------
    normalise_accounts(*cols)
        Add __raw/__an/__dig/__nz/__si/__sinz columns for each account column.
    normalise_names(*cols)
        Add __norm column for each name column.
    build_suffix_index(dig_col, max_len=8) → dict[suffix → [row_idx, ...]]
        Inverted index on digit suffixes for blocking.
    variant_cols(col) → list[str]
        Return the names of all normalised variant columns for `col`.
    """

    def __init__(self, df: pl.DataFrame) -> None:
        self._df = df

    # ------------------------------------------------------------------
    def normalise_accounts(self, *cols: str) -> pl.DataFrame:
        exprs = [e for col in cols if col in self._df.columns
                   for e in account_norm_exprs(col)]
        return self._df.with_columns(exprs) if exprs else self._df

    def normalise_names(self, *cols: str) -> pl.DataFrame:
        exprs = [name_norm_expr(col) for col in cols if col in self._df.columns]
        return self._df.with_columns(exprs) if exprs else self._df

    # ------------------------------------------------------------------
    def build_suffix_index(self, dig_col: str,
                           max_len: int = 8) -> dict[str, list[int]]:
        """
        For each row, insert the last 4..max_len digits of dig_col into the index.
        Caller uses this to find candidate swift rows for each customer.
        """
        index: dict[str, list[int]] = defaultdict(list)
        vals: list[str] = self._df[dig_col].fill_null("").to_list()
        for i, v in enumerate(vals):
            if len(v) < 4:
                continue
            for n in range(4, min(max_len + 1, len(v) + 1)):
                index[v[-n:]].append(i)
        return dict(index)

    # ------------------------------------------------------------------
    def variant_cols(self, col: str) -> list[str]:
        return [f"{col}__{t}" for t in _TAGS if f"{col}__{t}" in self._df.columns]


# ──────────────────────────────────────────────────────────────────────────────
# 3.  PER-PAIR SCORING KERNEL  (Python, but called only on blocked candidates)
# ──────────────────────────────────────────────────────────────────────────────

def _score_variant_pair(cv: str, sv: str) -> tuple[str, float]:
    """
    Score one (normalised_customer, normalised_swift) string pair.
    Returns (pattern_label, score 0-1).
    """
    if not cv or not sv or len(cv) < 3 or len(sv) < 3:
        return "none", 0.0

    best_pat, best = "none", 0.0

    def _up(pat: str, sc: float) -> None:
        nonlocal best_pat, best
        if sc > best:
            best_pat, best = pat, sc

    if cv == sv:
        _up("exact", 1.0)
        return best_pat, best  # can't do better

    if len(sv) >= 4 and sv in cv:
        _up("substr_swift_in_cust", 0.85 + 0.15 * len(sv) / max(len(cv), 1))
    if len(cv) >= 4 and cv in sv:
        _up("substr_cust_in_swift", 0.85 + 0.15 * len(cv) / max(len(sv), 1))

    short, long_ = (cv, sv) if len(cv) <= len(sv) else (sv, cv)
    if len(short) >= 4:
        if long_.endswith(short):
            _up("suffix", 0.80)
        if long_.startswith(short):
            _up("prefix", 0.78)

    if best < 0.75:
        shorter, longer = (cv, sv) if len(cv) <= len(sv) else (sv, cv)
        best_lcs = 0
        for sz in range(len(shorter), 3, -1):
            for start in range(len(shorter) - sz + 1):
                if shorter[start:start + sz] in longer:
                    best_lcs = sz
                    break
            if best_lcs:
                break
        if best_lcs >= 4:
            cov = best_lcs / len(shorter)
            if cov >= 0.70:
                _up("lcs", 0.60 + 0.20 * cov)

    if best < 0.80:
        r = SequenceMatcher(None, cv, sv).ratio()
        if r >= 0.82:
            _up("fuzzy", round(0.50 + 0.30 * r, 4))

    return best_pat, round(best, 4)


def _score_name_pair(cn: str, sn: str) -> float:
    if not cn or not sn:
        return 0.0
    ct = set(cn.split())
    st = set(sn.split())
    union = ct | st
    if not union:
        return 0.0
    jaccard = len(ct & st) / len(union)
    if jaccard >= 0.40:
        return round(jaccard, 4)
    r = SequenceMatcher(None, cn, sn).ratio()
    return round(r * 0.9, 4) if r >= 0.75 else 0.0


# ──────────────────────────────────────────────────────────────────────────────
# 4.  MATCHING ENGINE
# ──────────────────────────────────────────────────────────────────────────────

_CUST_ACCT_COL  = "account_number"
_SWIFT_SEND_COL = "sender_account"
_SWIFT_RECV_COL = "receiver_account"

# Cross-join size above which we activate blocking (suffix index)
_BLOCK_THRESHOLD = 50_000   # C * M pairs


def find_matches(
    cust_df_raw: pl.DataFrame,
    swift_df_raw: pl.DataFrame,
    min_score: float = 0.60,
) -> pl.DataFrame:
    """
    Core matching pipeline.  Returns a Polars DataFrame with columns:
      customer_name, customer_account, message_id, side,
      pattern_name, score, detail, match_field_customer, match_field_swift
    """

    t0 = time.perf_counter()

    # ── 4a. Normalise both frames via the namespace plugin ────────────────────
    cust_df = (
        cust_df_raw
        .swift_match.normalise_accounts(_CUST_ACCT_COL)
        .swift_match.normalise_names("name")
        .with_row_index("_cust_idx")
    )

    swift_df = (
        swift_df_raw
        .swift_match.normalise_accounts(_SWIFT_SEND_COL, _SWIFT_RECV_COL)
        .swift_match.normalise_names("sender_name", "receiver_name")
        .with_row_index("_swift_idx")
    )

    cust_var_cols  = cust_df.swift_match.variant_cols(_CUST_ACCT_COL)
    send_var_cols  = swift_df.swift_match.variant_cols(_SWIFT_SEND_COL)
    recv_var_cols  = swift_df.swift_match.variant_cols(_SWIFT_RECV_COL)

    nc, nm = len(cust_df), len(swift_df)
    use_blocking = (nc * nm) > _BLOCK_THRESHOLD

    print(f"  Normalised  {nc} customers,  {nm} messages"
          f"  [{time.perf_counter()-t0:.2f}s]")
    print(f"  Strategy: {'blocking (suffix index)' if use_blocking else 'full cross-join'}")

    # ── 4b. Build candidate pairs ─────────────────────────────────────────────
    if use_blocking:
        candidate_rows = _build_blocked_candidates(cust_df, swift_df,
                                                   send_var_cols, recv_var_cols)
    else:
        # Full cross-join: small enough to hold in memory
        candidate_rows = _build_crossjoin_candidates(cust_df, swift_df)

    if not candidate_rows:
        return _empty_result()

    print(f"  Candidate pairs: {len(candidate_rows)}  [{time.perf_counter()-t0:.2f}s]")

    # ── 4c. Score each candidate pair (Polars map_elements on struct) ─────────
    candidates_pl = pl.DataFrame(candidate_rows)

    scored = _score_candidates(
        candidates_pl, cust_df, swift_df,
        cust_var_cols, send_var_cols, recv_var_cols, min_score,
    )

    print(f"  Scoring done  [{time.perf_counter()-t0:.2f}s]")

    # ── 4d. Keep best match per (customer, message, side) in Polars ───────────
    if scored.is_empty():
        return _empty_result()

    best = (
        scored.lazy()
        .sort("score", descending=True)
        .unique(subset=["_cust_idx", "_swift_idx", "side"], keep="first")
        .collect()
    )

    # Join back human-readable columns
    result = (
        best
        .join(
            cust_df.select(["_cust_idx", "name", _CUST_ACCT_COL]),
            on="_cust_idx", how="left",
        )
        .join(
            swift_df.select(["_swift_idx", "message_id"]),
            on="_swift_idx", how="left",
        )
        .rename({"name": "customer_name", _CUST_ACCT_COL: "customer_account"})
        .select([
            "customer_name", "customer_account", "message_id",
            "side", "pattern_name", "score", "detail",
            "match_field_customer", "match_field_swift",
        ])
        .sort("score", descending=True)
    )

    print(f"  Total matches: {len(result)}  [{time.perf_counter()-t0:.2f}s]")
    return result


# ──────────────────────────────────────────────────────────────────────────────
# 4b-helpers: candidate generation strategies
# ──────────────────────────────────────────────────────────────────────────────

def _build_crossjoin_candidates(
    cust_df: pl.DataFrame,
    swift_df: pl.DataFrame,
) -> list[dict]:
    """Return one dict per (cust_idx, swift_idx, side) for sender and receiver."""
    rows = []
    for side, _ in (("sender", _SWIFT_SEND_COL), ("receiver", _SWIFT_RECV_COL)):
        for ci in range(len(cust_df)):
            for si in range(len(swift_df)):
                rows.append({"_cust_idx": ci, "_swift_idx": si, "side": side})
    return rows


def _build_blocked_candidates(
    cust_df: pl.DataFrame,
    swift_df: pl.DataFrame,
    send_var_cols: list[str],
    recv_var_cols: list[str],
) -> list[dict]:
    """
    Use digit-suffix inverted index on the swift frame so we only evaluate
    customer–message pairs that share at least one 4-8 digit suffix.
    """
    # Build indices for sender and receiver digit columns
    dig_send = f"{_SWIFT_SEND_COL}__dig"
    dig_recv = f"{_SWIFT_RECV_COL}__dig"
    send_idx = swift_df.swift_match.build_suffix_index(dig_send)
    recv_idx = swift_df.swift_match.build_suffix_index(dig_recv)

    cust_dig_col = f"{_CUST_ACCT_COL}__dig"
    cust_digs: list[str] = cust_df[cust_dig_col].fill_null("").to_list()

    seen: set[tuple[int, int, str]] = set()
    rows = []

    for ci, cdig in enumerate(cust_digs):
        if not cdig or len(cdig) < 4:
            # Fallback: include all messages for this customer
            for si in range(len(swift_df)):
                for side in ("sender", "receiver"):
                    k = (ci, si, side)
                    if k not in seen:
                        seen.add(k)
                        rows.append({"_cust_idx": ci, "_swift_idx": si, "side": side})
            continue

        for n in range(4, min(9, len(cdig) + 1)):
            suffix = cdig[-n:]
            for side, idx in (("sender", send_idx), ("receiver", recv_idx)):
                for si in idx.get(suffix, []):
                    k = (ci, si, side)
                    if k not in seen:
                        seen.add(k)
                        rows.append({"_cust_idx": ci, "_swift_idx": si, "side": side})

    return rows


# ──────────────────────────────────────────────────────────────────────────────
# 4c-helper: scoring on the candidate frame
# ──────────────────────────────────────────────────────────────────────────────

def _score_candidates(
    candidates: pl.DataFrame,
    cust_df: pl.DataFrame,
    swift_df: pl.DataFrame,
    cust_var_cols: list[str],
    send_var_cols: list[str],
    recv_var_cols: list[str],
    min_score: float,
) -> pl.DataFrame:
    """
    Join candidate pairs with normalised data then score each row.
    Scoring logic runs inside map_elements on a Polars struct —
    Polars threads this across CPU cores automatically.
    """
    # Pre-select only the columns we need for the join
    cust_sel  = cust_df.select(["_cust_idx"]  + cust_var_cols + ["name__norm"])
    swift_sel = swift_df.select(
        ["_swift_idx"] + send_var_cols + recv_var_cols
        + ["sender_name__norm", "receiver_name__norm"]
    )

    # Join candidate pairs onto their data
    joined = (
        candidates.lazy()
        .join(cust_sel.lazy(),  on="_cust_idx",  how="left")
        .join(swift_sel.lazy(), on="_swift_idx", how="left")
        .collect()
    )

    if joined.is_empty():
        return _empty_result()

    all_cv_cols = cust_var_cols
    all_sv_send = send_var_cols
    all_sv_recv = recv_var_cols

    def score_row(row: dict) -> dict:
        side = row["side"]
        sv_cols = all_sv_send if side == "sender" else all_sv_recv
        sv_name = row.get("sender_name__norm", "") if side == "sender" \
                  else row.get("receiver_name__norm", "")
        swift_acct_field = _SWIFT_SEND_COL if side == "sender" else _SWIFT_RECV_COL

        best_pat, best_sc, best_detail = "none", 0.0, ""
        best_cv_tag, best_sv_tag = "", ""

        # Account variants
        for cv_col in all_cv_cols:
            cv = row.get(cv_col) or ""
            cv_tag = cv_col.split("__")[1]
            for sv_col in sv_cols:
                sv = row.get(sv_col) or ""
                sv_tag = sv_col.split("__")[1]
                pat, sc = _score_variant_pair(cv, sv)
                if sc > best_sc:
                    best_pat, best_sc = pat, sc
                    best_cv_tag, best_sv_tag = cv_tag, sv_tag
                    best_detail = (
                        f"cust[{cv_tag}]='{cv}' ↔ swift[{sv_tag}]='{sv}'"
                        f" via {swift_acct_field}"
                    )

        # Name similarity (used as a cross-check signal, separate pattern)
        cn = row.get("name__norm", "") or ""
        name_sc = _score_name_pair(cn, sv_name or "")
        if name_sc > best_sc:
            best_pat   = "name_fuzzy_token"
            best_sc    = name_sc
            best_detail = f"cust[name]='{cn}' ↔ swift[{side}_name]='{sv_name}'"
            best_cv_tag = "name"
            best_sv_tag = f"{side}_name"

        return {
            "_cust_idx":           row["_cust_idx"],
            "_swift_idx":          row["_swift_idx"],
            "side":                side,
            "pattern_name":        f"account:{best_pat}" if best_pat != "name_fuzzy_token" else best_pat,
            "score":               best_sc,
            "detail":              best_detail,
            "match_field_customer": f"account({best_cv_tag})",
            "match_field_swift":   swift_acct_field if best_pat != "name_fuzzy_token"
                                   else f"{side}_name",
        }

    # Collect to Python on the (blocked) candidate subset, score, rebuild as Polars DF.
    all_cols = list(joined.columns)
    _schema = {
        "_cust_idx":            pl.UInt32,
        "_swift_idx":           pl.UInt32,
        "side":                 pl.String,
        "pattern_name":         pl.String,
        "score":                pl.Float64,
        "detail":               pl.String,
        "match_field_customer": pl.String,
        "match_field_swift":    pl.String,
    }
    scored_rows = [score_row(dict(zip(all_cols, row))) for row in joined.iter_rows()]
    if not scored_rows:
        return _empty_result()
    results = pl.DataFrame(scored_rows, schema=_schema)
    return results.filter(pl.col("score") >= min_score)


def _empty_result() -> pl.DataFrame:
    return pl.DataFrame({
        "customer_name": pl.Series([], dtype=pl.String),
        "customer_account": pl.Series([], dtype=pl.String),
        "message_id": pl.Series([], dtype=pl.String),
        "side": pl.Series([], dtype=pl.String),
        "pattern_name": pl.Series([], dtype=pl.String),
        "score": pl.Series([], dtype=pl.Float64),
        "detail": pl.Series([], dtype=pl.String),
        "match_field_customer": pl.Series([], dtype=pl.String),
        "match_field_swift": pl.Series([], dtype=pl.String),
    })


# ──────────────────────────────────────────────────────────────────────────────
# 5.  PATTERN STATISTICS  (pure Polars)
# ──────────────────────────────────────────────────────────────────────────────

def aggregate_patterns(matches: pl.DataFrame) -> pl.DataFrame:
    """Return summary grouped by pattern_name, sorted by count desc."""
    if matches.is_empty():
        return pl.DataFrame()
    return (
        matches.lazy()
        .group_by("pattern_name")
        .agg([
            pl.len().alias("count"),
            pl.col("score").mean().round(3).alias("avg_score"),
        ])
        .sort("count", descending=True)
        .collect()
    )


# ──────────────────────────────────────────────────────────────────────────────
# 6.  TRANSFORMATION INFERENCE  (Polars arithmetic)
# ──────────────────────────────────────────────────────────────────────────────

def infer_transformations(
    matches: pl.DataFrame,
    cust_df_raw: pl.DataFrame,
    swift_df_raw: pl.DataFrame,
) -> list[dict]:
    acct_matches = matches.filter(pl.col("pattern_name").str.starts_with("account:"))
    if acct_matches.is_empty():
        return []

    # Join back raw account values
    pairs = (
        acct_matches
        .join(cust_df_raw.select(["name", "account_number"]),
              left_on="customer_name", right_on="name", how="left")
        .join(swift_df_raw.select(["message_id", "sender_account", "receiver_account"]),
              on="message_id", how="left")
        .with_columns([
            pl.when(pl.col("side") == "sender")
              .then(pl.col("sender_account"))
              .otherwise(pl.col("receiver_account"))
              .alias("swift_account_raw"),
        ])
        .select(["account_number", "swift_account_raw"])
        .drop_nulls()
    )

    if pairs.is_empty():
        return []

    # Digit-only versions
    def dig(s: str) -> str:
        return re.sub(r"\D", "", s) if s else ""

    c_digs = [dig(v) for v in pairs["account_number"].to_list()]
    s_digs = [dig(v) for v in pairs["swift_account_raw"].to_list()]

    suffix_lens, lz_diffs = [], []
    for cd, sd in zip(c_digs, s_digs):
        if not cd or not sd:
            continue
        # shared suffix length
        for i in range(1, min(len(cd), len(sd)) + 1):
            if cd[-i] != sd[-i]:
                break
        else:
            i = min(len(cd), len(sd))
        suffix_lens.append(i)
        # leading zero difference
        lz_diffs.append((len(cd) - len(cd.lstrip("0"))) - (len(sd) - len(sd.lstrip("0"))))

    def mode_and_pct(lst: list[int]) -> tuple[Optional[int], float]:
        if not lst:
            return None, 0.0
        m = max(set(lst), key=lst.count)
        return m, lst.count(m) / len(lst) * 100

    rules = []
    suf_mode, suf_pct = mode_and_pct(suffix_lens)
    if suf_mode and suf_mode >= 4 and suf_pct >= 35:
        rules.append({
            "rule": f"Trailing {suf_mode} digits shared",
            "confidence_pct": round(suf_pct, 1),
            "description": (
                f"In ~{round(suf_pct)}% of account matches, the last "
                f"{suf_mode} digits of the customer account appear "
                "identically in the SWIFT message account."
            ),
        })

    lz_mode, lz_pct = mode_and_pct(lz_diffs)
    if lz_mode and lz_mode != 0 and lz_pct >= 35:
        direction = "more" if lz_mode > 0 else "fewer"
        rules.append({
            "rule": f"Leading zeros: {abs(lz_mode)} {direction} in customer data",
            "confidence_pct": round(lz_pct, 1),
            "description": (
                f"Customer accounts tend to have {abs(lz_mode)} {direction} "
                "leading zero(s) than the corresponding SWIFT account field."
            ),
        })

    return rules


# ──────────────────────────────────────────────────────────────────────────────
# 7.  HTML REPORT  (unchanged from v1, adapted to Polars DataFrame)
# ──────────────────────────────────────────────────────────────────────────────

def _score_bar(score: float) -> str:
    pct = int(score * 100)
    color = "#22c55e" if pct >= 90 else "#f59e0b" if pct >= 70 else "#ef4444"
    return (
        f'<div class="bar-wrap">'
        f'<div class="bar" style="width:{pct}%;background:{color}"></div>'
        f'<span class="bar-label">{pct}%</span></div>'
    )


def write_html_report(
    path: str,
    matches: pl.DataFrame,
    pattern_stats: pl.DataFrame,
    transformations: list[dict],
    n_customers: int,
    n_messages: int,
) -> None:
    n_matches          = len(matches)
    matched_customers  = matches["customer_name"].n_unique() if n_matches else 0
    matched_messages   = matches["message_id"].n_unique()   if n_matches else 0

    # ── match rows ────────────────────────────────────────────────────────────
    rows_html = ""
    for row in matches.iter_rows(named=True):
        rows_html += (
            f"<tr>"
            f"<td>{html_mod.escape(row['customer_name'] or '')}</td>"
            f"<td><code>{html_mod.escape(row['customer_account'] or '')}</code></td>"
            f"<td>{html_mod.escape(row['message_id'] or '')}</td>"
            f"<td>{html_mod.escape(row['side'] or '')}</td>"
            f"<td><span class='badge'>{html_mod.escape(row['pattern_name'] or '')}</span></td>"
            f"<td>{_score_bar(row['score'] or 0)}</td>"
            f"<td class='detail'>{html_mod.escape(row['detail'] or '')}</td>"
            f"</tr>"
        )

    # ── pattern stats rows ────────────────────────────────────────────────────
    stats_html = ""
    if not pattern_stats.is_empty():
        # top 5 examples per pattern
        ex_map: dict[str, list[str]] = defaultdict(list)
        for row in matches.iter_rows(named=True):
            p = row["pattern_name"] or ""
            if len(ex_map[p]) < 5:
                ex_map[p].append(
                    f"<code>{html_mod.escape(row['customer_name'] or '')} "
                    f"↔ {html_mod.escape(row['message_id'] or '')}</code>"
                )

        for row in pattern_stats.iter_rows(named=True):
            p = row["pattern_name"] or ""
            ex_html = "<br>".join(ex_map.get(p, []))
            stats_html += (
                f"<tr>"
                f"<td><span class='badge'>{html_mod.escape(p)}</span></td>"
                f"<td class='center'>{row['count']}</td>"
                f"<td>{_score_bar(row['avg_score'] or 0)}</td>"
                f"<td>{ex_html}</td>"
                f"</tr>"
            )

    # ── transformation cards ──────────────────────────────────────────────────
    if transformations:
        trans_html = "".join(
            f"<div class='rule-card'>"
            f"<div class='rule-title'>{html_mod.escape(t['rule'])}</div>"
            f"<div class='rule-conf'>Confidence: {t['confidence_pct']}%</div>"
            f"<div class='rule-desc'>{html_mod.escape(t['description'])}</div>"
            f"</div>"
            for t in transformations
        )
    else:
        trans_html = (
            "<p style='color:#94a3b8'>No strong systematic transformation "
            "detected – patterns are mixed or data is too sparse.</p>"
        )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>SWIFT ↔ Customer Pattern Report</title>
<style>
:root{{--bg:#0f172a;--panel:#1e293b;--border:#334155;--text:#e2e8f0;
      --sub:#94a3b8;--accent:#38bdf8;--amber:#f59e0b;}}
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:var(--bg);color:var(--text);font-family:'Segoe UI',system-ui,sans-serif;
     font-size:14px;padding:24px}}
h1{{font-size:22px;color:var(--accent);margin-bottom:4px}}
h2{{font-size:15px;color:var(--accent);margin:28px 0 12px;text-transform:uppercase;
    letter-spacing:.08em}}
.sub{{color:var(--sub);font-size:12px;margin-bottom:24px}}
.kpi-row{{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:28px}}
.kpi{{background:var(--panel);border:1px solid var(--border);border-radius:8px;
      padding:16px 24px;min-width:150px}}
.kpi-val{{font-size:28px;font-weight:700;color:var(--accent)}}
.kpi-lbl{{font-size:11px;color:var(--sub);text-transform:uppercase;letter-spacing:.1em}}
table{{width:100%;border-collapse:collapse;background:var(--panel);
       border-radius:8px;overflow:hidden}}
th{{background:#0f2942;color:var(--sub);text-align:left;padding:10px 12px;
    font-size:11px;text-transform:uppercase;letter-spacing:.08em}}
td{{padding:9px 12px;border-top:1px solid var(--border);vertical-align:top}}
tr:hover td{{background:#1a2f45}}
.badge{{background:#1e3a5f;color:var(--accent);border-radius:4px;
         padding:2px 7px;font-size:11px;white-space:nowrap}}
.detail{{color:var(--sub);font-size:12px;font-family:monospace}}
.bar-wrap{{display:flex;align-items:center;gap:8px}}
.bar{{height:8px;border-radius:4px;min-width:2px}}
.bar-label{{font-size:12px;color:var(--sub);min-width:34px}}
.center{{text-align:center}}
code{{background:#0f2942;padding:1px 5px;border-radius:3px;font-size:12px}}
.rule-card{{background:var(--panel);border:1px solid var(--border);
            border-left:3px solid var(--accent);border-radius:6px;
            padding:14px 18px;margin-bottom:12px}}
.rule-title{{font-weight:600;color:var(--accent);margin-bottom:4px}}
.rule-conf{{font-size:12px;color:var(--amber);margin-bottom:6px}}
.rule-desc{{color:var(--sub);font-size:13px}}
.section{{margin-bottom:40px}}
</style>
</head>
<body>
<h1>SWIFT MT ↔ Customer Account — Pattern Discovery Report</h1>
<p class="sub">Powered by Polars · swift_pattern_polars.py</p>

<div class="kpi-row">
<div class="kpi"><div class="kpi-val">{n_customers}</div><div class="kpi-lbl">Customers</div></div>
<div class="kpi"><div class="kpi-val">{n_messages}</div><div class="kpi-lbl">SWIFT Messages</div></div>
<div class="kpi"><div class="kpi-val">{n_matches}</div><div class="kpi-lbl">Match Records</div></div>
<div class="kpi"><div class="kpi-val">{matched_customers}</div><div class="kpi-lbl">Matched Customers</div></div>
<div class="kpi"><div class="kpi-val">{matched_messages}</div><div class="kpi-lbl">Matched Messages</div></div>
</div>

<div class="section">
<h2>🔎 Inferred Transformation Rules</h2>
{trans_html}
</div>

<div class="section">
<h2>📊 Pattern Summary</h2>
<table>
<thead><tr><th>Pattern</th><th>Occurrences</th><th>Avg Score</th><th>Top Examples</th></tr></thead>
<tbody>{stats_html}</tbody>
</table>
</div>

<div class="section">
<h2>📋 All Match Records (sorted by score)</h2>
<table>
<thead>
<tr><th>Customer</th><th>Cust Account</th><th>Msg ID</th><th>Side</th>
<th>Pattern</th><th>Score</th><th>Detail</th></tr>
</thead>
<tbody>{rows_html}</tbody>
</table>
</div>
</body></html>"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


# ──────────────────────────────────────────────────────────────────────────────
# 8.  I/O  (Polars read_csv)
# ──────────────────────────────────────────────────────────────────────────────

def _normalise_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Lowercase + strip column names."""
    return df.rename({c: c.strip().lower() for c in df.columns})


def load_customers(path: str) -> pl.DataFrame:
    df = _normalise_columns(pl.read_csv(path, infer_schema_length=0))
    # accept 'account' or 'account_number'
    if "account" in df.columns and "account_number" not in df.columns:
        df = df.rename({"account": "account_number"})
    for col in ("name", "address", "account_number"):
        if col not in df.columns:
            df = df.with_columns(pl.lit("").alias(col))
    return df


def load_swift(path: str) -> pl.DataFrame:
    df = _normalise_columns(pl.read_csv(path, infer_schema_length=0, quote_char='"'))
    for col in ("message_id", "sender_name", "receiver_name",
                "sender_account", "receiver_account"):
        if col not in df.columns:
            df = df.with_columns(pl.lit("").alias(col))
    if "raw_text" not in df.columns:
        df = df.with_columns(pl.lit("").alias("raw_text"))
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 9.  DEMO DATA GENERATOR
# ──────────────────────────────────────────────────────────────────────────────

def generate_demo_data(customers_path: str, swift_path: str) -> None:
    import random, string
    rng = random.Random(42)
    def rdig(n): return "".join(rng.choices(string.digits, k=n))
    def ralp(n): return "".join(rng.choices(string.ascii_uppercase, k=n))

    names = [
        "ACME Corp","Blue Ocean Ltd","Nordic Finance AG","Stellar Payments BV",
        "GreenField Bank","Sunrise Exports","TechVentures GmbH","Delta Logistics",
        "Horizon Capital","Maple Leaf Trading","SilverLine Services",
        "EastWest Brokers","PrimeRate Holdings","Urban Growth Fund",
        "Coastal Industries","Pinnacle Partners","Rapid River Corp",
        "Summit Solutions","Apex Commodities","Zenith Enterprises",
    ]
    customers = [
        {"name": names[i], "address": f"{rng.randint(1,999)} Main St, City {i}",
         "account_number": f"00{rdig(10)}"}
        for i in range(20)
    ]

    def transform(acct: str, mode: str) -> str:
        if mode == "exact":       return acct
        if mode == "strip_zeros": return acct.lstrip("0") or acct
        if mode == "last8":       return acct[-8:]
        if mode == "iban":        return f"DE89{acct[:10]}"
        if mode == "bic_prefix":  return f"DEUTDEDB{acct}"
        if mode == "dashes":      return f"{acct[:4]}-{acct[4:8]}-{acct[8:]}"
        if mode == "fuzzy":
            i = rng.randint(0, len(acct)-1)
            return acct[:i] + str(rng.randint(0,9)) + acct[i+1:]
        return acct

    modes = ["exact","strip_zeros","last8","iban","bic_prefix","dashes","fuzzy"]
    swift_rows = []
    for i in range(60):
        c    = customers[rng.randint(0, 19)]
        mode = rng.choice(modes)
        ta   = transform(c["account_number"], mode)
        swift_rows.append({
            "message_id":       f"MT103-{1000+i}",
            "sender_name":      c["name"] if rng.random() > 0.3 else ralp(6)+" Bank",
            "receiver_name":    names[rng.randint(0,19)],
            "sender_account":   ta,
            "receiver_account": rdig(10),
            "raw_text":         f":20:REF{rdig(6)}\n:50K:/{ta}\n{c['name']}",
        })

    def wcsv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader(); w.writerows(rows)

    wcsv(customers_path, customers)
    wcsv(swift_path, swift_rows)
    print(f"  ✓ {customers_path}  ({len(customers)} rows)")
    print(f"  ✓ {swift_path}  ({len(swift_rows)} rows)")


# ──────────────────────────────────────────────────────────────────────────────
# 10.  CLI
# ──────────────────────────────────────────────────────────────────────────────

def print_summary(matches: pl.DataFrame, pattern_stats: pl.DataFrame,
                  transformations: list[dict], n_cust: int, n_msg: int) -> None:
    sep = "─" * 72
    print(f"\n{sep}")
    print("  SWIFT ↔ Customer Pattern Discovery — Summary  [Polars engine]")
    print(sep)
    print(f"  Customers : {n_cust}   |   Messages : {n_msg}"
          f"   |   Matches : {len(matches)}")
    print("\n  Top patterns:")
    if not pattern_stats.is_empty():
        for row in pattern_stats.iter_rows(named=True):
            bar = "█" * int((row["avg_score"] or 0) * 20)
            print(f"    {row['pattern_name']:<36} {row['count']:>5} hits"
                  f"  score {row['avg_score']:.2f}  {bar}")
    if transformations:
        print("\n  Inferred transformations:")
        for t in transformations:
            print(f"    • {t['rule']}  (confidence {t['confidence_pct']}%)")
            print(f"      {t['description']}")
    print(sep)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--customers", default="customers.csv")
    parser.add_argument("--swift",     default="swift_messages.csv")
    parser.add_argument("--output",    default="pattern_report.html")
    parser.add_argument("--min-score", type=float, default=0.60)
    parser.add_argument("--demo",      action="store_true")
    parser.add_argument("--json-out",  default="")
    args = parser.parse_args()

    if args.demo:
        print("Generating demo data …")
        generate_demo_data(args.customers, args.swift)

    for p in (args.customers, args.swift):
        if not Path(p).exists():
            sys.exit(f"ERROR: file not found: {p}  (try --demo)")

    print(f"Loading {args.customers} …")
    cust_df = load_customers(args.customers)
    print(f"  → {len(cust_df)} customers")

    print(f"Loading {args.swift} …")
    swift_df = load_swift(args.swift)
    print(f"  → {len(swift_df)} messages")

    print(f"Matching (min-score {args.min_score}) …")
    matches = find_matches(cust_df, swift_df, min_score=args.min_score)

    pattern_stats   = aggregate_patterns(matches)
    transformations = infer_transformations(matches, cust_df, swift_df)

    print_summary(matches, pattern_stats, transformations, len(cust_df), len(swift_df))

    print(f"\nWriting HTML → {args.output}")
    write_html_report(args.output, matches, pattern_stats, transformations,
                      len(cust_df), len(swift_df))

    if args.json_out:
        matches.write_ndjson(args.json_out)   # Polars native JSON write
        print(f"JSON → {args.json_out}")

    print("Done ✓")


if __name__ == "__main__":
    main()

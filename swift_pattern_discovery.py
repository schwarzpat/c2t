"""
SWIFT MT Message ↔ Customer Account Pattern Discovery Tool
===========================================================
Finds how account numbers (and names) in SWIFT MT messages relate
to records in your customer/accounts database.

Usage:
    python swift_pattern_discovery.py \
        --customers customers.csv \
        --swift    swift_messages.csv \
        --output   report.html

CSV formats expected:
  customers.csv  : name, address, account_number   (+ any extra columns)
  swift_messages.csv : message_id, sender_name, receiver_name,
                       sender_account, receiver_account, raw_text
                       (+ any extra columns – all will be searched)

Run with --demo to generate synthetic sample data and run the full analysis.
"""

import argparse
import csv
import html
import itertools
import json
import math
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# 1.  Data classes
# ---------------------------------------------------------------------------

@dataclass
class Customer:
    name: str
    address: str
    account: str
    extra: dict = field(default_factory=dict)

@dataclass
class SwiftMessage:
    message_id: str
    sender_name: str
    receiver_name: str
    sender_account: str
    receiver_account: str
    raw_text: str
    extra: dict = field(default_factory=dict)

@dataclass
class MatchResult:
    customer: Customer
    message: SwiftMessage
    side: str                  # 'sender' | 'receiver'
    pattern_name: str
    score: float               # 0-1
    detail: str
    match_field_customer: str  # which customer field matched
    match_field_swift: str     # which swift field matched


# ---------------------------------------------------------------------------
# 2.  Account normalisation helpers
# ---------------------------------------------------------------------------

def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)

def _alphanum(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", s).upper()

def _strip_iban_country(s: str) -> str:
    """Remove leading 2-letter country code + 2 check digits if IBAN-like."""
    s = _alphanum(s)
    if len(s) >= 4 and s[:2].isalpha() and s[2:4].isdigit():
        return s[4:]
    return s

def _remove_leading_zeros(s: str) -> str:
    return s.lstrip("0") or "0"

def _pad_leading_zeros(s: str, target_len: int) -> str:
    return s.zfill(target_len)

def _normalise_variants(acct: str) -> list[tuple[str, str]]:
    """Return list of (label, normalised_string) for an account number."""
    raw = acct.strip()
    an  = _alphanum(raw)
    dig = _digits(raw)
    variants = [
        ("raw",                  raw.upper()),
        ("alphanum",             an),
        ("digits_only",          dig),
        ("no_leading_zeros",     _remove_leading_zeros(an)),
        ("no_leading_zeros_dig", _remove_leading_zeros(dig)),
        ("strip_iban_country",   _strip_iban_country(raw)),
        ("strip_iban_no_zeros",  _remove_leading_zeros(_strip_iban_country(raw))),
    ]
    return [(lbl, v) for lbl, v in variants if v]


# ---------------------------------------------------------------------------
# 3.  Individual pattern checkers
# ---------------------------------------------------------------------------

def _fuzzy_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()

def check_exact(cust_v: str, swift_v: str) -> Optional[float]:
    return 1.0 if cust_v == swift_v else None

def check_substring_swift_in_cust(cust_v: str, swift_v: str) -> Optional[float]:
    """swift account is a substring of customer account."""
    if len(swift_v) >= 4 and swift_v in cust_v:
        return 0.85 + 0.15 * len(swift_v) / max(len(cust_v), 1)
    return None

def check_substring_cust_in_swift(cust_v: str, swift_v: str) -> Optional[float]:
    """customer account is a substring of swift account."""
    if len(cust_v) >= 4 and cust_v in swift_v:
        return 0.85 + 0.15 * len(cust_v) / max(len(swift_v), 1)
    return None

def check_suffix(cust_v: str, swift_v: str) -> Optional[float]:
    """One ends with the other (min 4 chars overlap)."""
    for short, long in [(cust_v, swift_v), (swift_v, cust_v)]:
        if len(short) >= 4 and long.endswith(short):
            return 0.80
    return None

def check_prefix(cust_v: str, swift_v: str) -> Optional[float]:
    for short, long in [(cust_v, swift_v), (swift_v, cust_v)]:
        if len(short) >= 4 and long.startswith(short):
            return 0.78
    return None

def check_longest_common_substr(cust_v: str, swift_v: str) -> Optional[float]:
    """Longest common substring covers ≥70 % of the shorter string."""
    if not cust_v or not swift_v:
        return None
    shorter = min(cust_v, swift_v, key=len)
    longer  = max(cust_v, swift_v, key=len)
    best = 0
    for size in range(len(shorter), 3, -1):
        for start in range(len(shorter) - size + 1):
            sub = shorter[start:start + size]
            if sub in longer:
                best = size
                break
        if best:
            break
    if best >= 4:
        coverage = best / len(shorter)
        if coverage >= 0.70:
            return 0.60 + 0.20 * coverage
    return None

def check_fuzzy(cust_v: str, swift_v: str) -> Optional[float]:
    ratio = _fuzzy_ratio(cust_v, swift_v)
    if ratio >= 0.82:
        return round(0.50 + 0.30 * ratio, 3)
    return None

def check_name_fuzzy(cust_name: str, swift_name: str) -> Optional[float]:
    """Token-set fuzzy match for names."""
    def tokens(s):
        return set(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())
    ct, st = tokens(cust_name), tokens(swift_name)
    if not ct or not st:
        return None
    inter = ct & st
    union = ct | st
    jaccard = len(inter) / len(union)
    if jaccard >= 0.40:
        return round(jaccard, 3)
    ratio = _fuzzy_ratio(cust_name.lower(), swift_name.lower())
    if ratio >= 0.75:
        return round(ratio * 0.9, 3)
    return None


# ---------------------------------------------------------------------------
# 4.  Core matching engine
# ---------------------------------------------------------------------------

ACCOUNT_PATTERNS = [
    ("exact",                   check_exact),
    ("substring_swift_in_cust", check_substring_swift_in_cust),
    ("substring_cust_in_swift", check_substring_cust_in_swift),
    ("suffix_match",            check_suffix),
    ("prefix_match",            check_prefix),
    ("longest_common_substr",   check_longest_common_substr),
    ("fuzzy_edit_distance",     check_fuzzy),
]

def _all_swift_account_strings(msg: SwiftMessage) -> list[tuple[str, str]]:
    """Return (field_label, raw_value) pairs from all account-like fields."""
    fields = [
        ("sender_account",   msg.sender_account),
        ("receiver_account", msg.receiver_account),
    ]
    # Also search raw text for account-number patterns
    if msg.raw_text:
        for m in re.finditer(r"(?::/|:58[A-Z]:|:59[A-Z]?:|Account:?)\s*([A-Z0-9]{6,34})", msg.raw_text, re.I):
            fields.append(("raw_text_match", m.group(1).strip()))
    return [(lbl, v) for lbl, v in fields if v and v.strip()]

def _all_swift_name_strings(msg: SwiftMessage) -> list[tuple[str, str]]:
    names = [
        ("sender_name",   msg.sender_name),
        ("receiver_name", msg.receiver_name),
    ]
    return [(lbl, v) for lbl, v in names if v and v.strip()]


def find_matches(customers: list[Customer],
                 messages: list[SwiftMessage],
                 min_score: float = 0.60) -> list[MatchResult]:
    results: list[MatchResult] = []

    for cust in customers:
        cust_variants = _normalise_variants(cust.account)

        for msg in messages:
            swift_acct_fields = _all_swift_account_strings(msg)
            swift_name_fields = _all_swift_name_strings(msg)

            best_per_side: dict[str, MatchResult] = {}

            # --- Account number matching ---
            for swift_field_lbl, swift_raw in swift_acct_fields:
                swift_variants = _normalise_variants(swift_raw)

                side = "sender" if "sender" in swift_field_lbl else "receiver"

                for (c_lbl, c_val), (s_lbl, s_val) in itertools.product(cust_variants, swift_variants):
                    if not c_val or not s_val:
                        continue
                    for pat_name, checker in ACCOUNT_PATTERNS:
                        score = checker(c_val, s_val)
                        if score is None or score < min_score:
                            continue
                        detail = (f"cust[{c_lbl}]='{c_val}' ↔ swift[{s_lbl}]='{s_val}'"
                                  f" via swift_field='{swift_field_lbl}'")
                        mr = MatchResult(
                            customer=cust, message=msg, side=side,
                            pattern_name=f"account:{pat_name}",
                            score=score, detail=detail,
                            match_field_customer=f"account({c_lbl})",
                            match_field_swift=swift_field_lbl,
                        )
                        key = side
                        if key not in best_per_side or best_per_side[key].score < score:
                            best_per_side[key] = mr

            # --- Name matching ---
            for swift_field_lbl, swift_name in swift_name_fields:
                side = "sender" if "sender" in swift_field_lbl else "receiver"
                score = check_name_fuzzy(cust.name, swift_name)
                if score and score >= min_score:
                    mr = MatchResult(
                        customer=cust, message=msg, side=side,
                        pattern_name="name:fuzzy_token",
                        score=score,
                        detail=f"cust[name]='{cust.name}' ↔ swift='{swift_name}'",
                        match_field_customer="name",
                        match_field_swift=swift_field_lbl,
                    )
                    key = f"name_{side}"
                    if key not in best_per_side or best_per_side[key].score < score:
                        best_per_side[key] = mr

            results.extend(best_per_side.values())

    return results


# ---------------------------------------------------------------------------
# 5.  Pattern statistics
# ---------------------------------------------------------------------------

@dataclass
class PatternStats:
    pattern_name: str
    count: int
    avg_score: float
    examples: list[MatchResult]

def aggregate_patterns(matches: list[MatchResult]) -> list[PatternStats]:
    groups: dict[str, list[MatchResult]] = defaultdict(list)
    for m in matches:
        groups[m.pattern_name].append(m)
    stats = []
    for pname, ms in sorted(groups.items(), key=lambda x: -len(x[1])):
        avg = sum(m.score for m in ms) / len(ms)
        stats.append(PatternStats(
            pattern_name=pname,
            count=len(ms),
            avg_score=round(avg, 3),
            examples=sorted(ms, key=lambda x: -x.score)[:5],
        ))
    return stats


# ---------------------------------------------------------------------------
# 6.  Transformation inference
# ---------------------------------------------------------------------------

def infer_transformation(matches: list[MatchResult]) -> list[dict]:
    """
    Try to detect a systematic transformation rule from the matched pairs.
    E.g. "SWIFT account = customer account with first 4 chars removed"
    """
    rules = []
    acct_matches = [m for m in matches if m.pattern_name.startswith("account:")]
    if not acct_matches:
        return rules

    offsets: list[int] = []
    suffix_lengths: list[int] = []
    prefix_lengths: list[int] = []
    leading_zero_diffs: list[int] = []

    for m in acct_matches:
        c_dig = _digits(m.customer.account)
        s_dig = _digits(m.message.sender_account if m.side == "sender" else m.message.receiver_account)
        if not c_dig or not s_dig:
            continue

        # suffix overlap
        common = 0
        for i in range(1, min(len(c_dig), len(s_dig)) + 1):
            if c_dig[-i:] == s_dig[-i:]:
                common = i
        if common >= 4:
            suffix_lengths.append(common)

        # leading zeros
        lz_c = len(c_dig) - len(c_dig.lstrip("0"))
        lz_s = len(s_dig) - len(s_dig.lstrip("0"))
        leading_zero_diffs.append(lz_c - lz_s)

    def _mode(lst):
        if not lst:
            return None
        return max(set(lst), key=lst.count)

    mode_suffix = _mode(suffix_lengths)
    if mode_suffix:
        pct = suffix_lengths.count(mode_suffix) / len(acct_matches) * 100
        if pct >= 40:
            rules.append({
                "rule": f"Trailing {mode_suffix} digit(s) shared",
                "confidence_pct": round(pct, 1),
                "description": (
                    f"In ~{round(pct)}% of account matches, the last {mode_suffix} digits "
                    f"of the customer account appear identically in the SWIFT message account."
                ),
            })

    mode_lz = _mode(leading_zero_diffs)
    if mode_lz and mode_lz != 0:
        pct = leading_zero_diffs.count(mode_lz) / len(acct_matches) * 100
        if pct >= 40:
            direction = "more" if mode_lz > 0 else "fewer"
            rules.append({
                "rule": f"Leading zeros differ by {abs(mode_lz)} ({direction} in customer data)",
                "confidence_pct": round(pct, 1),
                "description": (
                    f"Customer accounts tend to have {abs(mode_lz)} {direction} leading zero(s) "
                    f"than the corresponding SWIFT account field."
                ),
            })

    return rules


# ---------------------------------------------------------------------------
# 7.  I/O helpers
# ---------------------------------------------------------------------------

def load_customers(path: str) -> list[Customer]:
    customers = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row = {k.strip().lower(): v.strip() for k, v in row.items()}
            customers.append(Customer(
                name    = row.get("name", ""),
                address = row.get("address", ""),
                account = row.get("account_number", row.get("account", "")),
                extra   = {k: v for k, v in row.items() if k not in ("name", "address", "account_number", "account")},
            ))
    return customers

def load_swift(path: str) -> list[SwiftMessage]:
    messages = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row = {k.strip().lower(): v.strip() for k, v in row.items()}
            messages.append(SwiftMessage(
                message_id      = row.get("message_id", ""),
                sender_name     = row.get("sender_name", ""),
                receiver_name   = row.get("receiver_name", ""),
                sender_account  = row.get("sender_account", ""),
                receiver_account= row.get("receiver_account", ""),
                raw_text        = row.get("raw_text", ""),
                extra           = {k: v for k, v in row.items()
                                   if k not in ("message_id","sender_name","receiver_name",
                                                "sender_account","receiver_account","raw_text")},
            ))
    return messages


# ---------------------------------------------------------------------------
# 8.  Demo data generator
# ---------------------------------------------------------------------------

def generate_demo_data(customers_path: str, swift_path: str):
    """Create synthetic but realistic-looking sample CSVs."""
    import random, string
    rng = random.Random(42)

    def rand_digits(n): return "".join(rng.choices(string.digits, k=n))
    def rand_alpha(n):  return "".join(rng.choices(string.ascii_uppercase, k=n))

    base_accounts = [f"{rand_digits(10)}" for _ in range(20)]
    names = [
        "ACME Corp", "Blue Ocean Ltd", "Nordic Finance AG", "Stellar Payments BV",
        "GreenField Bank", "Sunrise Exports", "TechVentures GmbH", "Delta Logistics",
        "Horizon Capital", "Maple Leaf Trading", "SilverLine Services",
        "EastWest Brokers", "PrimeRate Holdings", "Urban Growth Fund",
        "Coastal Industries", "Pinnacle Partners", "Rapid River Corp",
        "Summit Solutions", "Apex Commodities", "Zenith Enterprises",
    ]
    addresses = [f"{rng.randint(1,999)} Main St, City {i}" for i in range(20)]

    customers_rows = []
    for i in range(20):
        customers_rows.append({
            "name": names[i],
            "address": addresses[i],
            "account_number": f"00{base_accounts[i]}",
        })

    # SWIFT messages with various account transformations
    def transform(acct, mode):
        if mode == "exact":          return acct
        if mode == "strip_zeros":    return acct.lstrip("0") or acct
        if mode == "last8":          return acct[-8:]
        if mode == "iban":           return f"DE89{acct[:10]}"
        if mode == "prefix_bic":     return f"DEUTDEDB{acct}"
        if mode == "with_dashes":    return f"{acct[:4]}-{acct[4:8]}-{acct[8:]}"
        if mode == "partial_fuzzy":
            idx = rng.randint(0, len(acct)-1)
            return acct[:idx] + str(rng.randint(0,9)) + acct[idx+1:]
        return acct

    modes = ["exact","strip_zeros","last8","iban","prefix_bic","with_dashes","partial_fuzzy"]
    swift_rows = []
    for i in range(40):
        cust = customers_rows[rng.randint(0, 19)]
        mode = rng.choice(modes)
        transformed = transform(cust["account_number"], mode)
        swift_rows.append({
            "message_id":       f"MT103-{1000+i}",
            "sender_name":      cust["name"] if rng.random() > 0.3 else rand_alpha(6) + " Bank",
            "receiver_name":    names[rng.randint(0,19)],
            "sender_account":   transformed,
            "receiver_account": f"{rand_digits(10)}",
            "raw_text":         f":20:REF{rand_digits(6)}\n:32A:230501EUR{rng.randint(1000,999999)},\n:50K:/{transformed}\n{cust['name']}\n{cust['address']}",
        })

    def write_csv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    write_csv(customers_path, customers_rows)
    write_csv(swift_path, swift_rows)
    print(f"  ✓ Demo customers → {customers_path}  ({len(customers_rows)} rows)")
    print(f"  ✓ Demo SWIFT     → {swift_path}  ({len(swift_rows)} rows)")


# ---------------------------------------------------------------------------
# 9.  HTML report
# ---------------------------------------------------------------------------

def _score_bar(score: float) -> str:
    pct = int(score * 100)
    color = "#22c55e" if pct >= 90 else "#f59e0b" if pct >= 70 else "#ef4444"
    return (f'<div class="bar-wrap"><div class="bar" style="width:{pct}%;background:{color}"></div>'
            f'<span class="bar-label">{pct}%</span></div>')

def write_html_report(path: str, matches: list[MatchResult],
                      pattern_stats: list[PatternStats],
                      transformations: list[dict],
                      n_customers: int, n_messages: int):
    matched_customers = len({id(m.customer) for m in matches})
    matched_messages  = len({id(m.message)  for m in matches})

    rows_html = ""
    for m in sorted(matches, key=lambda x: -x.score):
        rows_html += f"""
        <tr>
          <td>{html.escape(m.customer.name)}</td>
          <td><code>{html.escape(m.customer.account)}</code></td>
          <td>{html.escape(m.message.message_id)}</td>
          <td>{html.escape(m.side)}</td>
          <td><span class="badge">{html.escape(m.pattern_name)}</span></td>
          <td>{_score_bar(m.score)}</td>
          <td class="detail">{html.escape(m.detail)}</td>
        </tr>"""

    stats_html = ""
    for s in pattern_stats:
        ex_html = "<br>".join(
            f"<code>{html.escape(e.customer.name)} ↔ {html.escape(e.message.message_id)}</code>"
            for e in s.examples
        )
        stats_html += f"""
        <tr>
          <td><span class="badge">{html.escape(s.pattern_name)}</span></td>
          <td class="center">{s.count}</td>
          <td>{_score_bar(s.avg_score)}</td>
          <td>{ex_html}</td>
        </tr>"""

    trans_html = ""
    if transformations:
        for t in transformations:
            trans_html += f"""
            <div class="rule-card">
              <div class="rule-title">{html.escape(t['rule'])}</div>
              <div class="rule-conf">Confidence: {t['confidence_pct']}%</div>
              <div class="rule-desc">{html.escape(t['description'])}</div>
            </div>"""
    else:
        trans_html = "<p style='color:#94a3b8'>No strong systematic transformation rule detected – patterns are likely mixed or data too sparse.</p>"

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>SWIFT ↔ Customer Pattern Report</title>
<style>
  :root {{
    --bg: #0f172a; --panel: #1e293b; --border: #334155;
    --text: #e2e8f0; --sub: #94a3b8; --accent: #38bdf8;
    --green: #22c55e; --amber: #f59e0b; --red: #ef4444;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif;
          font-size: 14px; padding: 24px; }}
  h1 {{ font-size: 22px; color: var(--accent); margin-bottom: 4px; }}
  h2 {{ font-size: 15px; color: var(--accent); margin: 28px 0 12px; text-transform: uppercase;
         letter-spacing: .08em; }}
  .sub {{ color: var(--sub); font-size: 12px; margin-bottom: 24px; }}
  .kpi-row {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 28px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
           padding: 16px 24px; min-width: 150px; }}
  .kpi-val {{ font-size: 28px; font-weight: 700; color: var(--accent); }}
  .kpi-lbl {{ font-size: 11px; color: var(--sub); text-transform: uppercase; letter-spacing: .1em; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--panel);
           border-radius: 8px; overflow: hidden; }}
  th {{ background: #0f2942; color: var(--sub); text-align: left; padding: 10px 12px;
        font-size: 11px; text-transform: uppercase; letter-spacing: .08em; }}
  td {{ padding: 9px 12px; border-top: 1px solid var(--border); vertical-align: top; }}
  tr:hover td {{ background: #1a2f45; }}
  .badge {{ background: #1e3a5f; color: var(--accent); border-radius: 4px;
             padding: 2px 7px; font-size: 11px; white-space: nowrap; }}
  .detail {{ color: var(--sub); font-size: 12px; font-family: monospace; }}
  .bar-wrap {{ display: flex; align-items: center; gap: 8px; }}
  .bar {{ height: 8px; border-radius: 4px; min-width: 2px; }}
  .bar-label {{ font-size: 12px; color: var(--sub); min-width: 34px; }}
  .center {{ text-align: center; }}
  code {{ background: #0f2942; padding: 1px 5px; border-radius: 3px; font-size: 12px; }}
  .rule-card {{ background: var(--panel); border: 1px solid var(--border); border-left: 3px solid var(--accent);
                border-radius: 6px; padding: 14px 18px; margin-bottom: 12px; }}
  .rule-title {{ font-weight: 600; color: var(--accent); margin-bottom: 4px; }}
  .rule-conf {{ font-size: 12px; color: var(--amber); margin-bottom: 6px; }}
  .rule-desc {{ color: var(--sub); font-size: 13px; }}
  .section {{ margin-bottom: 40px; }}
</style>
</head>
<body>
<h1>SWIFT MT ↔ Customer Account — Pattern Discovery Report</h1>
<p class="sub">Generated by swift_pattern_discovery.py</p>

<div class="kpi-row">
  <div class="kpi"><div class="kpi-val">{n_customers}</div><div class="kpi-lbl">Customers</div></div>
  <div class="kpi"><div class="kpi-val">{n_messages}</div><div class="kpi-lbl">SWIFT Messages</div></div>
  <div class="kpi"><div class="kpi-val">{len(matches)}</div><div class="kpi-lbl">Match Records</div></div>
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
    <tr>
      <th>Customer</th><th>Cust Account</th><th>Msg ID</th><th>Side</th>
      <th>Pattern</th><th>Score</th><th>Detail</th>
    </tr>
  </thead>
  <tbody>{rows_html}</tbody>
</table>
</div>

</body></html>"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


# ---------------------------------------------------------------------------
# 10.  CLI + main
# ---------------------------------------------------------------------------

def print_summary(matches, pattern_stats, transformations, n_cust, n_msg):
    sep = "─" * 70
    print(f"\n{sep}")
    print(f"  SWIFT ↔ Customer Pattern Discovery — Summary")
    print(sep)
    print(f"  Customers : {n_cust}   |   SWIFT Messages : {n_msg}")
    print(f"  Total matches found : {len(matches)}")
    print(f"\n  Top patterns:")
    for s in pattern_stats[:8]:
        bar = "█" * int(s.avg_score * 20)
        print(f"    {s.pattern_name:<35}  {s.count:>4} hits   score {s.avg_score:.2f}  {bar}")

    if transformations:
        print(f"\n  Inferred transformations:")
        for t in transformations:
            print(f"    • {t['rule']}  (confidence {t['confidence_pct']}%)")
            print(f"      {t['description']}")
    print(sep)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--customers", default="customers.csv",
                        help="Path to customers CSV (name, address, account_number)")
    parser.add_argument("--swift",     default="swift_messages.csv",
                        help="Path to SWIFT messages CSV")
    parser.add_argument("--output",    default="pattern_report.html",
                        help="Output HTML report path")
    parser.add_argument("--min-score", type=float, default=0.60,
                        help="Minimum match score 0-1 (default 0.60)")
    parser.add_argument("--demo",      action="store_true",
                        help="Generate demo data and run analysis")
    parser.add_argument("--json-out",  default="",
                        help="Also write matches as JSON to this path")
    args = parser.parse_args()

    if args.demo:
        print("Generating demo data …")
        generate_demo_data(args.customers, args.swift)

    if not Path(args.customers).exists():
        sys.exit(f"ERROR: customers file not found: {args.customers}\n"
                 "Tip: use --demo to generate sample data first.")
    if not Path(args.swift).exists():
        sys.exit(f"ERROR: SWIFT messages file not found: {args.swift}\n"
                 "Tip: use --demo to generate sample data first.")

    print(f"Loading customers from  : {args.customers}")
    customers = load_customers(args.customers)
    print(f"  → {len(customers)} customers")

    print(f"Loading SWIFT messages  : {args.swift}")
    messages = load_swift(args.swift)
    print(f"  → {len(messages)} messages")

    print(f"Running pattern matching (min score {args.min_score}) …")
    matches = find_matches(customers, messages, min_score=args.min_score)

    pattern_stats   = aggregate_patterns(matches)
    transformations = infer_transformation(matches)

    print_summary(matches, pattern_stats, transformations, len(customers), len(messages))

    print(f"\nWriting HTML report → {args.output}")
    write_html_report(args.output, matches, pattern_stats, transformations,
                      len(customers), len(messages))

    if args.json_out:
        def mr_to_dict(m: MatchResult) -> dict:
            return {
                "customer_name":    m.customer.name,
                "customer_account": m.customer.account,
                "message_id":       m.message.message_id,
                "side":             m.side,
                "pattern_name":     m.pattern_name,
                "score":            m.score,
                "detail":           m.detail,
            }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump([mr_to_dict(m) for m in matches], f, indent=2)
        print(f"JSON output          → {args.json_out}")

    print("\nDone ✓")


if __name__ == "__main__":
    main()

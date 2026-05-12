[swift_pattern_discovery_howto.md](https://github.com/user-attachments/files/27630849/swift_pattern_discovery_howto.md)
# SWIFT MT ↔ Customer Account — Pattern Discovery Tool
## How to Use

---

## What It Does

When you join your customer and accounts tables you get names, addresses, and account numbers. SWIFT MT messages carry sender and receiver names and accounts — but the account number in the message is rarely an exact copy of what's in your database. It might have leading zeros stripped, only the last eight digits, an IBAN country code prepended, or a completely different format.

This tool reads both sides, tries every sensible normalisation and matching strategy, and tells you **which patterns actually appear in your data** — so you can build a reliable, rule-based reconciliation process.

---

## Requirements

Python 3.10 or newer. No third-party packages needed; everything uses the standard library.

```bash
python --version   # must be 3.10+
```

---

## Input Files

The tool reads two CSV files. Column names are **case-insensitive** and leading/trailing spaces are ignored.

### customers.csv

Exported from your joined customer + accounts table.

| Column | Required | Description |
|---|---|---|
| `name` | yes | Customer or company name |
| `address` | yes | Full address |
| `account_number` | yes | The account number as stored in your system |
| *(any other columns)* | no | Ignored during matching but kept in memory |

Example:

```
name,address,account_number
ACME Corp,123 Main St,0047291038
Blue Ocean Ltd,9 Harbour Rd,0091827364
```

### swift_messages.csv

One row per SWIFT MT message (MT103, MT202, etc.).

| Column | Required | Description |
|---|---|---|
| `message_id` | yes | Unique reference, e.g. `MT103-20240501-001` |
| `sender_name` | yes | Name of the ordering/sending party |
| `receiver_name` | yes | Name of the beneficiary/receiving party |
| `sender_account` | yes | Account number on the sender side |
| `receiver_account` | yes | Account number on the receiver side |
| `raw_text` | no | Full raw MT message body — if supplied, the tool also scans it for account-number patterns in fields 50K, 58A, 59, etc. |
| *(any other columns)* | no | Ignored |

Example:

```
message_id,sender_name,receiver_name,sender_account,receiver_account,raw_text
MT103-001,ACME Corp,Blue Ocean Ltd,47291038,0091827364,:20:REF123...
```

---

## Running the Tool

### Option 1 — Try it with demo data first

Generates 20 synthetic customers and 40 SWIFT messages with a variety of deliberate account transformations, then runs the full analysis:

```bash
python swift_pattern_discovery.py --demo
```

This creates `customers.csv`, `swift_messages.csv`, and `pattern_report.html` in the current directory.

### Option 2 — Use your own data

```bash
python swift_pattern_discovery.py \
  --customers customers.csv \
  --swift     swift_messages.csv \
  --output    report.html
```

### All arguments

| Argument | Default | Description |
|---|---|---|
| `--customers` | `customers.csv` | Path to your customers CSV |
| `--swift` | `swift_messages.csv` | Path to your SWIFT messages CSV |
| `--output` | `pattern_report.html` | Where to write the HTML report |
| `--min-score` | `0.60` | Only keep matches scoring at or above this threshold (0–1) |
| `--json-out` | *(none)* | Also write all matches to a JSON file at this path |
| `--demo` | *(off)* | Generate synthetic demo data before running |

### Tuning the score threshold

The default `--min-score 0.60` is intentionally broad so you see all candidate patterns. Once you understand your data:

- Raise to `0.85` or higher to keep only high-confidence matches for production reconciliation.
- Lower to `0.40` if account numbers are heavily transformed and you want to catch weak signals.

```bash
# Strict mode — high-confidence only
python swift_pattern_discovery.py \
  --customers customers.csv \
  --swift     swift_messages.csv \
  --min-score 0.85

# Also export raw matches for your own analysis
python swift_pattern_discovery.py \
  --customers customers.csv \
  --swift     swift_messages.csv \
  --json-out  matches.json
```

---

## Understanding the Output

### Console summary

Printed immediately after the run:

```
──────────────────────────────────────────────────────────────────────
  SWIFT ↔ Customer Pattern Discovery — Summary
──────────────────────────────────────────────────────────────────────
  Customers : 20   |   SWIFT Messages : 40
  Total matches found : 1501

  Top patterns:
    account:exact                          44 hits   score 1.00  ████████████████████
    account:substring_swift_in_cust        20 hits   score 0.97  ███████████████████
    name:fuzzy_token                       67 hits   score 1.00  ████████████████████

  Inferred transformations:
    • Leading zeros differ by 2 (more in customer data)  (confidence 61%)
      Customer accounts tend to have 2 more leading zeros than the SWIFT account field.
──────────────────────────────────────────────────────────────────────
```

### HTML report sections

Open `pattern_report.html` in any browser — no server needed.

**KPI bar** — at a glance: how many customers and messages were loaded, how many matches were found, and how many of each side were actually matched.

**Inferred Transformation Rules** — the most actionable section. When a systematic pattern is strong enough, the tool names it and gives a confidence percentage. Examples:

- *"Trailing 8 digit(s) shared — 74% confidence"* → the SWIFT message always contains the last 8 digits of your full account number.
- *"Leading zeros differ by 2 — 61% confidence"* → your database stores accounts with two leading zeros that SWIFT strips.

**Pattern Summary table** — every pattern type that fired, ranked by frequency, with average confidence scores and five example matches per pattern.

**All Match Records table** — every individual match, sortable by score, with a detail column showing exactly which normalised form of which field matched which.

---

## Pattern Types Explained

The tool normalises account numbers in several ways (raw, digits-only, IBAN country code stripped, leading zeros removed, etc.) and then checks every combination against these strategies:

| Pattern | What it means |
|---|---|
| `account:exact` | After normalisation the two strings are identical |
| `account:substring_swift_in_cust` | The SWIFT account appears as a substring inside the customer account |
| `account:substring_cust_in_swift` | The customer account appears as a substring inside the SWIFT account |
| `account:suffix_match` | One account ends with the other (minimum 4 characters) |
| `account:prefix_match` | One account starts with the other (minimum 4 characters) |
| `account:longest_common_substr` | The longest shared substring covers ≥70% of the shorter value |
| `account:fuzzy_edit_distance` | Edit-distance similarity ≥82% — catches single-character typos or swaps |
| `name:fuzzy_token` | Customer name and SWIFT sender/receiver name share enough tokens (Jaccard + sequence similarity) |

Each match is scored from 0 to 1. Exact matches score 1.0; fuzzy or partial matches score lower. When the same customer–message pair matches on multiple strategies, only the highest-scoring one is kept per side (sender/receiver).

---

## Preparing Your Data

### Exporting from a database

```sql
-- customers.csv
SELECT
    c.name,
    c.address,
    a.account_number
FROM customers c
JOIN accounts a ON a.customer_id = c.id;
```

Export the result as a CSV with headers. Most database clients (DBeaver, pgAdmin, SQL Server Management Studio) have a built-in export to CSV option.

### Exporting SWIFT messages

If your messages are stored in a database or middleware, export them with the columns listed above. If you have raw MT files, you will need a parser to extract the fields into a CSV first — field 50K for sender, 59 for beneficiary, 32A for amount/date, etc.

### Column name mismatches

If your export uses different column names (e.g. `acct_no` instead of `account_number`), either rename the columns in your CSV or do a quick rename before running:

```python
import pandas as pd
df = pd.read_csv("my_export.csv")
df = df.rename(columns={"acct_no": "account_number", "full_name": "name"})
df.to_csv("customers.csv", index=False)
```

---

## JSON Output

If you pass `--json-out matches.json`, each match is written as an object:

```json
[
  {
    "customer_name":    "ACME Corp",
    "customer_account": "0047291038",
    "message_id":       "MT103-001",
    "side":             "sender",
    "pattern_name":     "account:suffix_match",
    "score":            0.80,
    "detail":           "cust[digits_only]='47291038' ↔ swift[raw]='47291038' via swift_field='sender_account'"
  },
  ...
]
```

This is useful for feeding results into a downstream reconciliation pipeline, loading into a database, or doing further analysis in a notebook.

---

## Troubleshooting

**"No matches found"**
Lower `--min-score` to `0.40` and re-run. If still nothing, check that your account number columns are not empty in the CSVs.

**Too many false positives**
Raise `--min-score` to `0.80` or `0.90`. Also check whether very short account numbers (fewer than 6 digits) are pulling in coincidental substring matches — consider pre-filtering those rows.

**CSV encoding errors**
Save your files as UTF-8 (with or without BOM). The tool handles both. If you exported from Excel, use "CSV UTF-8 (comma delimited)" in the Save As dialog.

**Pattern confidence looks low**
Low confidence often means the transformation is not consistent across all messages — some senders format accounts one way, others another. Check the All Match Records table filtered by high scores to see which senders are consistent and which are not.

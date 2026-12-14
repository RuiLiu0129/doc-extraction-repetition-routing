"""Prepare Form 990 second-domain test set (Paper 3, Dec 13, 2026).

DEVIATION FROM PLAN, documented: the plan (form990-finetuning-plan) and
design v2 §4 specified Dalton HF `mauricedalton/irs-990` gold + ProPublica
`pdf_url` PDFs. As of 2026-12-13 that HF dataset does not exist (author has
only cms-nppes), IRS PDF bulk download is unavailable, and ProPublica PDF
download returns 403 bot-check from this VM. Substitute, same source data:
gold parsed directly from IRS e-file XML (GivingTuesday S3 mirror of the IRS
release), and document text rendered from the same XML in form order with
form labels (ProPublica/IRS PDFs are themselves IRS renderings of this XML;
rendered text preserves the prior-year/current-year column conflict, which
is the phenomenon under test, but has no PDF column-layout artifacts).

Selection: IRS index 2024+2025, RETURN_TYPE=990 (full form, no EZ/PF),
TAX_PERIOD 202312-202411, XML TaxYr=2023 verified, one filing per EIN
(latest submission), random sample (seed 20261213), 200 docs with ~50%
carrying Schedule J. Docs whose rendered text exceeds 170k chars are
replaced (sampling criterion, recorded in manifest; no truncation ever).

Gold fields (13): organization_name, ein (dashed as printed),
tax_period_end (ISO; schema prompt asks YYYY-MM-DD conversion, as Kleister
report_date), CY Part I money fields (contributions, program service
revenue, total revenue, total expenses), EOY balance-sheet fields (assets,
liabilities, net assets), total fundraising expenses, employee count,
top-officer reportable compensation (Part VII max). Money fields enter gold
only when the canonical value is nonzero (a gold "0" is degenerate for
occurrence counting); officer comp only when > 0.

Strata (design v2 §5, same code as main datasets): distinct=2 when the
competing printed value differs (PY vs CY for Part I; BOY vs EOY for
balance sheet; Schedule J max total comp vs Part VII max reportable for
officer comp); occurrences counted on rendered text via norm() substring.

Outputs: data/form990/docs.jsonl (doc_id, text, gold, field_stats, meta),
data/form990/manifest.json (selection + strata stats).
"""
import csv
import io
import json
import os
import random
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1_multipage_smoke import count_occurrences, norm, stratum  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE, "data", "form990")
SEED = 20261213
N_TARGET = 200
MAX_CHARS = 170_000
UA = {"User-Agent": "Mozilla/5.0 (research; paper3-doc-extraction)"}


def fetch(url, timeout=120):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ---------------------------------------------------------------------------
# Step 1: candidate pool from IRS index
# ---------------------------------------------------------------------------

def load_candidates():
    cache = os.path.join(OUT_DIR, "candidates.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    os.makedirs(OUT_DIR, exist_ok=True)
    by_ein = {}
    for year in (2024, 2025):
        url = f"https://apps.irs.gov/pub/epostcard/990/xml/{year}/index_{year}.csv"
        print(f"downloading {url} ...", flush=True)
        raw = fetch(url, timeout=300).decode("utf-8", "replace")
        n = 0
        for row in csv.DictReader(io.StringIO(raw)):
            if row["RETURN_TYPE"] != "990" or row["FILING_TYPE"] != "EFILE":
                continue
            tp = row["TAX_PERIOD"]
            if not ("202312" <= tp <= "202411"):
                continue
            n += 1
            ein = row["EIN"].zfill(9)
            prev = by_ein.get(ein)
            if prev is None or row["OBJECT_ID"] > prev["object_id"]:
                by_ein[ein] = {
                    "ein": ein, "tax_period": tp,
                    "object_id": row["OBJECT_ID"],
                    "name": row["TAXPAYER_NAME"],
                }
        print(f"  {year}: {n} TY2023-window full-990 filings", flush=True)
    cands = list(by_ein.values())
    print(f"unique EINs: {len(cands)}")
    json.dump(cands, open(cache, "w"))
    return cands


# ---------------------------------------------------------------------------
# Step 2: XML parsing -> gold fields
# ---------------------------------------------------------------------------

NS = "{http://www.irs.gov/efile}"


def find_text(root, *names):
    for name in names:
        el = root.find(f".//{NS}{name}")
        if el is not None and el.text and el.text.strip():
            return el.text.strip()
    return None


def find_int(root, *names):
    t = find_text(root, *names)
    if t is None:
        return None
    try:
        return int(float(t))
    except ValueError:
        return None


def parse_filing(xml_bytes):
    root = ET.fromstring(xml_bytes)
    if find_text(root, "TaxYr") != "2023":
        return None
    header = root.find(f".//{NS}ReturnHeader")
    filer = header.find(f"{NS}Filer") if header is not None else None
    name = None
    if filer is not None:
        l1 = filer.find(f".//{NS}BusinessNameLine1Txt")
        l2 = filer.find(f".//{NS}BusinessNameLine2Txt")
        parts = [e.text.strip() for e in (l1, l2) if e is not None and e.text]
        name = " ".join(parts) if parts else None
    ein = find_text(header, "EIN") if header is not None else None
    body = root.find(f".//{NS}IRS990")
    if body is None or not name or not ein:
        return None

    def bi(*names):  # body int
        return find_int(body, *names)

    # Part VII Section A officer rows
    officer_comps = []
    for grp in body.iter(f"{NS}Form990PartVIISectionAGrp"):
        v = find_int(grp, "ReportableCompFromOrgAmt")
        if v is not None:
            officer_comps.append(v)
    sched_j = root.find(f".//{NS}IRS990ScheduleJ") is not None
    schj_totals = []
    if sched_j:
        sj = root.find(f".//{NS}IRS990ScheduleJ")
        for grp in sj.iter():
            if grp.tag.endswith("RltdOrgOfficerTrstKeyEmplGrp") or \
               grp.tag.endswith("OfficerDirectorTrusteeKeyEmplGrp"):
                tot = find_int(grp, "TotalCompensationFilingOrgAmt",
                               "TotalCompensationAmt")
                if tot is not None:
                    schj_totals.append(tot)

    fields = {
        "organization_name": name,
        "ein": f"{ein[:2]}-{ein[2:]}",
        "tax_period_end": find_text(header, "TaxPeriodEndDt"),
        "tax_period_begin": find_text(header, "TaxPeriodBeginDt"),
        "contributions_cy": bi("CYContributionsGrantsAmt"),
        "contributions_py": bi("PYContributionsGrantsAmt"),
        "program_revenue_cy": bi("CYProgramServiceRevenueAmt"),
        "program_revenue_py": bi("PYProgramServiceRevenueAmt"),
        "total_revenue_cy": bi("CYTotalRevenueAmt"),
        "total_revenue_py": bi("PYTotalRevenueAmt"),
        "total_expenses_cy": bi("CYTotalExpensesAmt"),
        "total_expenses_py": bi("PYTotalExpensesAmt"),
        "fundraising_expenses": bi("CYTotalFundraisingExpenseAmt"),
        "assets_eoy": bi("TotalAssetsEOYAmt"),
        "assets_boy": bi("TotalAssetsBOYAmt"),
        "liabilities_eoy": bi("TotalLiabilitiesEOYAmt"),
        "liabilities_boy": bi("TotalLiabilitiesBOYAmt"),
        "net_assets_eoy": bi("NetAssetsOrFundBalancesEOYAmt"),
        "net_assets_boy": bi("NetAssetsOrFundBalancesBOYAmt"),
        "employee_count": bi("TotalEmployeeCnt", "EmployeeCnt"),
        "top_officer_comp": max(officer_comps) if officer_comps else None,
        "schj_max_total_comp": max(schj_totals) if schj_totals else None,
        "has_schedule_j": sched_j,
    }
    core = ["contributions_cy", "program_revenue_cy", "total_revenue_cy",
            "total_expenses_cy", "assets_eoy", "liabilities_eoy",
            "net_assets_eoy", "tax_period_end"]
    if any(fields[k] is None for k in core):
        return None
    return root, fields


# ---------------------------------------------------------------------------
# Step 3: render form-ordered text from XML
# ---------------------------------------------------------------------------

# Form labels for gold-relevant elements (wording from the printed form).
LABELS = {
    "CYContributionsGrantsAmt": "8 Contributions and grants (Part VIII, line 1h) current year",
    "PYContributionsGrantsAmt": "8 Contributions and grants (Part VIII, line 1h) prior year",
    "CYProgramServiceRevenueAmt": "9 Program service revenue (Part VIII, line 2g) current year",
    "PYProgramServiceRevenueAmt": "9 Program service revenue (Part VIII, line 2g) prior year",
    "CYTotalRevenueAmt": "12 Total revenue (add lines 8 through 11) current year",
    "PYTotalRevenueAmt": "12 Total revenue (add lines 8 through 11) prior year",
    "CYTotalExpensesAmt": "18 Total expenses (add lines 13-17) current year",
    "PYTotalExpensesAmt": "18 Total expenses (add lines 13-17) prior year",
    "CYTotalFundraisingExpenseAmt": "16b Total fundraising expenses (Part IX, column (D), line 25)",
    "TotalAssetsEOYAmt": "20 Total assets (Part X, line 16) end of year",
    "TotalAssetsBOYAmt": "20 Total assets (Part X, line 16) beginning of year",
    "TotalLiabilitiesEOYAmt": "21 Total liabilities (Part X, line 26) end of year",
    "TotalLiabilitiesBOYAmt": "21 Total liabilities (Part X, line 26) beginning of year",
    "NetAssetsOrFundBalancesEOYAmt": "22 Net assets or fund balances (Part X, line 32) end of year",
    "NetAssetsOrFundBalancesBOYAmt": "22 Net assets or fund balances (Part X, line 32) beginning of year",
    "TotalEmployeeCnt": "5 Total number of individuals employed in calendar year 2023 (Part V, line 2a)",
    "ReportableCompFromOrgAmt": "(D) Reportable compensation from the organization (W-2/1099-MISC)",
}

PART_TITLES = {
    "IRS990": "Form 990 Return of Organization Exempt From Income Tax",
    "IRS990ScheduleJ": "Schedule J (Form 990) Compensation Information",
    "IRS990ScheduleO": "Schedule O (Form 990) Supplemental Information",
    "IRS990ScheduleA": "Schedule A (Form 990) Public Charity Status",
    "IRS990ScheduleD": "Schedule D (Form 990) Supplemental Financial Statements",
    "IRS990ScheduleG": "Schedule G (Form 990) Supplemental Information Regarding Fundraising",
    "IRS990ScheduleI": "Schedule I (Form 990) Grants and Other Assistance",
    "IRS990ScheduleR": "Schedule R (Form 990) Related Organizations",
}

SKIP = {"PreparerFirmEIN", "BusinessNameControlTxt", "PhoneNum",
        "PreparerPersonNm", "PreparerFirmName", "PTIN", "SoftwareId",
        "SoftwareVersionNum", "ReturnTypeCd", "TaxYr"}


def humanize(name):
    s = re.sub(r"(Amt|Cnt|Ind|Txt|Cd|Dt|Grp|Nm)$", "", name)
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s)
    s = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", s)
    s = s.replace("PY ", "").replace("CY ", "").replace("BOY", "beginning of year") \
         .replace("EOY", "end of year")
    if name.startswith("PY"):
        s += " prior year"
    if name.startswith("CY"):
        s += " current year"
    return s.strip()


def fmt_value(name, text):
    t = text.strip()
    if re.fullmatch(r"-?\d+", t) and (name.endswith("Amt") or name.endswith("Cnt")):
        return f"{int(t):,}"
    return t


def render_element(el, lines, depth=0):
    name = el.tag.rsplit("}", 1)[-1]
    if name in SKIP:
        return
    children = list(el)
    if not children:
        if el.text and el.text.strip():
            label = LABELS.get(name) or humanize(name)
            lines.append(f"{label}: {fmt_value(name, el.text)}")
        return
    if name in PART_TITLES:
        lines.append("")
        lines.append(PART_TITLES[name])
    elif depth <= 2 and name.endswith("Grp"):
        lines.append(f"[{humanize(name)}]")
    for c in children:
        render_element(c, lines, depth + 1)


MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def fmt_date(iso):
    if not iso or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", iso):
        return iso or ""
    y, m, d = iso.split("-")
    return f"{MONTHS[int(m)-1]} {int(d)}, {y}"


def render_text(root, f):
    lines = [
        "Form 990 (2023) Return of Organization Exempt From Income Tax",
        f"For the 2023 calendar year, or tax year beginning {fmt_date(f['tax_period_begin'])} and ending {fmt_date(f['tax_period_end'])}",
        f"Name of organization: {f['organization_name']}",
        f"Employer identification number: {f['ein']}",
        "",
        "Part I Summary",
        "(A) Prior Year (B) Current Year",
    ]
    body = root.find(f".//{NS}IRS990")
    render_element(body, lines)
    for sched in ("IRS990ScheduleA", "IRS990ScheduleD", "IRS990ScheduleG",
                  "IRS990ScheduleI", "IRS990ScheduleJ", "IRS990ScheduleO",
                  "IRS990ScheduleR"):
        el = root.find(f".//{NS}{sched}")
        if el is not None:
            render_element(el, lines)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Step 4: gold + strata
# ---------------------------------------------------------------------------

def build_gold(f):
    """(gold pairs, field_stats) — canonical occurrence per design v2 §5."""
    gold, stats = [], {}

    def add(key, value, distinct):
        gold.append((key, str(value)))
        stats[key] = {"distinct": distinct, "n_annot": 1}

    def money(key, cy, competing):
        if cy is None or cy == 0:
            return
        distinct = 2 if (competing is not None and competing != cy) else 1
        add(key, cy, distinct)

    add("organization_name", f["organization_name"], 1)
    add("ein", f["ein"], 1)
    add("tax_period_end", f["tax_period_end"], 1)
    money("contributions_and_grants_current_year",
          f["contributions_cy"], f["contributions_py"])
    money("program_service_revenue_current_year",
          f["program_revenue_cy"], f["program_revenue_py"])
    money("total_revenue_current_year", f["total_revenue_cy"], f["total_revenue_py"])
    money("total_expenses_current_year", f["total_expenses_cy"], f["total_expenses_py"])
    money("total_assets_end_of_year", f["assets_eoy"], f["assets_boy"])
    money("total_liabilities_end_of_year", f["liabilities_eoy"], f["liabilities_boy"])
    money("net_assets_end_of_year", f["net_assets_eoy"], f["net_assets_boy"])
    money("total_fundraising_expenses", f["fundraising_expenses"], None)
    if f["employee_count"]:
        add("employee_count", f["employee_count"], 1)
    if f["top_officer_comp"]:
        distinct = 2 if (f["schj_max_total_comp"] is not None
                         and f["schj_max_total_comp"] != f["top_officer_comp"]) else 1
        add("top_officer_reportable_compensation", f["top_officer_comp"], distinct)
    return gold, stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def download_xml(cand):
    url = ("https://gt990datalake-rawdata.s3.amazonaws.com/EfileData/XmlFiles/"
           f"{cand['object_id']}_public.xml")
    try:
        return cand, fetch(url, timeout=60)
    except Exception as e:  # noqa: BLE001
        return cand, None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cands = load_candidates()
    rng = random.Random(SEED)
    rng.shuffle(cands)
    pool = cands[:1200]
    print(f"candidate pool: {len(pool)} (seed {SEED})")

    parsed = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for cand, xml in ex.map(download_xml, pool):
            if xml is None:
                continue
            try:
                out = parse_filing(xml)
            except ET.ParseError:
                continue
            if out is None:
                continue
            root, fields = out
            text = render_text(root, fields)
            if len(text) > MAX_CHARS:
                continue
            parsed.append((cand, fields, text))
    n_schj = sum(1 for _, f, _ in parsed if f["has_schedule_j"])
    print(f"parsed usable: {len(parsed)} (with Schedule J: {n_schj})")

    with_j = [p for p in parsed if p[1]["has_schedule_j"]]
    without_j = [p for p in parsed if not p[1]["has_schedule_j"]]
    rng.shuffle(with_j)
    rng.shuffle(without_j)
    selected = with_j[: N_TARGET // 2] + without_j[: N_TARGET - N_TARGET // 2]
    if len(selected) < N_TARGET:
        rest = with_j[N_TARGET // 2:] + without_j[N_TARGET - N_TARGET // 2:]
        selected += rest[: N_TARGET - len(selected)]
    rng.shuffle(selected)
    print(f"selected: {len(selected)} "
          f"(Schedule J: {sum(1 for _, f, _ in selected if f['has_schedule_j'])})")

    docs = []
    strata_counts = Counter()
    field_counts = Counter()
    for i, (cand, fields, text) in enumerate(selected):
        gold, stats = build_gold(fields)
        doc = {
            "doc_id": f"form990-{i}",
            "text": text,
            "gold": gold,
            "field_stats": stats,
            "meta": {"ein": cand["ein"], "object_id": cand["object_id"],
                     "tax_period": cand["tax_period"],
                     "has_schedule_j": fields["has_schedule_j"],
                     "text_chars": len(text)},
        }
        docs.append(doc)
        norm_text = norm(text)
        for key, value in gold:
            field_counts[key] += 1
            n_occ = norm_text.count(norm(value)) if len(norm(value)) >= 2 else 0
            strata_counts[stratum(n_occ, stats[key]["distinct"], 1)] += 1

    with open(os.path.join(OUT_DIR, "docs.jsonl"), "w") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    lens = sorted(d["meta"]["text_chars"] for d in docs)
    manifest = {
        "n_docs": len(docs),
        "seed": SEED,
        "selection": "IRS index 2024+2025, RETURN_TYPE=990, TAX_PERIOD "
                     "202312-202411, XML TaxYr=2023, one per EIN, random, "
                     "~50% Schedule J, rendered text <=170k chars",
        "text_source": "rendered from IRS e-file XML in form order "
                       "(Dalton HF dataset nonexistent; ProPublica PDF 403; "
                       "IRS PDF bulk unavailable) — see prepare_form990.py",
        "schedule_j_docs": sum(1 for d in docs if d["meta"]["has_schedule_j"]),
        "text_chars": {"min": lens[0], "median": lens[len(lens)//2],
                       "max": lens[-1]},
        "gold_fields_total": sum(field_counts.values()),
        "field_counts": dict(field_counts),
        "strata_counts": dict(strata_counts),
    }
    json.dump(manifest, open(os.path.join(OUT_DIR, "manifest.json"), "w"),
              indent=1)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()

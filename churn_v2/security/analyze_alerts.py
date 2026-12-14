"""Analyse GitHub code-scanning (Trivy) alerts exported with
`gh api .../code-scanning/alerts --paginate > alerts.json`.

Usage: python churn_v2/security/analyze_alerts.py <alerts.json> <out_prefix>
Writes <out_prefix>_alerts.csv and <out_prefix>_summary.json.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

SEV = ["critical", "high", "medium", "low"]


def load(path: str) -> list[dict]:
    raw = Path(path).read_text(encoding="utf-8").strip()
    return json.loads("[" + re.sub(r"\]\s*\[", ",", raw)[1:-1] + "]") if raw.startswith("[") else []


def field(msg: str, name: str):
    m = re.search(rf"^{name}: (.*)$", msg, flags=re.M)
    return m.group(1).strip() if m else None


def classify_location(category: str, path: str) -> str:
    if category == "trivy-fs":
        return "repo-manifest (fs scan)"
    if path.startswith(("usr/local/lib/python", "usr/lib/python", "opt/venv")):
        return "image: python site-packages"
    return "image: OS package / other"


def main(src: str, prefix: str):
    rows = []
    for a in load(src):
        inst = a["most_recent_instance"]
        msg = inst["message"]["text"]
        rows.append({
            "number": a["number"],
            "cve": a["rule"]["id"],
            "severity": a["rule"].get("security_severity_level"),
            "rule_type": a["rule"]["name"],  # LanguageSpecificPackageVulnerability | OsPackageVulnerability
            "category": inst.get("category"),
            "path": inst["location"]["path"],
            "package": field(msg, "Package"),
            "installed": field(msg, "Installed Version"),
            "fixed": field(msg, "Fixed Version"),
        })
    df = pd.DataFrame(rows)
    df["location_class"] = [classify_location(c, p) for c, p in zip(df["category"], df["path"])]
    df["fix_available"] = df["fixed"].fillna("").str.len() > 0
    df.to_csv(f"{prefix}_alerts.csv", index=False)
    summary = {
        "alerts_total": int(len(df)),
        "alerts_by_severity": df["severity"].value_counts().reindex(SEV, fill_value=0).to_dict(),
        "unique_cves_by_severity": df.drop_duplicates("cve")["severity"].value_counts().reindex(SEV, fill_value=0).to_dict(),
        "unique_cves_total": int(df["cve"].nunique()),
        "unique_package_versions": int(df[["package", "installed"]].drop_duplicates().shape[0]),
        "alerts_by_category": df["category"].value_counts().to_dict(),
        "alerts_by_location_class": df["location_class"].value_counts().to_dict(),
        "alerts_by_rule_type": df["rule_type"].value_counts().to_dict(),
        "alerts_fix_available": int(df["fix_available"].sum()),
        "alerts_no_fix": int((~df["fix_available"]).sum()),
        "crit_high_by_package": (
            df[df["severity"].isin(["critical", "high"])].groupby(["package", "installed"])
            .agg(alerts=("cve", "size"), unique_cves=("cve", "nunique"),
                 critical=("severity", lambda s: int((s == "critical").sum())),
                 categories=("category", lambda s: sorted(set(s))),
                 fixed=("fixed", lambda s: sorted({x for x in s if x})[-1:] or ["none"]))
            .sort_values(["critical", "unique_cves"], ascending=False).reset_index().to_dict(orient="records")
        ),
    }
    Path(f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    s = main(sys.argv[1], sys.argv[2])
    print(json.dumps({k: v for k, v in s.items() if k != "crit_high_by_package"}, indent=1))
    for r in s["crit_high_by_package"][:40]:
        print(r["package"], r["installed"], "alerts", r["alerts"], "uniq", r["unique_cves"], "crit", r["critical"], r["categories"], "fix->", r["fixed"])

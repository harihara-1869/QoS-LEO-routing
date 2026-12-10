"""Publish a main comparative table without zero-transition initialization rows."""
import copy
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "runs/scenario_policy_comparison_20261205"
SOURCE_JSON = SOURCE_DIR / "scenario_comparison.json"
SOURCE_HTML = SOURCE_DIR / "scenario_comparison.html"
INIT_KEY = "untrained_compact"


def main():
    original = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    main_data = copy.deepcopy(original)
    initialization_rows = [x for x in original["cases"] if x.get("policy") == INIT_KEY]
    main_data["cases"] = [x for x in original["cases"] if x.get("policy") != INIT_KEY]
    for name in ("stress_macro_means", "stress_minus_same_split_nominal_macro_differences",
                 "paired_stress_differences_trained_compact_minus_comparator"):
        if INIT_KEY in main_data.get(name, {}):
            main_data[name].pop(INIT_KEY)
    initialization = {
        "purpose": "internal initialization ablation; excluded from the main comparative table",
        "setup": original.get("untrained_initialization", {}),
        "scenario_rows": initialization_rows,
        "stress_macro_means": original.get("stress_macro_means", {}).get(INIT_KEY, {}),
        "stress_minus_same_split_nominal_macro_differences": original.get(
            "stress_minus_same_split_nominal_macro_differences", {}).get(INIT_KEY, {}),
        "paired_trained_minus_untrained": original.get(
            "paired_stress_differences_trained_compact_minus_comparator", {}).get(INIT_KEY, {}),
    }
    main_json = SOURCE_DIR / "scenario_comparison_main.json"
    init_json = SOURCE_DIR / "scenario_comparison_initialization_ablation.json"
    main_json.write_text(json.dumps(main_data, indent=2) + "\n", encoding="utf-8")
    init_json.write_text(json.dumps(initialization, indent=2) + "\n", encoding="utf-8")

    html = SOURCE_HTML.read_text(encoding="utf-8")
    html = re.sub(r"<tr\b[^>]*>.*?Untrained Compact NS-CRPO.*?</tr>", "", html, flags=re.S)
    html = html.replace("nine policies", "eight policies")
    html = html.replace(
        "Untrained Compact is one deterministic zero-transition reconstruction from the original Compact architecture and initialization seed 42. ",
        "Zero-transition initialization results are retained in a separate internal ablation artifact. ")
    html = html.replace('href="scenario_comparison.json"', 'href="scenario_comparison_main.json"')
    html = html.replace(
        "Download exact scenario metrics, counts and paired comparisons (JSON)",
        "Download main-table metrics, counts and paired comparisons (JSON)")
    html = html.replace("</body>",
                        '<p><a href="scenario_comparison_initialization_ablation.json">Internal initialization ablation (not a main-table policy)</a></p></body>')
    main_html = SOURCE_DIR / "scenario_comparison_main.html"
    main_html.write_text(html, encoding="utf-8")
    print(main_html)
    print(main_json)
    print(init_json)


if __name__ == "__main__":
    main()

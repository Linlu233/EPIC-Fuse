from __future__ import annotations

import json
import statistics
from pathlib import Path

from build_paper_style_revision_tables import (
    REVISION,
    latex_table,
    latex_text,
    markdown_table,
    number,
    paired,
    style_latex,
    style_markdown,
)


ROOT = REVISION.parents[1]
OUTPUT = REVISION / "tables_paper_style_reorganized"
DATASETS = [
    ("DBLP", "DBLP"),
    ("PubMed", "PubMed"),
    ("Amazon Photo", "Amazon Photo"),
    ("CoRA", "CoRA"),
    ("Twitch-EN", "Twitch-EN"),
    ("Coauthor CS", "Coauthor CS"),
]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def p_text(value) -> str:
    if value is None:
        return "NA"
    value = float(value)
    if value == 0:
        return "<0.001"
    return f"{value:.4f}" if value >= 0.001 else f"{value:.2e}"


def source_dataset(dataset_name: str) -> str:
    return dataset_name


def build_table_iii():
    records = {
        record["dataset_display"]: record
        for record in load(REVISION / "formal_external_statistics.json")["paired_results"]
        if record["metric"] == "ranking.symmetric.MRR" and record["dataset_display"] in {label for _, label in DATASETS}
    }
    rows = []
    latex_rows = []
    for _, label in DATASETS:
        record = records[label]
        positive = sum(delta > 0 for delta in record["deltas"])
        proposed = f"{record['proposed_mean']:.6f}"
        rows.append([
            label,
            f"{record['baseline_mean']:.6f}",
            style_markdown(proposed, best=record["delta_mean"] > 0),
            f"{record['delta_mean']:+.6f}",
            f"[{record['delta_95_ci'][0]:+.6f}, {record['delta_95_ci'][1]:+.6f}]",
            f"{record['cohens_dz']:+.3f}",
            f"{positive}/10",
            p_text(record["paired_t"].get("p_holm_confirmatory")),
        ])
        latex_rows.append([
            latex_text(label),
            f"{record['baseline_mean']:.6f}",
            style_latex(proposed, best=record["delta_mean"] > 0),
            f"{record['delta_mean']:+.6f}",
            f"[{record['delta_95_ci'][0]:+.6f}, {record['delta_95_ci'][1]:+.6f}]",
            f"{record['cohens_dz']:+.3f}",
            f"{positive}/10",
            p_text(record["paired_t"].get("p_holm_confirmatory")),
        ])
    headers = ["Dataset", "ASLAM MRR", "EPIC-Fuse MRR", "Delta", "95% CI", "dz", "Positive seeds", "Holm p"]
    markdown = "# TABLE III\n\nUNCERTAINTY-AWARE PAIRED RANKING COMPARISON\n\n" + markdown_table(headers, rows) + "\n\nMRR is the confirmatory ranking family with Holm correction across the six retained non-IoT datasets.\n"
    latex = latex_table("Uncertainty-aware paired ranking comparison. MRR is the confirmatory family with Holm correction across the six retained non-IoT datasets.", "tab:non-iot-uncertainty", [latex_text(header) for header in headers], latex_rows, "lrrrrrrr")
    return markdown, latex


def build_table_iv():
    payload = load(REVISION / "formal_external_statistics.json")["paired_results"]
    records = {(record["dataset_display"], record["metric"]): record for record in payload if record["dataset_display"] in {label for _, label in DATASETS}}
    metrics = ["ranking.symmetric.MRR", "ranking.symmetric.Hits@10", "ranking.symmetric.Hits@50", "ranking.symmetric.Hits@100"]
    rows = []
    latex_rows = []
    for _, label in DATASETS:
        baseline_values = []
        proposed_values = []
        for metric in metrics:
            record = records[(label, metric)]
            baseline_values.append(number(record["baseline_mean"], 4))
            proposed_values.append(number(record["proposed_mean"], 4))
        rows.append([label, "/".join(baseline_values), "/".join(proposed_values)])
        latex_rows.append([latex_text(label), "/".join(baseline_values), "/".join(proposed_values)])
    macro_rows = []
    for metric in metrics:
        record_list = [records[(label, metric)] for _, label in DATASETS]
        macro_rows.append((statistics.mean(r["baseline_mean"] for r in record_list), statistics.mean(r["proposed_mean"] for r in record_list)))
    rows.append(["Macro average", "/".join(number(item[0], 4) for item in macro_rows), "/".join(number(item[1], 4) for item in macro_rows)])
    latex_rows.append(["Macro average", "/".join(number(item[0], 4) for item in macro_rows), "/".join(number(item[1], 4) for item in macro_rows)])
    headers = ["Dataset", "ASLAM MRR/H@10/H@50/H@100", "EPIC-Fuse MRR/H@10/H@50/H@100"]
    markdown = "# TABLE IV\n\nTOP-OF-RANKING PROFILE UNDER 1,000 NEGATIVES PER QUERY\n\n" + markdown_table(headers, rows) + "\n\nValues are symmetric ranking means; entries are ordered as MRR/Hits@10/Hits@50/Hits@100.\n"
    latex = latex_table("Top-of-ranking profile under 1,000 negatives per query. Entries are ordered as MRR/Hits@10/Hits@50/Hits@100.", "tab:non-iot-ranking-profile", [latex_text(header) for header in headers], latex_rows, "lcc")
    return markdown, latex


def build_table_v():
    payload = load(REVISION / "factorial_statistics.json")
    records = {(record["dataset"], record["factor"], record["metric"]): record for record in payload["main_effects"]}
    dataset_keys = ["DBLP", "PubMed", "Amazon_Photo", "CoRA", "Twitch_EN", "Coauthor_CS"]
    labels = {"Amazon_Photo": "Amazon Photo", "Twitch_EN": "Twitch-EN", "Coauthor_CS": "Coauthor CS"}
    factors = [("enhanced_backbone", "Enhanced backbone"), ("ssaf_head", "EPIC interaction head"), ("adaptive_gate", "Adaptive gate")]
    rows = []
    latex_rows = []
    for dataset_key in dataset_keys:
        label = labels.get(dataset_key, dataset_key)
        row = [label]
        latex_row = [latex_text(label)]
        for factor_key, _ in factors:
            auc = records[(dataset_key, factor_key, "AUC")]["mean_delta"]
            ap = records[(dataset_key, factor_key, "AP")]["mean_delta"]
            value = f"{auc:+.4f}/{ap:+.4f}"
            row.append(value)
            latex_row.append(value)
        rows.append(row)
        latex_rows.append(latex_row)
    mean_row = ["Mean"]
    latex_mean_row = ["Mean"]
    for factor_key, _ in factors:
        auc_values = [records[(dataset_key, factor_key, "AUC")]["mean_delta"] for dataset_key in dataset_keys]
        ap_values = [records[(dataset_key, factor_key, "AP")]["mean_delta"] for dataset_key in dataset_keys]
        value = f"{statistics.mean(auc_values):+.4f}/{statistics.mean(ap_values):+.4f}"
        mean_row.append(style_markdown(value, best=factor_key == "ssaf_head"))
        latex_mean_row.append(style_latex(value, best=factor_key == "ssaf_head"))
    rows.append(mean_row)
    latex_rows.append(latex_mean_row)
    headers = ["Dataset", "Enhanced backbone Delta AUC/AP", "EPIC head Delta AUC/AP", "Adaptive gate Delta AUC/AP"]
    markdown = "# TABLE V\n\nINDEPENDENT FACTORIAL COMPONENT EFFECTS\n\n" + markdown_table(headers, rows) + "\n\nEach cell reports factor-on minus factor-off Delta AUC/Delta AP from the paired `2x2x2` experiment.\n"
    latex = latex_table("Independent factorial component effects. Each cell reports factor-on minus factor-off Delta AUC/Delta AP from the paired $2\\times2\\times2$ experiment.", "tab:non-iot-factorial-effects", [latex_text(header) for header in headers], latex_rows, "lrrr")
    return markdown, latex


def build_table_vi():
    files = {
        "DBLP": "factorial_dblp_runs10_epochs401_pat20_seed2_h64.json",
        "PubMed": "factorial_pubmed_runs10_epochs401_pat20_seed2_h64.json",
        "Amazon Photo": "factorial_amazon_photo_runs10_epochs401_pat20_seed2_h64.json",
        "CoRA": "factorial_cora_runs10_epochs401_pat20_seed2_h64.json",
        "Twitch-EN": "factorial_twitch_en_runs10_epochs401_pat20_seed2_h64.json",
        "Coauthor CS": "factorial_coauthor_cs_runs10_epochs401_pat20_seed2_h64.json",
    }
    codes = ["000", "001", "010", "011", "100", "101", "110", "111"]
    rows = []
    latex_rows = []
    macro_values = {code: {"auc": [], "ap": []} for code in codes}
    for label, file_name in files.items():
        payload = load(REVISION / "factorial_ablation" / file_name)
        dataset_payload = next(iter(payload["datasets"].values()))
        row = [label]
        latex_row = [latex_text(label)]
        for code in codes:
            variant = next(value for value in dataset_payload.values() if value["factors"]["code"] == code)
            auc_mean = statistics.mean(float(run["test"]["AUC"]) for run in variant["runs"])
            ap_mean = statistics.mean(float(run["test"]["AP"]) for run in variant["runs"])
            macro_values[code]["auc"].append(auc_mean)
            macro_values[code]["ap"].append(ap_mean)
            value = f"{auc_mean:.4f}/{ap_mean:.4f}"
            row.append(style_markdown(value, best=code == "111"))
            latex_row.append(style_latex(value, best=code == "111"))
        rows.append(row)
        latex_rows.append(latex_row)
    mean_row = ["Macro mean"]
    latex_mean_row = ["Macro mean"]
    for code in codes:
        value = f"{statistics.mean(macro_values[code]['auc']):.4f}/{statistics.mean(macro_values[code]['ap']):.4f}"
        mean_row.append(style_markdown(value, best=code == "111"))
        latex_mean_row.append(style_latex(value, best=code == "111"))
    rows.append(mean_row)
    latex_rows.append(latex_mean_row)
    headers = ["Dataset", *codes]
    markdown = "# TABLE VI\n\nCOMPLETE 2x2x2 FACTORIAL CELL MEANS\n\n" + markdown_table(headers, rows) + "\n\nCodes are ordered as enhanced backbone / EPIC interaction head / adaptive gate. Each cell reports AUC/AP mean over 10 seeds; `111` is the full EPIC-Fuse model.\n"
    latex = latex_table("Complete $2\\times2\\times2$ factorial cell means. Codes are ordered as enhanced backbone / EPIC interaction head / adaptive gate. Each cell reports AUC/AP mean over 10 seeds; 111 is the full EPIC-Fuse model.", "tab:non-iot-factorial-cells", [latex_text(header) for header in headers], latex_rows, "l" + "c" * len(codes))
    return markdown, latex


def build_table_vii():
    payload = load(REVISION / "formal_external_statistics.json")["paired_results"]
    records = {(record["dataset_display"], record["metric"]): record for record in payload if record["dataset_display"] in {label for _, label in DATASETS}}
    rows = []
    latex_rows = []
    for _, label in DATASETS:
        logit = records[(label, "endpoint_symmetry.logit_gap.mean_abs")]
        prob = records[(label, "endpoint_symmetry.probability_gap.mean_abs")]
        row = [label, f"{logit['baseline_mean']:.4f}/{logit['proposed_mean']:.4f}", f"{logit['delta_mean']:+.4f}", p_text(logit["paired_t"]["p_raw"]), f"{prob['baseline_mean']:.4f}/{prob['proposed_mean']:.4f}", f"{prob['delta_mean']:+.4f}", p_text(prob["paired_t"]["p_raw"])]
        rows.append(row)
        latex_rows.append([latex_text(cell) for cell in row])
    headers = ["Dataset", "Logit gap ASLAM/EPIC", "Delta", "p raw", "Probability gap ASLAM/EPIC", "Delta", "p raw"]
    markdown = "# TABLE VII\n\nENDPOINT SYMMETRY AND EVALUATION-PROTOCOL AUDIT\n\n" + markdown_table(headers, rows) + "\n\nGaps are measured before symmetric endpoint averaging; the final reported score averages logits for both endpoint orders.\n"
    latex = latex_table("Endpoint symmetry and evaluation-protocol audit. Gaps are measured before symmetric endpoint averaging.", "tab:non-iot-symmetry", [latex_text(header) for header in headers], latex_rows, "lrrrrrr")
    return markdown, latex


def build_table_s1():
    rows = [
        ["LPFormer", "Adaptive pairwise Transformer", "literature-only / out of scope", "No local performance number"],
        ["BUDDY", "Scalable subgraph sketching", "literature-only / out of scope", "No local performance number"],
        ["NBFNet", "Path-centric link prediction", "literature-only / out of scope", "No local performance number"],
        ["Graph Mamba", "Graph state-space modeling", "literature-only / out of scope", "Not the paper's research target"],
        ["MbaGCN", "Graph state-space-inspired encoder", "literature-only / out of scope", "Not the paper's research target"],
        ["OGB benchmark", "Standardized external benchmark", "not included in current six-dataset scope", "Would require a separate benchmark protocol"],
    ]
    latex_rows = [[latex_text(cell) for cell in row] for row in rows]
    headers = ["Method / benchmark", "Literature role", "Evidence status", "Use in current paper"]
    markdown = "# SUPPLEMENTARY TABLE S1\n\nRELATED METHODS AND EXPERIMENTAL SCOPE\n\n" + markdown_table(headers, rows) + "\n\nThese entries are not performance comparisons. The paper uses the phrase `best among reproduced baselines`, not `state of the art`.\n"
    latex = latex_table("Related methods and experimental scope. These entries are not performance comparisons.", "tab:related-method-scope", [latex_text(header) for header in headers], latex_rows, "llll")
    return markdown, latex


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    builders = [
        ("table_III_uncertainty", build_table_iii),
        ("table_IV_ranking_profile", build_table_iv),
        ("table_V_factorial_effects", build_table_v),
        ("table_VI_factorial_cells", build_table_vi),
        ("table_VII_symmetry_audit", build_table_vii),
        ("table_S1_related_method_scope", build_table_s1),
    ]
    index_rows = []
    for stem, builder in builders:
        markdown, latex = builder()
        (OUTPUT / f"{stem}.md").write_text(markdown, encoding="utf-8")
        (OUTPUT / f"{stem}.tex").write_text(latex, encoding="utf-8")
        index_rows.append([stem, f"{stem}.md", f"{stem}.tex"])
    readme = [
        "# Reorganized non-IoT experiment tables",
        "",
        "Table I and Table II are intentionally not regenerated here. This package starts from Table III and removes NF-BoT-IoT from the main evidence chain.",
        "",
        "The table order follows the reviewer-facing logic: uncertainty -> ranking -> independent attribution -> complete factorial cells -> symmetry/protocol audit -> related-method scope.",
        "",
        markdown_table(["Table", "Markdown", "LaTeX"], index_rows),
        "",
        "SOTA boundary: the current paper reports the best result among the reproduced local baseline pool; it does not claim universal SOTA without protocol-matched LPFormer/BUDDY/NBFNet/Graph-Mamba experiments.",
    ]
    (OUTPUT / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print(f"Generated {len(builders)} reorganized non-IoT table pairs in {OUTPUT}")


if __name__ == "__main__":
    main()

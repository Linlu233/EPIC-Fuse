from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]
REVISION = ROOT / "results" / "revision_2026"
OUTPUT = REVISION / "tables_paper_style"
BASELINE = ROOT / "results" / "paper_baselines_amazon_photo_compact" / "amazon_photo_baselines.json"
BASELINE_DIR = ROOT / "results" / "paper_baselines"
AMAZON_PHOTO_BASELINE = ROOT / "results" / "paper_baselines_amazon_photo" / "amazon_photo_baselines.json"
AMAZON_PHOTO_FORMAL = REVISION / "formal_amazon_photo_paired_compare_runs10_epochs401_pat20_seed2_h64_b16384.json"

MODEL_ORDER = [
    ("CN", "cn"),
    ("AA", "aa"),
    ("Node2Vec", "node2vec"),
    ("GCN", "gcn"),
    ("GAE", "gae"),
    ("VGAE", "vgae"),
    ("GraphSAGE", "graphsage"),
    ("GAT", "gat"),
    ("SuperGAT", "supergat"),
    ("SEAL", "seal"),
    ("BSAL", "bsal"),
    ("ASLAM", "aslam"),
    ("ASLAM-SSAF", "aslam_ssmattn"),
]

DATASET_ORDER = [
    ("DBLP", "DBLP"),
    ("PubMed", "PubMed"),
    ("Amazon_Photo", "Amazon Photo"),
    ("coauthor_cs", "Coauthor CS"),
    ("CoRA", "CoRA"),
    ("Twitch_EN", "Twitch-EN"),
]

ROOT_FORMAL_FILES = {
    "DBLP": "formal_dblp_compare_runs10_epochs401_pat20_seed2_h64_b16384.json",
    "PubMed": "formal_pubmed_compare_runs10_epochs401_pat20_seed2_h64_b16384.json",
    "coauthor_cs": "formal_coauthor_cs_compare_runs10_epochs401_pat20_seed2_h64_b16384.json",
    "CoRA": "formal_cora_compare_runs10_epochs401_pat20_seed2_h64_b4096.json",
    "Twitch_EN": "formal_twitch_en_compare_runs10_epochs401_pat20_seed2_h64_b8192.json",
}

SINGLE_BASELINE_FILES = {
    "SEAL": {
        "Citeseer": "paper_baselines_seal_citeseer.json",
        "DBLP": "paper_baselines_seal_dblp.json",
        "PubMed": "paper_baselines_seal_pubmed.json",
        "coauthor_cs": "paper_baselines_seal_amz_photo.json",
        "CoRA": "paper_baselines_seal_cora.json",
        "Twitch_EN": "paper_baselines_seal_twitch_en.json",
    },
    "BSAL": {
        "Citeseer": "paper_baselines_bsal_citeseer.json",
        "DBLP": "paper_baselines_bsal_dblp.json",
        "PubMed": "paper_baselines_bsal_pubmed.json",
        "coauthor_cs": "paper_baselines_bsal_amz_photo.json",
        "CoRA": "paper_baselines_bsal_cora.json",
        "Twitch_EN": "paper_baselines_bsal_twitch_en.json",
    },
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def paired(value: float, spread: float, digits: int = 4) -> str:
    return f"{number(value, digits)}$\\pm${number(spread, digits)}"


def latex_text(value: object) -> str:
    text = str(value)
    for source, target in {
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "_": r"\_",
    }.items():
        text = text.replace(source, target)
    return text


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def latex_table(caption: str, label: str, headers: Sequence[str], rows: Iterable[Sequence[str]], alignment: str, size: str = "scriptsize") -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\{size}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def style_markdown(cell: str, best: bool = False, second: bool = False) -> str:
    if best:
        return f"**{cell}**"
    if second:
        return f"<u>{cell}</u>"
    return cell


def style_latex(cell: str, best: bool = False, second: bool = False) -> str:
    if best:
        return rf"\textbf{{{cell}}}"
    if second:
        return rf"\underline{{{cell}}}"
    return cell


def build_table_i() -> tuple[str, str]:
    rows = [
        ["DBLP", "4,057", "3,528", "334", "16,384"],
        ["PubMed", "19,717", "44,324", "500", "16,384"],
        ["Amazon Photo", "7,650", "119,081", "745", "16,384"],
        ["Coauthor CS", "18,333", "81,894", "6,805", "16,384"],
        ["CoRA", "11,881", "31,482", "9,568", "4,096"],
        ["Twitch-EN", "7,126", "35,324", "128", "8,192"],
    ]
    headers = ["Dataset", "Nodes", "Edges", "Features", "Batch size"]
    markdown = "# TABLE I\n\nDATASET STATISTICS AND TRAINING PARAMETER CONFIGURATION\n\n" + markdown_table(headers, rows) + "\n"
    latex = latex_table(
        "Dataset statistics and training parameter configuration.",
        "tab:dataset-statistics",
        ["Dataset", "Nodes", "Edges", "Features", "Batch size"],
        [[latex_text(cell) for cell in row] for row in rows],
        "lrrrr",
    )
    return markdown, latex


def build_table_ii() -> tuple[str, str]:
    multi_baseline_files = {
        "CN": "paper_baselines_cn.json",
        "AA": "paper_baselines_aa.json",
        "Node2Vec": "paper_baselines_node2vec.json",
        "GCN": "paper_baselines_gcn.json",
        "GAE": "paper_baselines_gae.json",
        "VGAE": "paper_baselines_vgae.json",
        "GraphSAGE": "paper_baselines_graphsage.json",
        "GAT": "paper_baselines_gat.json",
        "SuperGAT": "paper_baselines_supergat.json",
    }

    def load_block(model_name: str, dataset_key: str) -> dict:
        if dataset_key == "Amazon_Photo":
            if model_name in {"CN", "AA", "Node2Vec", "GCN", "GAE", "VGAE", "GraphSAGE", "GAT", "SuperGAT"}:
                payload = load_json(AMAZON_PHOTO_BASELINE)
                return payload["datasets"]["amazon_photo"][model_name.lower()]
            if model_name in {"SEAL", "BSAL"}:
                payload = load_json(BASELINE)
                return payload["datasets"]["amazon_photo"][model_name.lower()]
            payload = load_json(AMAZON_PHOTO_FORMAL)
            source_key = "aslam" if model_name == "ASLAM" else "aslam_ssmattn"
            return payload["datasets"]["Amazon_Photo"][source_key]
        if model_name in multi_baseline_files:
            payload = load_json(BASELINE_DIR / multi_baseline_files[model_name])
            source_key = "amz_Photo" if dataset_key == "coauthor_cs" else dataset_key
            return payload["datasets"][source_key][model_name.lower()]
        if model_name in SINGLE_BASELINE_FILES:
            file_name = SINGLE_BASELINE_FILES[model_name][dataset_key]
            payload = load_json(BASELINE_DIR / file_name)
            source_key = "amz_Photo" if dataset_key == "coauthor_cs" else dataset_key
            return payload["datasets"][source_key][model_name.lower()]
        formal_path = ROOT / "results" / ROOT_FORMAL_FILES[dataset_key]
        if not formal_path.exists():
            formal_path = REVISION / "canonical_results" / ROOT_FORMAL_FILES[dataset_key]
        formal_payload = load_json(formal_path)
        source_key = "aslam" if model_name == "ASLAM" else "aslam_ssmattn"
        return formal_payload["datasets"][dataset_key][source_key]

    stats = {}
    for display_name, source_name in MODEL_ORDER:
        stats[display_name] = {}
        for dataset_key, _ in DATASET_ORDER:
            block = load_block(display_name, dataset_key)
            stats[display_name][dataset_key] = block

    def average_block(model_name: str, metric_name: str) -> tuple[float, float]:
        seed_values = {}
        for dataset_key, _ in DATASET_ORDER:
            for run_index, run in enumerate(stats[model_name][dataset_key].get("runs", [])):
                seed = int(run.get("seed", run_index + 2))
                seed_values.setdefault(seed, []).append(float(run["test"][metric_name]))
        if len(seed_values) == 10 and all(len(values) == len(DATASET_ORDER) for values in seed_values.values()):
            macro_values = [statistics.mean(seed_values[seed]) for seed in sorted(seed_values)]
            return statistics.mean(macro_values), statistics.stdev(macro_values)
        means = [stats[model_name][dataset_key][f"test_{metric_name.lower()}"]["mean"] for dataset_key, _ in DATASET_ORDER]
        spreads = [stats[model_name][dataset_key][f"test_{metric_name.lower()}"]["std"] for dataset_key, _ in DATASET_ORDER]
        return statistics.mean(means), statistics.mean(spreads)

    for display_name, _ in MODEL_ORDER:
        stats[display_name]["__average__"] = {
            "test_auc": {"mean": average_block(display_name, "AUC")[0], "std": average_block(display_name, "AUC")[1]},
            "test_ap": {"mean": average_block(display_name, "AP")[0], "std": average_block(display_name, "AP")[1]},
        }

    columns = [(dataset_key, label) for dataset_key, label in DATASET_ORDER] + [("__average__", "Avg.")]
    ranks = {}
    for dataset_key, _ in columns:
        ranks[dataset_key] = {}
        for metric_name in ["test_auc", "test_ap"]:
            ordered = sorted(
                ((display_name, stats[display_name][dataset_key][metric_name]["mean"]) for display_name, _ in MODEL_ORDER),
                key=lambda item: item[1],
                reverse=True,
            )
            ranks[dataset_key][metric_name] = {display_name: index + 1 for index, (display_name, _) in enumerate(ordered)}

    markdown_rows = []
    latex_rows = []
    for display_name, _ in MODEL_ORDER:
        markdown_row = [display_name]
        latex_row = [latex_text(display_name)]
        for dataset_key, _ in columns:
            block = stats[display_name][dataset_key]
            auc_value = paired(block["test_auc"]["mean"], block["test_auc"]["std"])
            ap_value = paired(block["test_ap"]["mean"], block["test_ap"]["std"])
            auc_rank = ranks[dataset_key]["test_auc"][display_name]
            ap_rank = ranks[dataset_key]["test_ap"][display_name]
            markdown_auc = style_markdown(auc_value, best=auc_rank == 1, second=auc_rank == 2)
            markdown_ap = style_markdown(ap_value, best=ap_rank == 1, second=ap_rank == 2)
            latex_auc = style_latex(auc_value, best=auc_rank == 1, second=auc_rank == 2)
            latex_ap = style_latex(ap_value, best=ap_rank == 1, second=ap_rank == 2)
            markdown_row.append(f"{markdown_auc}/{markdown_ap}")
            latex_row.append(f"{latex_auc}/{latex_ap}")
        markdown_rows.append(markdown_row)
        latex_rows.append(latex_row)

    headers = ["Method"] + [label for _, label in columns]
    markdown = (
        "# TABLE II\n\n"
        "COMPARISON RESULTS OF LINK PREDICTION METHODS ON THE SIX FORMAL DATASETS IN TERMS OF AUC/AP\n\n"
        + markdown_table(headers, markdown_rows)
        + "\n\nValues are reported as AUC/AP mean$\\pm$std over 10 seeds. Best results are bold and second-best results are underlined according to the mean values. The Avg. standard deviations are computed from seed-wise macro averages across the six datasets. The Amazon Photo column uses the dedicated 10-seed reruns for all listed baselines and the corrected ASLAM/ASLAM-SSAF paired run; the `Coauthor CS` column uses the audited legacy `amz_Photo` result label.\n"
    )
    latex = latex_table(
        "Comparison results of link prediction methods on the six formal datasets in terms of AUC/AP. Values are reported as AUC/AP mean$\\pm$std over 10 seeds. Best results are bold and second-best results are underlined according to the mean values. The Avg. standard deviations are computed from seed-wise macro averages across the six datasets. The Amazon Photo column uses dedicated 10-seed reruns for all listed baselines and the corrected ASLAM/ASLAM-SSAF paired run; the Coauthor CS column uses the audited legacy amz_Photo result label.",
        "tab:main-comparison-paper-style",
        [latex_text(header) for header in headers],
        latex_rows,
        "l" + "c" * (len(headers) - 1),
    )
    return markdown, latex


def build_table_iii() -> tuple[str, str]:
    payload = load_json(REVISION / "formal_external_statistics.json")["paired_results"]
    desired_order = ["Amazon Photo", "Coauthor CS", "CoRA", "DBLP", "PubMed", "Twitch-EN", "NF-BoT-IoT"]
    records = {
        record["dataset_display"]: record
        for record in payload
        if record["metric"] == "ranking.symmetric.MRR"
    }
    rows = []
    latex_rows = []
    for dataset_name in desired_order:
        record = records[dataset_name]
        deltas = record["deltas"]
        positive_count = sum(delta > 0 for delta in deltas)
        baseline = number(record["baseline_mean"], 6)
        proposed = number(record["proposed_mean"], 6)
        delta = f"{record['delta_mean']:+.6f}"
        p_value = record["paired_t"].get("p_holm_confirmatory")
        p_text = "NA" if p_value is None else f"{float(p_value):.4f}"
        rows.append([dataset_name, baseline, style_markdown(proposed, best=record["delta_mean"] > 0), delta, p_text, str(positive_count) + "/10"])
        latex_rows.append([latex_text(dataset_name), baseline, style_latex(proposed, best=record["delta_mean"] > 0), delta, p_text, f"{positive_count}/10"])
    headers = ["Dataset", "ASLAM symmetric MRR", "ASLAM-SSAF symmetric MRR", "Delta", "Holm p", "Positive seeds"]
    markdown = "# TABLE III\n\nUNCERTAINTY-AWARE EXTERNAL SYMMETRIC RANKING COMPARISON\n\n" + markdown_table(headers, rows) + "\n\nThe six static-dataset Holm values are confirmatory; NF-BoT-IoT is exploratory.\n"
    latex = latex_table(
        "Uncertainty-aware external symmetric ranking comparison. The six static-dataset Holm values are confirmatory; NF-BoT-IoT is exploratory.",
        "tab:external-uncertainty-paper-style",
        [latex_text(header) for header in headers],
        latex_rows,
        "lrrrrr",
    )
    return markdown, latex


def build_table_iv() -> tuple[str, str]:
    payload = load_json(REVISION / "factorial_statistics.json")
    dataset_order = ["DBLP", "PubMed", "Amazon_Photo", "CoRA", "Twitch_EN", "Coauthor_CS"]
    factor_order = ["enhanced_backbone", "ssaf_head", "adaptive_gate"]
    records = {(record["dataset"], record["factor"], record["metric"]): record for record in payload["main_effects"]}
    rows = []
    latex_rows = []
    for dataset_name in dataset_order:
        dataset_label = {"Amazon_Photo": "Amazon Photo", "Twitch_EN": "Twitch-EN", "Coauthor_CS": "Coauthor CS"}.get(dataset_name, dataset_name)
        markdown_row = [dataset_label]
        latex_row = [latex_text(dataset_label)]
        for factor_name in factor_order:
            auc = records[(dataset_name, factor_name, "AUC")]["mean_delta"]
            ap = records[(dataset_name, factor_name, "AP")]["mean_delta"]
            value = f"{auc:+.4f}/{ap:+.4f}"
            markdown_row.append(value)
            latex_row.append(value)
        rows.append(markdown_row)
        latex_rows.append(latex_row)
    mean_row = ["Mean"]
    latex_mean_row = ["Mean"]
    for factor_name in factor_order:
        auc_values = [records[(dataset_name, factor_name, "AUC")]["mean_delta"] for dataset_name in dataset_order]
        ap_values = [records[(dataset_name, factor_name, "AP")]["mean_delta"] for dataset_name in dataset_order]
        value = f"{statistics.mean(auc_values):+.4f}/{statistics.mean(ap_values):+.4f}"
        mean_row.append(style_markdown(value, best=factor_name == "ssaf_head"))
        latex_mean_row.append(style_latex(value, best=factor_name == "ssaf_head"))
    rows.append(mean_row)
    latex_rows.append(latex_mean_row)
    headers = ["Dataset", "Enhanced backbone Delta AUC/AP", "SSAF head Delta AUC/AP", "Adaptive gate Delta AUC/AP"]
    markdown = "# TABLE IV\n\nFACTORIAL MAIN EFFECTS ON AUC/AP (ON MINUS OFF)\n\n" + markdown_table(headers, rows) + "\n\nEach cell reports Delta AUC/Delta AP from the paired `2x2x2` factorial analysis.\n"
    latex = latex_table(
        "Factorial main effects on AUC/AP (on minus off). Each cell reports Delta AUC/Delta AP from the paired $2\\times2\\times2$ factorial analysis.",
        "tab:factorial-paper-style",
        [latex_text(header) for header in headers],
        latex_rows,
        "lrrr",
    )
    return markdown, latex


def build_table_v() -> tuple[str, str]:
    model_stats = {}
    for model_name in ["aslam", "aslam_ssmattn"]:
        reports = []
        model_root = REVISION / "nf_bot_iot_model_suite_formal_b16384" / model_name
        for report_path in sorted(model_root.glob("seed_*/target_fixed_hard.json")):
            report = load_json(report_path)
            reports.append((report["symmetric"]["AUC"], report["symmetric"]["AP"]))
        auc_values = [item[0] for item in reports]
        ap_values = [item[1] for item in reports]
        model_stats[model_name] = {
            "n": len(reports),
            "auc_mean": statistics.mean(auc_values),
            "auc_std": statistics.stdev(auc_values),
            "ap_mean": statistics.mean(ap_values),
            "ap_std": statistics.stdev(ap_values),
        }
    rows = []
    latex_rows = []
    auc_best_model = max(model_stats, key=lambda name: model_stats[name]["auc_mean"])
    ap_best_model = max(model_stats, key=lambda name: model_stats[name]["ap_mean"])
    for model_name in ["aslam", "aslam_ssmattn"]:
        stats = model_stats[model_name]
        auc_text = paired(stats["auc_mean"], stats["auc_std"], 4)
        ap_text = paired(stats["ap_mean"], stats["ap_std"], 4)
        label = "ASLAM" if model_name == "aslam" else "ASLAM-SSAF"
        rows.append([label, str(stats["n"]), style_markdown(auc_text, best=model_name == auc_best_model), style_markdown(ap_text, best=model_name == ap_best_model)])
        latex_rows.append([label, str(stats["n"]), style_latex(auc_text, best=model_name == auc_best_model), style_latex(ap_text, best=model_name == ap_best_model)])
    headers = ["Method", "Seeds", "Symmetric AUC", "Symmetric AP"]
    markdown = "# TABLE V\n\nNF-BOT-IOT STATIC UNSEEN-IP CASE STUDY\n\n" + markdown_table(headers, rows) + "\n\nValues are mean$\\pm$std over the ten formal seeds; no temporal interpretation is made.\n"
    latex = latex_table(
        "NF-BoT-IoT static unseen-IP case study. Values are mean$\\pm$std over the ten formal seeds; no temporal interpretation is made.",
        "tab:nf-case-study-paper-style",
        headers,
        latex_rows,
        "lrrr",
    )
    return markdown, latex


def build_table_s1() -> tuple[str, str]:
    payload = load_json(BASELINE)["datasets"]["amazon_photo"]
    rows = []
    latex_rows = []
    for model_name in ["seal", "bsal"]:
        model = payload[model_name]
        label = model_name.upper()
        auc_text = paired(model["test_auc"]["mean"], model["test_auc"]["std"], 4)
        ap_text = paired(model["test_ap"]["mean"], model["test_ap"]["std"], 4)
        rows.append([label, "10", style_markdown(auc_text, best=model_name == "bsal"), style_markdown(ap_text, best=model_name == "bsal")])
        latex_rows.append([label, "10", style_latex(auc_text, best=model_name == "bsal"), style_latex(ap_text, best=model_name == "bsal")])
    headers = ["Method", "Seeds", "Test AUC", "Test AP"]
    markdown = "# SUPPLEMENTARY TABLE S1\n\nAMAZON PHOTO SUPPLEMENTARY SUBGRAPH BASELINES\n\n" + markdown_table(headers, rows) + "\n\nSEAL and BSAL are local recovered/rebuilt baselines and are not claimed as strict official reimplementations.\n"
    latex = latex_table(
        "Amazon Photo supplementary subgraph baselines. SEAL and BSAL are local recovered/rebuilt baselines and are not claimed as strict official reimplementations.",
        "tab:amazon-photo-supplementary-baselines",
        headers,
        latex_rows,
        "lrrr",
    )
    return markdown, latex


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table_builders = [
        ("table_I_dataset_statistics", build_table_i),
        ("table_II_main_comparison", build_table_ii),
        ("table_III_external_uncertainty", build_table_iii),
        ("table_IV_factorial_effects", build_table_iv),
        ("table_V_nf_case_study", build_table_v),
        ("table_S1_amazon_photo_baselines", build_table_s1),
    ]
    index_rows = []
    for stem, builder in table_builders:
        markdown, latex = builder()
        (OUTPUT / f"{stem}.md").write_text(markdown, encoding="utf-8")
        (OUTPUT / f"{stem}.tex").write_text(latex, encoding="utf-8")
        index_rows.append([stem, f"{stem}.md", f"{stem}.tex"])
    readme = [
        "# Paper-style experiment tables",
        "",
        "These tables follow the attached IEEE-style reference: full-width `booktabs` tables, combined AUC/AP cells, uncertainty-aware comparison, grouped factor effects, and a separate case-study table.",
        "",
        "LaTeX fragments require `booktabs`; the wide tables use `table*` and are intended for a two-column manuscript.",
        "",
        markdown_table(["Table", "Markdown", "LaTeX"], index_rows),
        "",
        "Source data are the validated revision-2026 JSON artifacts and the completed Amazon Photo supplementary baseline summary.",
    ]
    (OUTPUT / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print(f"Generated {len(table_builders)} paper-style Markdown/LaTeX table pairs in {OUTPUT}")


if __name__ == "__main__":
    main()

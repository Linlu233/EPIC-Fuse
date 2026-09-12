from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "revision_2026"
OUTPUT = RESULTS / "tables"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def format_number(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def format_p(value) -> str:
    if value is None:
        return "NA"
    numeric_value = float(value)
    if numeric_value == 0:
        return "<0.001"
    if numeric_value < 0.001:
        return f"{numeric_value:.2e}"
    return f"{numeric_value:.4f}"


def format_ci(values: Sequence[float]) -> str:
    return f"[{float(values[0]):.4f}, {float(values[1]):.4f}]"


def escape_latex(value: object) -> str:
    text = str(value)
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join([header_line, separator, *body])


def latex_table(
    caption: str,
    label: str,
    headers: Sequence[str],
    rows: Iterable[Sequence[object]],
    alignment: str,
    size: str = "small",
) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\{size}",
        rf"\caption{{{escape_latex(caption)}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        " & ".join(escape_latex(header) for header in headers) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(escape_latex(cell) for cell in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def build_main_results() -> tuple[str, str]:
    payload = load_json(ROOT / "results" / "paper_baselines_amazon_photo_compact" / "amazon_photo_baselines.json")
    root_models = payload["root_formal_models"]
    dataset_order = [
        ("Citeseer", "Citeseer"),
        ("DBLP", "DBLP"),
        ("PubMed", "PubMed"),
        ("coauthor_cs", "Coauthor CS"),
        ("CoRA", "CoRA"),
        ("Twitch_EN", "Twitch-EN"),
    ]
    rows = []
    latex_rows = []
    for dataset_key, dataset_name in dataset_order:
        block = root_models[dataset_key]
        baseline = block["aslam"]
        proposed = block["aslam_ssmattn"]
        row = [
            dataset_name,
            f"{format_number(baseline['test_auc']['mean'])} $\\pm$ {format_number(baseline['test_auc']['std'])}",
            f"{format_number(proposed['test_auc']['mean'])} $\\pm$ {format_number(proposed['test_auc']['std'])}",
            format_number(proposed["test_auc"]["mean"] - baseline["test_auc"]["mean"]),
            f"{format_number(baseline['test_ap']['mean'])} $\\pm$ {format_number(baseline['test_ap']['std'])}",
            f"{format_number(proposed['test_ap']['mean'])} $\\pm$ {format_number(proposed['test_ap']['std'])}",
            format_number(proposed["test_ap"]["mean"] - baseline["test_ap"]["mean"]),
        ]
        rows.append(row)
        latex_rows.append([cell.replace(" $\\pm$ ", r" $\pm$ ") for cell in row])
    headers = ["Dataset", "ASLAM AUC", "ASLAM-SSAF AUC", "ΔAUC", "ASLAM AP", "ASLAM-SSAF AP", "ΔAP"]
    latex_headers = ["Dataset", "ASLAM AUC", "ASLAM-SSAF AUC", r"$\Delta$AUC", "ASLAM AP", "ASLAM-SSAF AP", r"$\Delta$AP"]
    markdown = "# Table 1. Main formal results\n\n" + markdown_table(headers, rows) + "\n"
    latex = latex_table("Main formal results on six static datasets.", "tab:main-formal-results", latex_headers, latex_rows, "lrrrrrr")
    return markdown, latex


def build_external_results() -> tuple[str, str]:
    payload = load_json(RESULTS / "formal_external_statistics.json")
    desired_order = ["Amazon Photo", "Coauthor CS", "CoRA", "DBLP", "PubMed", "Twitch-EN", "NF-BoT-IoT"]
    records = {
        record["dataset_display"]: record
        for record in payload["paired_results"]
        if record["metric"] == "ranking.symmetric.MRR"
    }
    rows = []
    for dataset_name in desired_order:
        record = records[dataset_name]
        rows.append(
            [
                dataset_name,
                format_number(record["baseline_mean"], 6),
                format_number(record["proposed_mean"], 6),
                format_number(record["delta_mean"], 6),
                format_p(record["paired_t"].get("p_holm_confirmatory")),
                record["analysis_role"],
            ]
        )
    headers = ["Dataset", "ASLAM MRR", "ASLAM-SSAF MRR", "ΔMRR", "Holm p", "Role"]
    latex_headers = ["Dataset", "ASLAM MRR", "ASLAM-SSAF MRR", r"$\Delta$MRR", "Holm p", "Role"]
    markdown = "# Table 2. Formal external symmetric ranking results\n\n" + markdown_table(headers, rows) + "\n"
    latex = latex_table("Formal external symmetric MRR results.", "tab:external-mrr", latex_headers, rows, "lrrrrl")
    return markdown, latex


def build_factorial_results() -> tuple[str, str]:
    payload = load_json(RESULTS / "factorial_statistics.json")
    dataset_order = {name: index for index, name in enumerate(["DBLP", "PubMed", "Amazon_Photo", "CoRA", "Twitch_EN", "Coauthor_CS"])}
    factor_order = {name: index for index, name in enumerate(["enhanced_backbone", "ssaf_head", "adaptive_gate"])}
    records = sorted(
        payload["main_effects"],
        key=lambda record: (dataset_order[record["dataset"]], factor_order[record["factor"]], record["metric"]),
    )
    rows = []
    for record in records:
        rows.append(
            [
                record["dataset"].replace("_", " "),
                record["factor"],
                record["metric"],
                format_number(record["mean_delta"]),
                format_ci(record["delta_ci95"]),
                format_number(record["cohen_dz"], 3),
                format_p(record["paired_t"].get("p_holm")),
                str(record["positive_seeds"]),
            ]
        )
    headers = ["Dataset", "Factor", "Metric", "Δ on−off", "95% CI", "dz", "Holm p", "Positive seeds"]
    latex_headers = ["Dataset", "Factor", "Metric", r"$\Delta$ on-off", "95% CI", "dz", "Holm p", "Positive seeds"]
    markdown = "# Table 3. Full factorial main effects\n\n" + markdown_table(headers, rows) + "\n"
    latex = latex_table("Full $2\\times2\\times2$ factorial main effects.", "tab:factorial-main-effects", latex_headers, rows, "lllr lrrr".replace(" ", ""), "scriptsize")
    return markdown, latex


def build_efficiency_results() -> tuple[str, str]:
    payload = load_json(RESULTS / "efficiency_statistics.json")
    training = {
        (record["dataset"], record["metric"]): record
        for record in payload["training"]
        if record["metric"] in {"parameters", "train_seconds", "peak_memory_bytes"}
    }
    inference = {
        (record["dataset"], record["metric"]): record
        for record in payload["inference"]
        if record["scope"] == "symmetric_end_to_end_inference"
        and record["metric"] in {"p50_seconds", "edges_per_second_p50", "peak_memory_bytes"}
    }
    dataset_order = ["Amazon_Photo", "CoRA", "Coauthor_CS", "DBLP", "NF-BoT-IoT", "PubMed", "Twitch_EN"]
    dataset_labels = {
        "Amazon_Photo": "Amazon Photo",
        "CoRA": "CoRA",
        "Coauthor_CS": "Coauthor CS",
        "DBLP": "DBLP",
        "NF-BoT-IoT": "NF-BoT-IoT",
        "PubMed": "PubMed",
        "Twitch_EN": "Twitch-EN",
    }
    rows = []
    for dataset_name in dataset_order:
        parameter_delta = training[(dataset_name, "parameters")]["mean_delta"]
        train_delta = training[(dataset_name, "train_seconds")]["mean_delta"]
        train_memory_delta = training[(dataset_name, "peak_memory_bytes")]["mean_delta"] / (1024**3)
        inference_latency_delta = inference[(dataset_name, "p50_seconds")]["mean_delta"]
        inference_throughput_delta = inference[(dataset_name, "edges_per_second_p50")]["mean_delta"]
        inference_memory_delta = inference[(dataset_name, "peak_memory_bytes")]["mean_delta"] / (1024**3)
        rows.append(
            [
                dataset_labels[dataset_name],
                f"+{parameter_delta:,.0f}",
                f"+{train_delta:.2f}",
                f"+{train_memory_delta:.2f}",
                f"+{inference_latency_delta:.4f}",
                f"{inference_throughput_delta:,.0f}",
                f"+{inference_memory_delta:.2f}",
            ]
        )
    headers = ["Dataset", "Δ parameters", "Δ train s", "Δ train GB", "Δ infer p50 s", "Δ throughput", "Δ infer GB"]
    latex_headers = ["Dataset", r"$\Delta$ parameters", r"$\Delta$ train s", r"$\Delta$ train GB", r"$\Delta$ infer p50 s", r"$\Delta$ throughput", r"$\Delta$ infer GB"]
    markdown = "# Table 4. Efficiency deltas (ASLAM-SSAF minus ASLAM)\n\n" + markdown_table(headers, rows) + "\n"
    latex = latex_table("Efficiency deltas under isolated timing-valid runs.", "tab:efficiency-deltas", latex_headers, rows, "lrrrrrr", "scriptsize")
    return markdown, latex


def build_baseline_results() -> tuple[str, str]:
    payload = load_json(ROOT / "results" / "paper_baselines_amazon_photo_compact" / "amazon_photo_baselines.json")
    dataset_payload = payload["datasets"]["amazon_photo"]
    rows = []
    for model_name in ["seal", "bsal"]:
        model_payload = dataset_payload[model_name]
        rows.append(
            [
                model_name.upper(),
                str(len(model_payload["runs"])),
                f"{model_payload['test_auc']['mean']:.6f} $\\pm$ {model_payload['test_auc']['std']:.6f}",
                f"{model_payload['test_ap']['mean']:.6f} $\\pm$ {model_payload['test_ap']['std']:.6f}",
                f"{model_payload['best_epoch']['mean']:.1f}",
            ]
        )
    headers = ["Model", "Seeds", "Test AUC", "Test AP", "Mean best epoch"]
    markdown = "# Table 5. Amazon Photo supplementary baselines\n\n" + markdown_table(headers, rows) + "\n"
    latex = latex_table("Amazon Photo supplementary baseline results.", "tab:supplementary-baselines", headers, rows, "lrrrr")
    return markdown, latex


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table_builders = [
        ("table_main_results", build_main_results),
        ("table_external_ranking", build_external_results),
        ("table_factorial_main_effects", build_factorial_results),
        ("table_efficiency_deltas", build_efficiency_results),
        ("table_baseline_supplement", build_baseline_results),
    ]
    index_rows = []
    for stem, builder in table_builders:
        markdown, latex = builder()
        markdown_path = OUTPUT / f"{stem}.md"
        latex_path = OUTPUT / f"{stem}.tex"
        markdown_path.write_text(markdown, encoding="utf-8")
        latex_path.write_text(latex, encoding="utf-8")
        index_rows.append([stem, markdown_path.name, latex_path.name])

    index = [
        "# 修订版实验表格索引",
        "",
        f"生成日期：{date.today().isoformat()}",
        "",
        "LaTeX 表格需要 `booktabs`；效率和因子消融宽表建议在正文中使用 `\\scriptsize`。",
        "",
        markdown_table(["表组", "Markdown", "LaTeX"], index_rows),
        "",
        "数据源：`formal_external_statistics.json`、`factorial_statistics.json`、`efficiency_statistics.json`、`amazon_photo_baselines.json`。",
        "",
    ]
    (OUTPUT / "README.md").write_text("\n".join(index), encoding="utf-8")
    print(f"Generated {len(table_builders)} Markdown/LaTeX table pairs in {OUTPUT}")


if __name__ == "__main__":
    main()

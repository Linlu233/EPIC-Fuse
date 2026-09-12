from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "results" / "revision_2026" / "tables_paper_style"
REORGANIZED = ROOT / "results" / "revision_2026" / "tables_paper_style_reorganized"
OUTPUT = REORGANIZED

TABLES = [
    ("TABLE I. Dataset statistics", ORIGINAL / "table_I_dataset_statistics.md", ORIGINAL / "table_I_dataset_statistics.tex"),
    ("TABLE II. Main comparison", ORIGINAL / "table_II_main_comparison.md", ORIGINAL / "table_II_main_comparison.tex"),
    ("TABLE III. Uncertainty-aware ranking", REORGANIZED / "table_III_uncertainty.md", REORGANIZED / "table_III_uncertainty.tex"),
    ("TABLE IV. Ranking profile", REORGANIZED / "table_IV_ranking_profile.md", REORGANIZED / "table_IV_ranking_profile.tex"),
    ("TABLE V. Factorial effects", REORGANIZED / "table_V_factorial_effects.md", REORGANIZED / "table_V_factorial_effects.tex"),
    ("TABLE VI. Complete factorial cells", REORGANIZED / "table_VI_factorial_cells.md", REORGANIZED / "table_VI_factorial_cells.tex"),
    ("TABLE VII. Symmetry audit", REORGANIZED / "table_VII_symmetry_audit.md", REORGANIZED / "table_VII_symmetry_audit.tex"),
    ("SUPPLEMENTARY TABLE S1. Related-method scope", REORGANIZED / "table_S1_related_method_scope.md", REORGANIZED / "table_S1_related_method_scope.tex"),
]


def combine(markdown: bool) -> str:
    blocks = []
    for title, markdown_path, latex_path in TABLES:
        path = markdown_path if markdown else latex_path
        content = path.read_text(encoding="utf-8").strip()
        blocks.append(content)
    return "\n\n".join(blocks) + "\n"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "all_non_iot_tables.md").write_text(
        "# ASLAM-SSAF Non-IoT Experiment Tables\n\n"
        "Combined writing file. Table I and Table II are preserved from the existing paper-style package; Table III onward follows the reorganized non-IoT evidence plan.\n\n"
        + combine(True),
        encoding="utf-8",
    )
    (OUTPUT / "all_non_iot_tables.tex").write_text(
        "% Combined ASLAM-SSAF non-IoT experiment tables.\n"
        "% Requires \\usepackage{booktabs}.\n\n"
        + combine(False),
        encoding="utf-8",
    )
    print("Wrote combined Markdown and LaTeX table files")


if __name__ == "__main__":
    main()

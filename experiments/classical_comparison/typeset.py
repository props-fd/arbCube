"""Typeset the research report, using the arbCube report's fonts and colors."""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import matplotlib

HERE = Path(__file__).resolve().parent


def build(study):
    sys.path.insert(0, str(study))
    from report_pdf import PREAMBLE

    source = (HERE / "README.md").read_text()
    sections = source.split("<!-- page -->")
    body = subprocess.check_output(
        [
            "pandoc",
            "--from=markdown-implicit_figures",
            "--to=latex",
            "--no-highlight",
            "--wrap=none",
        ],
        input="\n\n".join(sections[:1] + ["\\clearpage\n\n" + s for s in sections[1:]]),
        text=True,
    )
    body = re.sub(
        r"\\includegraphics\{([^}]+)\}",
        r"\\par\\noindent\\includegraphics[width=\\linewidth,height=.32\\textheight,keepaspectratio]{\1}\\par",
        body,
    )
    preamble = PREAMBLE.replace(
        "What can a 3D cube teach a 5D solver?",
        "Learning which turns repair a four-dimensional cube",
    ).replace("Dimension transfer", "Classical comparisons")
    preamble = preamble.replace(r"\fontsize{10.3}{14}", r"\fontsize{11.1}{15.3}").replace(
        r"\fontsize{16}{19}", r"\fontsize{17.5}{21}"
    )
    preamble = preamble.replace(
        "FONTDIR", str(Path(matplotlib.get_data_path()) / "fonts/ttf")
    ).replace("REPORTROOT", str(HERE))
    preamble = preamble.replace(
        r"\begin{document}", r"\AtBeginEnvironment{verbatim}{\small}" + "\n" + r"\begin{document}"
    )
    with tempfile.TemporaryDirectory(prefix="arbcube-graph-report-") as temp:
        folder = Path(temp)
        (folder / "report.tex").write_text(preamble + body + "\n" + r"\end{document}")
        for _ in range(2):
            result = subprocess.run(
                ["xelatex", "-halt-on-error", "-interaction=nonstopmode", "report.tex"],
                cwd=folder,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            if result.returncode:
                raise RuntimeError(result.stdout[-3500:])
        warnings = [
            line
            for line in (folder / "report.log").read_text().splitlines()
            if "Overfull" in line or "Missing character:" in line
        ]
        if warnings:
            raise RuntimeError("\n".join(warnings))
        shutil.copyfile(folder / "report.pdf", HERE / "classical-comparison-report.pdf")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=HERE.parent / "dimension_transfer")
    build(p.parse_args().study.resolve())

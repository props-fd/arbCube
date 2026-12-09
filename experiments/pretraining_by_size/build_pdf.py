"""Build the preliminary report PDF from its Markdown source and vector figures."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import matplotlib

HERE = Path(__file__).resolve().parent
TITLE = "Does learning on a three-dimensional cube help solve a four-dimensional one?"

def render(theme):
    sys.path.insert(0, str(theme))
    from report_pdf import PREAMBLE
    source = (HERE / "report.md").read_text().replace("<!-- page -->", r"\clearpage")
    body = subprocess.check_output(
        ["pandoc", "--from=markdown-implicit_figures", "--to=latex", "--wrap=none", "--no-highlight"],
        input=source, text=True)
    body = re.sub(r"\\includegraphics\{(figures/[^}]+)\.png\}",
                  r"\\par\\noindent\\includegraphics[width=\\linewidth,height=.32\\textheight,keepaspectratio]{\1.pdf}\\par", body)
    head = PREAMBLE.replace("What can a 3D cube teach a 5D solver?", TITLE)
    head = head.replace("RESEARCH REPORT", "CS224W  /  PRELIMINARY REPORT")
    head = head.replace("Dimension transfer", "Pretraining and four-dimensional fine-tuning")
    head = head.replace(r"\begin{document}", r"\AtBeginEnvironment{verbatim}{\fontsize{8.2}{10.7}\selectfont}"+ "\n"+r"\begin{document}")
    head = head.replace("FONTDIR", str(Path(matplotlib.get_data_path()) / "fonts/ttf"))
    head = head.replace("REPORTROOT", str(HERE))
    with tempfile.TemporaryDirectory(prefix="arbcube-size-report-") as temp:
        folder = Path(temp)
        (folder / "report.tex").write_text(head + body + "\n" + r"\end{document}")
        for _ in range(2):
            proc = subprocess.run(["xelatex","-halt-on-error","-interaction=nonstopmode","report.tex"],
                                  cwd=folder, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if proc.returncode:
                raise RuntimeError(proc.stdout[-4500:])
        log = (folder / "report.log").read_text(errors="replace")
        problems = [line for line in log.splitlines() if "Overfull" in line or "Missing character:" in line]
        if problems:
            raise RuntimeError("\n".join(problems))
        shutil.copyfile(folder / "report.pdf", HERE / "cs224w-preliminary-report.pdf")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--theme", type=Path, default=HERE.parent / "dimension_transfer")
    render(parser.parse_args().theme.resolve())

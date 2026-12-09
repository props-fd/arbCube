"""Export this study's Markdown report with live links, tables and source figures.

Requires pandoc, xelatex and Matplotlib's bundled DejaVu fonts.
"""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import matplotlib

HERE = Path(__file__).resolve().parent
PREAMBLE = r"""\documentclass[10pt,letterpaper]{article}
\usepackage[left=0.64in,right=0.64in,top=0.83in,bottom=0.72in,headheight=15pt,headsep=18pt]{geometry}
\usepackage{fontspec}
\usepackage{array,calc,longtable,booktabs,graphicx,xcolor,fancyhdr,etoolbox}
\usepackage{hyperref}
\definecolor{ink}{HTML}{162D30}
\definecolor{green}{HTML}{11655A}
\definecolor{quiet}{HTML}{516668}
\definecolor{rulecolor}{HTML}{CDDAD5}
\hypersetup{unicode=true,colorlinks=true,linkcolor=green,urlcolor=green,filecolor=green,
pdftitle={What can a 3D cube teach a 5D solver?},pdfsubject={arbCube research report}}
\setmainfont{DejaVuSans}[Path={FONTDIR/},Extension=.ttf,UprightFont=*,BoldFont=*-Bold,ItalicFont=*-Oblique,BoldItalicFont=*-BoldOblique]
\newfontfamily\reportserif{DejaVuSerif}[Path={FONTDIR/},Extension=.ttf,UprightFont=*,BoldFont=*-Bold,ItalicFont=*-Italic,BoldItalicFont=*-BoldItalic]
\setmonofont{DejaVuSansMono}[Path={FONTDIR/},Extension=.ttf,UprightFont=*,BoldFont=*-Bold,ItalicFont=*-Oblique,BoldItalicFont=*-BoldOblique]
\graphicspath{{REPORTROOT/}}
\fancyhf{}
\fancyhead[L]{{\reportserif\bfseries\color{ink}arbCube}\hspace{1.2em}{\fontsize{7.5}{9}\selectfont\bfseries\color{green}GRAPH LEARNING FOR TWISTY PUZZLES}}
\fancyhead[R]{\fontsize{7.5}{9}\selectfont\color{quiet}RESEARCH REPORT}
\fancyfoot[L]{\fontsize{8}{10}\selectfont\color{quiet}arbCube\quad/\quad Dimension transfer}
\fancyfoot[R]{\color{green}\bfseries\thepage}
\renewcommand\headrule{\hbox to\headwidth{\color{rulecolor}\leaders\hrule height .6pt\hfill}}
\renewcommand\footrule{\hbox to\headwidth{\color{rulecolor}\leaders\hrule height .6pt\hfill}\vskip 3pt}
\pagestyle{fancy}
\setcounter{secnumdepth}{-1}
\makeatletter
\renewcommand\section{\@startsection{section}{1}{0pt}{-7pt}{12pt}{\reportserif\fontsize{26}{29}\selectfont\color{ink}\raggedright}}
\renewcommand\subsection{\@startsection{subsection}{2}{0pt}{-15pt}{6pt}{\reportserif\fontsize{16}{19}\selectfont\color{ink}\raggedright}}
\makeatother
\setlength\parindent{0pt}
\setlength\parskip{5.5pt plus .6pt minus .4pt}
\setlength\tabcolsep{4pt}
\setlength\LTleft{0pt}
\setlength\LTpre{4pt}
\setlength\LTpost{5pt}
\renewcommand\arraystretch{1.22}
\AtBeginEnvironment{longtable}{\fontsize{9.1}{11.2}\selectfont}
\setlength\emergencystretch{2em}
\hyphenpenalty=4000 \exhyphenpenalty=4000
\widowpenalty=10000 \clubpenalty=10000
\raggedbottom
\newcommand\tightlist{\setlength\itemsep{0pt}\setlength\parskip{0pt}}
\begin{document}
\color{ink}\fontsize{10.3}{14}\selectfont\raggedright
"""


def export(source, output):
    body = subprocess.check_output(
        [
            "pandoc",
            str(source),
            "--from=markdown-implicit_figures",
            "--to=latex",
            "--wrap=none",
        ],
        text=True,
    )
    body = re.sub(
        r"\\includegraphics\{([^}]+)\}",
        r"\\par\\noindent\\includegraphics[width=\\linewidth,height=.36\\textheight,keepaspectratio]{\1}\\par",
        body,
    )
    # Keep the main numerical finding in a single paragraph on a single page.
    body = re.sub(
        r"(?m)^(\\textbf\{Fresh 5D confirmation\.\}[^\n]*)$",
        lambda m: r"\begin{samepage}" + "\n" + m[1] + r"\par\end{samepage}",
        body,
    )
    body = body.replace(
        r"\subsection{Longer scrambles and complete solutions}",
        r"\clearpage\subsection{Longer scrambles and complete solutions}",
    )
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    tex = PREAMBLE.replace("FONTDIR", str(fonts)).replace(
        "REPORTROOT", str(source.parent.resolve())
    )
    with tempfile.TemporaryDirectory(prefix="arbcube-report-") as tmp:
        folder = Path(tmp)
        (folder / "report.tex").write_text(tex + body + "\n" + r"\end{document}" + "\n")
        for _ in range(2):
            proc = subprocess.run(
                ["xelatex", "-halt-on-error", "-interaction=nonstopmode", "report.tex"],
                cwd=folder,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            if proc.returncode:
                raise RuntimeError(proc.stdout[-5000:])
        log = (folder / "report.log").read_text(errors="replace")
        warnings = [
            line
            for line in log.splitlines()
            if "Overfull" in line or "Missing character:" in line
        ]
        if warnings:
            raise RuntimeError("\n".join(warnings))
        shutil.copyfile(folder / "report.pdf", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=HERE / "README.md")
    p.add_argument(
        "--output", type=Path, default=HERE / "dimension-transfer-report.pdf"
    )
    a = p.parse_args()
    export(a.source, a.output)

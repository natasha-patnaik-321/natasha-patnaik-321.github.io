"""Render not_all_information_is_usable.ipynb into a Jekyll blog post.

    python _notebooks/render_post.py            # preview: writes _drafts/<slug>.md
    python _notebooks/render_post.py --publish  # writes _posts/<date>-<slug>.md

Renders a temporary copy of the notebook, so the source notebook is never modified (Quarto would
otherwise save its outputs back into it). Figures are copied to images/blog/<slug>/.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

SLUG = "not-all-information-is-usable"
HERE = Path(__file__).resolve().parent             # _notebooks/
SITE = HERE.parent                                 # site root
NOTEBOOK = HERE / "not_all_information_is_usable.ipynb"
TMP = HERE / "_render.ipynb"                       # temporary copy (gitignored)
IMAGES = SITE / "images" / "blog" / SLUG
VENV_PY = SITE / "venv" / "Scripts" / "python.exe"
QUARTO = SITE / "venv" / "Scripts" / ("quarto.exe" if os.name == "nt" else "quarto")


def front_matter(nb):
    """Jekyll front matter from the notebook's first (raw YAML) cell, keeping only keys Jekyll uses."""
    meta = yaml.safe_load("".join(nb["cells"][0]["source"]).strip().strip("-"))
    fm = {"title": meta["title"], "excerpt": meta["excerpt"], "date": meta["date"]}
    return fm, "---\n" + yaml.safe_dump(fm, sort_keys=False, allow_unicode=True, width=1000) + "---\n\n"


def tidy(body):
    """Fix what Quarto's final stage leaves behind, which a Lua filter can't reach."""
    body = body[body.index("{% include toc %}"):]                       # drop Quarto's author/date lines
    body = re.sub(r"^<div\b[^>]*>\n|^</div>\n", "", body, flags=re.M)   # kramdown won't parse Markdown in a <div>
    # Captions: bold the "Figure 1:" label, and give each figure its caption as alt text.
    body = re.sub(r"^(Figure|Table)[  ](\d+): ", r"**\1 \2:** ", body, flags=re.M)   # Quarto uses a no-break space
    def alt(m):
        caption = " ".join(m.group(2).split()).replace("**", "")
        return f"![{caption}]({m.group(1)})\n\n{m.group(2)}"
    body = re.sub(r"!\[\]\(([^)]+)\)\n\n(\*\*Figure \d+:\*\*.*?)(?=\n\n)", alt, body, flags=re.S)
    return re.sub(r"\n{3,}", "\n\n", body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true", help="write to _posts/ instead of _drafts/")
    args = ap.parse_args()

    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    fm, header = front_matter(nb)

    out_md, out_files = TMP.with_suffix(".md"), HERE / f"{TMP.stem}_files"
    shutil.copyfile(NOTEBOOK, TMP)
    try:
        env = dict(os.environ, QUARTO_PYTHON=str(VENV_PY))
        subprocess.run([str(QUARTO), "render", TMP.name, "--execute"], cwd=HERE, env=env, check=True)
        body = out_md.read_text(encoding="utf-8")
        body = re.sub(r"\A---\n.*?\n---\n", "", body, flags=re.S).lstrip()   # Quarto's YAML; replaced below

        # Copy figures next to the site's other images and point the post at them.
        shutil.rmtree(IMAGES, ignore_errors=True)
        IMAGES.mkdir(parents=True)
        def move_figure(match):
            src = HERE / match.group(1)
            name = re.sub(r"-output-\d+", "", src.name)                    # fig-keep-top-k.png
            shutil.copyfile(src, IMAGES / name)
            return f"](/images/blog/{SLUG}/{name})"
        body = tidy(re.sub(rf"\]\(({re.escape(out_files.name)}/[^)]+)\)", move_figure, body))
    finally:
        TMP.unlink(missing_ok=True)
        out_md.unlink(missing_ok=True)
        shutil.rmtree(out_files, ignore_errors=True)

    draft = SITE / "_drafts" / f"{SLUG}.md"
    target = SITE / "_posts" / f"{fm['date']}-{SLUG}.md" if args.publish else draft
    target.parent.mkdir(exist_ok=True)
    target.write_text(header + body, encoding="utf-8", newline="\n")
    if args.publish:
        draft.unlink(missing_ok=True)
    print(f"Wrote {target.relative_to(SITE)} and {len(list(IMAGES.iterdir()))} figure(s) in {IMAGES.relative_to(SITE)}")


if __name__ == "__main__":
    sys.exit(main())

"""PDF export with matplotlib charts, so no browser is needed."""
import io
import re
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib.styles import getSampleStyleSheet  # noqa: E402
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table  # noqa: E402

from analysis import DISCLAIMER  # noqa: E402

def _chart(df, columns, title):
    fig, axis = plt.subplots(figsize=(7, 2.8))
    for column in columns:
        axis.plot(df.index, df[column], label=column, linewidth=1)
    axis.set_title(title)
    axis.legend()
    fig.autofmt_xdate()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return Image(buffer, width=460, height=190)

def _text(markdown, styles):
    for line in markdown.splitlines():
        clean = escape(re.sub(r"[*`]", "", line).strip()).replace("₹", "INR ")
        if clean.startswith("#"):
            yield Paragraph(clean.lstrip("# "), styles["Heading2"])
        elif clean:
            yield Paragraph(clean, styles["BodyText"])

def build_pdf(title, author, df, metrics, plan, report):
    styles, out = getSampleStyleSheet(), io.BytesIO()
    story = [Paragraph(escape(title), styles["Title"]), Paragraph(f"Built by {escape(author)}", styles["Italic"]),
             Paragraph(DISCLAIMER, styles["Italic"]), Spacer(1, 12),
             Table([[k.replace("_", " "), str(v)] for k, v in metrics.items()]),
             _chart(df, ["Close", "SMA50", "SMA200"], "Price and averages"),
             _chart(df, ["RSI"], "RSI"), _chart(df, ["Drawdown"], "Drawdown %"),
             Paragraph("Levels to watch", styles["Heading2"]),
             Table([[name, str(level)] for name, level, _ in plan]), *_text(report, styles)]
    SimpleDocTemplate(out, title=title).build(story)
    return out.getvalue()

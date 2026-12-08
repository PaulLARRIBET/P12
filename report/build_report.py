"""Build the business report (French PDF): report/rapport_metier.pdf.

The figures are recomputed from the trained model and the cleaned dataset, so the
report always matches the current model. MLflow screenshots placed in docs/mlflow/
(*.png) are added in the appendix.

Run with: uv run --group report python report/build_report.py
"""

import json
import re
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)
from sklearn.model_selection import train_test_split  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "rapport_metier.pdf"
FIG_DIR = ROOT / "report" / "figures"
SCREENSHOTS = ROOT / "docs" / "mlflow"

# Captions of the MLflow screenshots, by file name prefix (number)
SCREENSHOT_CAPTIONS = {
    "1": "Les trois expériences MLflow : comparaison des modèles, optimisation et pipeline d'entraînement.",
    "2": "Comparaison des 6 modèles en validation croisée (MAE, R², RMSE, part à moins de 20 %). "
         "Le Random Forest est étiqueté comme meilleur modèle (best_in_comparison).",
    "3": "Comparaison graphique du R² moyen des 6 modèles : les modèles à base d'arbres (en rouge) "
         "devancent nettement les modèles linéaires (en bleu).",
    "4": "Grid search : les 54 combinaisons de réglages testées, triées par R² moyen. La meilleure "
         "(max_depth 20, max_features 0,5, min_samples_leaf 1, 300 arbres) est retenue.",
    "5": "Run final : description, métriques de validation croisée et de test, réglages retenus.",
    "5b": "Run final : étiquettes (modèle retenu, conclusion).",
    "6": "Run du pipeline d'entraînement automatisé (train.py) avec le résultat du contrôle qualité.",
}

# Crop boxes (left, top, right, bottom) in pixels, applied to a copy of very wide screenshots
SCREENSHOT_CROPS = {"5": (0, 0, 1150, 1050)}

TARGET = "Yield_(tons/ha)"
TEMP, RAIN = "Average_temperature_(°C)", "Average_rainfall_(mm/year)"

CROPS_FR = {
    "Cassava": "Manioc", "Maize": "Maïs", "Plantains and others": "Bananes plantains",
    "Potatoes": "Pommes de terre", "Rice, paddy": "Riz paddy", "Sorghum": "Sorgho",
    "Soybeans": "Soja", "Sweet potatoes": "Patates douces", "Wheat": "Blé", "Yams": "Ignames",
}
FEATURES_FR = {
    "Item": "Culture", "Area": "Pays", "Pesticides_(tons)": "Pesticides",
    TEMP: "Température", RAIN: "Pluviométrie",
}

# Cross-validation results of model_training.ipynb (5 folds, training set)
MODEL_COMPARISON = [
    # model, R², MAE (t/ha), within 20 %
    ("Random Forest", 0.941, 0.96, 0.724),
    ("Gradient Boosting", 0.908, 1.50, 0.477),
    ("Arbre de décision", 0.902, 1.17, 0.679),
    ("Régression linéaire", 0.715, 2.91, 0.265),
    ("Ridge", 0.714, 2.90, 0.266),
    ("Lasso", 0.699, 2.83, 0.272),
]

# Chart colours (reference categorical palette, fixed order) and inks
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def fr(x, digits=1):
    """French number formatting: 0.947 -> '0,947'."""
    return f"{x:.{digits}f}".replace(".", ",")


def pct(x):
    return f"{x * 100:.0f} %"


# ---------- Figures ----------

def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_yield_by_crop(df):
    stats = df.groupby("Item")[TARGET].median().sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.barh([CROPS_FR[c] for c in stats.index], stats.values, color=BLUE, height=0.6)
    for i, v in enumerate(stats.values):
        ax.text(v + 0.2, i, fr(v), va="center", fontsize=9, color=INK)
    ax.set_xlabel("Rendement médian (t/ha)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    return save(fig, "rendement_par_culture.png")


def fig_model_comparison():
    names = [m[0] for m in MODEL_COMPARISON][::-1]
    within = [m[3] for m in MODEL_COMPARISON][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    bar_colors = [BLUE if n == "Random Forest" else "#9dc8f7" for n in names]
    ax.barh(names, [w * 100 for w in within], color=bar_colors, height=0.6)
    for i, w in enumerate(within):
        ax.text(w * 100 + 1, i, pct(w), va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Prédictions à moins de 20 % du rendement réel (validation croisée)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    return save(fig, "comparaison_modeles.png")


def shap_importance(model, X_test):
    prep = model.named_steps["preprocessor"]
    sample = X_test.sample(1000, random_state=42)
    values = shap.TreeExplainer(model.named_steps["model"]).shap_values(prep.transform(sample))
    names = prep.get_feature_names_out()
    importance = {
        f: np.abs(values[:, [i for i, n in enumerate(names) if n == f or n.startswith(f + "_")]].sum(axis=1)).mean()
        for f in FEATURES_FR
    }
    return pd.Series(importance).sort_values()


def fig_importance(importance):
    share = importance / importance.sum()
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    ax.barh([FEATURES_FR[f] for f in importance.index], share.values * 100, color=BLUE, height=0.6)
    for i, s in enumerate(share.values):
        ax.text(s * 100 + 1, i, pct(s), va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 70)
    ax.set_xlabel("Part de l'importance dans les prédictions (valeurs SHAP)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    return save(fig, "importance_variables.png")


def fig_temperature_effect(model, X_ref):
    crops = [("Maize", BLUE), ("Wheat", ORANGE), ("Potatoes", AQUA), ("Cassava", YELLOW)]
    temps = np.arange(8, 30, 2)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for crop, color in crops:
        preds = np.array([model.predict(X_ref.assign(Item=crop, **{TEMP: t})).mean() for t in temps])
        rel = (preds / preds.mean() - 1) * 100
        ax.plot(temps, rel, color=color, linewidth=2, marker="o", markersize=4, label=CROPS_FR[crop])
        ax.text(temps[-1] + 0.4, rel[-1], CROPS_FR[crop], va="center", fontsize=9, color=INK)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xlim(7, 32)
    ax.set_xlabel("Température moyenne (°C)")
    ax.set_ylabel("Rendement vs moyenne de la culture (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    style_axes(ax)
    return save(fig, "effet_temperature.png")


def climate_scenarios(model, X_ref):
    crops = sorted(CROPS_FR)
    baseline = {c: model.predict(X_ref.assign(Item=c)).mean() for c in crops}
    rows = []
    for t_label, t in [("Frais (10 °C)", 10), ("Tempéré (18 °C)", 18), ("Chaud (26 °C)", 26)]:
        for r_label, r in [("sec (500 mm)", 500), ("humide (1 500 mm)", 1500)]:
            gain = {c: model.predict(X_ref.assign(Item=c, **{TEMP: t, RAIN: r})).mean() / baseline[c] - 1
                    for c in crops}
            ranked = sorted(gain.items(), key=lambda kv: kv[1], reverse=True)
            rows.append([
                f"{t_label}, {r_label}",
                ", ".join(f"{CROPS_FR[c]} ({g * 100:+.0f} %)" for c, g in ranked[:3]),
                f"{CROPS_FR[ranked[-1][0]]} ({ranked[-1][1] * 100:+.0f} %)",
            ])
    return rows


# ---------- PDF building blocks ----------

styles = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=styles["Normal"], fontName="Helvetica", fontSize=10, leading=14.5,
                      textColor=colors.HexColor(INK), spaceAfter=6)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8.5, leading=11.5, textColor=colors.HexColor(INK_2))
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.8, leading=11.5, spaceAfter=0)
CELL_B = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold")
H1 = ParagraphStyle("h1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=17, leading=21,
                    textColor=colors.HexColor("#0f4a96"), spaceBefore=12, spaceAfter=10, keepWithNext=1)
H2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, leading=16,
                    textColor=colors.HexColor(INK), spaceBefore=10, spaceAfter=5, keepWithNext=1)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=14, bulletIndent=4, spaceAfter=3)
CAPTION = ParagraphStyle("caption", parent=SMALL, alignment=TA_CENTER, spaceBefore=2, spaceAfter=10)


NBSP = "\u00a0"


def typo(text):
    """French typography: non-breaking spaces inside numbers and before units and : ; ? %."""
    text = re.sub(r"(\d) (\d{3})", rf"\1{NBSP}\2", text)
    text = re.sub(r" (%|°C|t/ha|mm|:|;|\?|»)", rf"{NBSP}\1", text)
    return text.replace("« ", f"«{NBSP}")


def p(text, style=BODY):
    return Paragraph(typo(text), style)


def bullets(items):
    return [Paragraph(typo(t), BULLET, bulletText="•") for t in items]


def figure(path, caption, width=16 * cm):
    img = Image(str(path))
    img.drawWidth, img.drawHeight = width, width * img.imageHeight / img.imageWidth
    return KeepTogether([img, p(caption, CAPTION)])


def table(rows, col_widths, header=True, bold_first_col=False):
    data = [[p(escape(str(c)) if not str(c).startswith("<") else str(c),
               CELL_B if (header and i == 0) or (bold_first_col and j == 0) else CELL)
             for j, c in enumerate(row)] for i, row in enumerate(rows)]
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef4fc")),
                  ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(BLUE))]
    t.setStyle(TableStyle(style))
    return t


def kpi_tiles(items):
    """Row of headline numbers: (value, label)."""
    value_style = ParagraphStyle("kv", parent=BODY, fontName="Helvetica-Bold", fontSize=20, leading=24,
                                 alignment=TA_CENTER, textColor=colors.HexColor("#0f4a96"), spaceAfter=2)
    label_style = ParagraphStyle("kl", parent=SMALL, alignment=TA_CENTER)
    cells = [[p(v, value_style), p(lbl, label_style)] for v, lbl in items]
    t = Table([cells], colWidths=[4 * cm] * len(items))
    t.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f7f9fc")),
        ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t


def pipeline_diagram():
    """CI/CD pipeline: tests -> training -> Docker -> publication."""
    w, h = 16 * cm, 4.2 * cm
    d = Drawing(w, h)
    box_w, box_h = 3.5 * cm, 1.35 * cm

    def box(x, y, title, sub, fill):
        d.add(Rect(x, y, box_w, box_h, rx=5, ry=5, fillColor=colors.HexColor(fill),
                   strokeColor=colors.HexColor(BLUE), strokeWidth=0.8))
        d.add(String(x + box_w / 2, y + box_h - 0.5 * cm, title, fontName="Helvetica-Bold", fontSize=8.5,
                     textAnchor="middle", fillColor=colors.HexColor(INK)))
        d.add(String(x + box_w / 2, y + 0.35 * cm, sub, fontName="Helvetica", fontSize=7.5,
                     textAnchor="middle", fillColor=colors.HexColor(INK_2)))

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=colors.HexColor(INK_2), strokeWidth=1))
        d.add(Polygon([x2, y2, x2 - 5, y2 + 3, x2 - 5, y2 - 3], fillColor=colors.HexColor(INK_2),
                      strokeColor=None))

    top, bottom = 2.6 * cm, 0.3 * cm
    mid = (top + bottom) / 2
    gap = (w - 4 * box_w) / 3
    xs = [i * (box_w + gap) for i in range(4)]
    box(xs[0], top, "Tests API et modèle", "pytest", "#eef4fc")
    box(xs[0], bottom, "Tests application", "pytest, fausse API", "#eef4fc")
    box(xs[1], top, "Entraînement", "train.py + contrôle", "#e8f7f2")
    box(xs[2], mid, "Image Docker", "build + test", "#eef4fc")
    box(xs[3], mid, "Publication", "registre GHCR", "#fdf1e9")
    arrow(xs[0] + box_w, top + box_h / 2, xs[1], top + box_h / 2)
    arrow(xs[1] + box_w, top + box_h / 2, xs[2], mid + box_h * 0.75)
    arrow(xs[0] + box_w, bottom + box_h / 2, xs[2], mid + box_h * 0.25)
    arrow(xs[2] + box_w, mid + box_h / 2, xs[3], mid + box_h / 2)
    return d


def on_page(canvas, doc):
    if doc.page == 1:
        return
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor(INK_2))
    canvas.drawString(2 * cm, 1.2 * cm, "Prédiction du rendement des cultures - Rapport métier")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page}")
    canvas.restoreState()


# ---------- Report ----------

def build():
    df = pd.read_csv(ROOT / "data" / "final_dataset.csv")
    model = joblib.load(ROOT / "models" / "model.joblib")
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text())
    test, train = metrics["test_metrics"], metrics["train_metrics"]

    X, y = df.drop(columns=TARGET), df[TARGET]
    _, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    X_ref = X_test.sample(500, random_state=0)

    print("Computing figures...")
    f_crops = fig_yield_by_crop(df)
    f_models = fig_model_comparison()
    importance = shap_importance(model, X_test)
    share = (importance / importance.sum()).to_dict()
    f_importance = fig_importance(importance)
    f_temp = fig_temperature_effect(model, X_ref)
    scenarios = climate_scenarios(model, X_ref)

    s = []

    # --- Cover
    title = ParagraphStyle("title", parent=H1, fontSize=26, leading=32, spaceAfter=14)
    s += [Spacer(1, 5 * cm),
          p("Prédiction du rendement des cultures", title),
          p("Rapport métier", ParagraphStyle("sub", parent=H2, fontSize=16, textColor=colors.HexColor(INK_2))),
          Spacer(1, 1.2 * cm),
          p("Un modèle d'apprentissage automatique pour estimer le rendement agricole (tonnes par hectare) "
            "selon le pays, la culture et le climat, et recommander les cultures les plus adaptées."),
          Spacer(1, 6 * cm),
          p(f"Paul Larribet - Projet 12, OpenClassrooms<br/>{date.today().strftime('%d/%m/%Y')}", SMALL),
          PageBreak()]

    # --- Executive summary
    s += [p("Résumé", H1),
          kpi_tiles([
              (fr(test["r2"], 2), "part des écarts de rendement expliquée par le modèle (R²)"),
              (f"{fr(test['mae'])} t/ha", "erreur moyenne, pour un rendement moyen de 7,1 t/ha"),
              (pct(test["within_20pct"]), "des prévisions à moins de 20 % du rendement réel"),
              ("10 / 101", "cultures et pays couverts"),
          ]),
          Spacer(1, 10),
          p("<b>Objectif.</b> Aider un agriculteur ou un conseiller agricole à anticiper le rendement d'une "
            "culture et à choisir les cultures les plus adaptées à son contexte : pays, température, "
            "pluviométrie et niveau d'utilisation de pesticides."),
          p("<b>Ce que nous avons construit.</b> Un modèle de prédiction entraîné sur 13 130 observations "
            "réelles (101 pays, 10 cultures, 1990-2013), accessible depuis une application web simple : "
            "on saisit son contexte, et l'application donne le rendement attendu, l'explique, ou classe "
            "toutes les cultures possibles."),
          p("<b>Principaux enseignements.</b>"),
          *bullets([
              f"Le <b>choix de la culture</b> est de loin le premier facteur ({pct(share['Item'])} de "
              "l'importance) : les tubercules produisent 10 à 18 t/ha, les céréales et le soja 2 à 4 t/ha.",
              "La <b>température</b> est le facteur climatique le plus déterminant, avec un effet opposé "
              "selon les cultures : les céréales préfèrent la fraîcheur, le manioc la chaleur.",
              "Le modèle est <b>fiable</b> : dans 3 cas sur 4, sa prévision est assez précise pour "
              "planifier une récolte ou un budget.",
          ]),
          p("<b>Recommandations clés.</b>"),
          *bullets([
              "Climat frais et humide : privilégier le <b>maïs</b>, le <b>sorgho</b> et le <b>blé</b>.",
              "Climat chaud : privilégier le <b>manioc</b> et les <b>bananes plantains</b> ; éviter le maïs "
              "et le sorgho, qui perdent près de 40 % de rendement.",
              "Sous 500 mm de pluie par an, prévoir l'irrigation ou des cultures plus résistantes à la "
              "sécheresse.",
              "Étape suivante : croiser les prévisions avec les prix de marché locaux pour classer les "
              "cultures par rentabilité, et pas seulement par rendement.",
          ]),
          PageBreak()]

    # --- 1. Context
    s += [p("1. Contexte et objectifs", H1),
          p("Le rendement d'une culture dépend de nombreux facteurs : la plante elle-même, le climat, "
            "le sol, les pratiques agricoles. Pour un agriculteur, l'anticiper permet de mieux planifier "
            "les semis, les achats d'intrants, la main-d'oeuvre et la vente de la récolte."),
          p("Le projet répond à deux questions :"),
          *bullets([
              "<b>Prédiction</b> : quel rendement attendre pour une culture donnée, dans un contexte donné ?",
              "<b>Recommandation</b> : dans ce contexte, quelles cultures devraient donner les meilleurs "
              "rendements ?",
          ]),
          p("Les réponses sont fournies par un service de prédiction (API) et une application web, "
            "mis à jour automatiquement à chaque évolution des données ou du modèle.")]

    # --- 2. Data
    s += [p("2. Les données", H1),
          p("Sources étudiées", H2),
          table([
              ["Source", "Contenu", "Utilisation"],
              ["Crop Yield Prediction Dataset", "Rendement par pays, culture et année, avec pluviométrie, "
               "pesticides et température (données FAO et Banque mondiale)", "Retenue"],
              ["Agriculture Crop Yield Dataset", "Rendement par parcelle avec type de sol, irrigation, "
               "engrais, météo", "Analysée, non fusionnée"],
          ], [4.5 * cm, 8.5 * cm, 3 * cm]),
          p("Stratégie de fusion", H2),
          p("L'objectif initial était d'enrichir les rendements par culture avec les facteurs agronomiques "
            "(irrigation, engrais) du second jeu de données. L'analyse a montré que cette fusion n'était "
            "pas possible de façon fiable :"),
          *bullets([
              "<b>Aucune clé de jointure</b> : le second jeu de données n'indique ni pays ni année, seulement "
              "une grande région.",
              "<b>Des données qui semblent simulées</b> : distributions parfaitement uniformes, même rendement "
              "moyen pour toutes les cultures, rendements négatifs.",
          ]),
          p("Fusionner les deux sources aurait obligé à inventer un lien entre elles. Le jeu de données "
            "final repose donc sur la première source, dont la cohérence a été vérifiée fichier par fichier "
            "(pluviométrie, pesticides, température). L'irrigation et la fertilisation sont approchées par "
            "des variables disponibles :"),
          table([
              ["Facteur manquant", "Variable de remplacement", "Raison"],
              ["Irrigation", "Pluviométrie", "Là où il pleut peu, un bon rendement suppose d'irriguer."],
              ["Engrais, intensité", "Pesticides", "Les pays qui utilisent beaucoup de pesticides ont "
               "une agriculture intensive (engrais, mécanisation)."],
              ["Sol, pratiques", "Pays", "Le pays résume les facteurs structurels stables dans le temps."],
          ], [3.6 * cm, 3.8 * cm, 8.6 * cm]),
          p("Nettoyage", H2),
          *bullets([
              "Valeurs manquantes de pluviométrie (codées « .. ») retirées ; les Bahamas sont exclues "
              "(pluviométrie identique sur toute la période, irréaliste).",
              "<b>Doublons supprimés</b> : le fichier de température contenait plusieurs relevés par pays "
              "et par année, ce qui dupliquait chaque ligne de rendement. Les relevés sont moyennés "
              "(28 242 lignes ramenées à 13 130, sans perte d'information).",
              "Rendement converti en tonnes par hectare ; année retirée pour que le modèle n'apprenne pas "
              "une simple tendance dans le temps.",
          ]),
          p("Le jeu de données final compte <b>13 130 observations</b>, 101 pays, 10 cultures, sans valeur "
            "manquante ni colonne redondante."),
          figure(f_crops, "Figure 1 - Rendement médian par culture. Les tubercules produisent beaucoup plus "
                          "de tonnes par hectare que les céréales.")]

    # --- 3. Model
    s += [p("3. Le modèle de prédiction", H1),
          p("Démarche", H2),
          p("Six modèles de complexité croissante ont été comparés, des plus simples (relations linéaires) "
            "aux plus flexibles (ensembles d'arbres de décision). Pour une comparaison honnête :"),
          *bullets([
              "20 % des données ont été mises de côté dès le départ et n'ont servi qu'une seule fois, pour "
              "l'évaluation finale ;",
              "chaque modèle a été évalué par validation croisée (5 entraînements successifs sur des "
              "parties différentes des données) ;",
              "tous les tirages aléatoires sont fixés : les résultats sont reproductibles à l'identique.",
          ]),
          p("Les métriques suivies sont le <b>R²</b> (part des écarts de rendement expliquée), l'<b>erreur "
            "moyenne</b> en t/ha (MAE et RMSE) et une métrique métier : la <b>part des prévisions à moins "
            "de 20 % du rendement réel</b>, qui indique dans combien de cas la prévision est assez "
            "précise pour être utilisée."),
          table([["Modèle", "R²", "Erreur moyenne", "À moins de 20 %"]] +
                [[n, fr(r2, 3), f"{fr(mae, 2)} t/ha", pct(w)] for n, r2, mae, w in MODEL_COMPARISON],
                [6 * cm, 3 * cm, 3.5 * cm, 3.5 * cm]),
          Spacer(1, 6),
          figure(f_models, "Figure 2 - Les modèles à base d'arbres (Random Forest en tête) sont nettement "
                           "plus précis que les modèles linéaires."),
          p("Les modèles linéaires échouent parce que l'effet du climat dépend de la culture : une "
            "température élevée favorise le manioc mais pénalise le blé. Les ensembles d'arbres capturent "
            "ces interactions. Le <b>Random Forest</b>, qui combine 300 arbres de décision, a été retenu."),
          p("Optimisation", H2),
          p("Les réglages du Random Forest ont été optimisés par une recherche systématique (« grid "
            "search ») : 54 combinaisons testées, chacune en validation croisée. Le gain est faible (R² de "
            "0,941 à 0,944) : les réglages par défaut étaient déjà bien adaptés."),
          p("Résultats sur les données de test", H2),
          table([
              ["Indicateur", "Valeur", "Lecture"],
              ["R²", fr(test["r2"], 3), "Le modèle explique 95 % des écarts de rendement."],
              ["Erreur moyenne (MAE)", f"{fr(test['mae'], 2)} t/ha", "Écart moyen entre prévision et réalité."],
              ["RMSE", f"{fr(test['rmse'], 2)} t/ha", "Plus sensible aux grosses erreurs (cultures à fort "
               "rendement)."],
              ["À moins de 20 %", pct(test["within_20pct"]), "Près de 3 prévisions sur 4 sont utilisables "
               "pour planifier."],
              ["R² sur l'entraînement", fr(train["r2"], 3), "Écart limité avec le test : le modèle "
               "généralise bien."],
          ], [4.2 * cm, 2.8 * cm, 9 * cm]),
          p("Suivi des expérimentations", H2),
          p("Chaque essai a été enregistré dans MLflow, un journal de bord des expérimentations, réparti "
            "en deux expériences : la comparaison des modèles, puis l'optimisation du modèle retenu. Chaque "
            "essai y est décrit et étiqueté (étape, modèle retenu, conclusion), ce qui permet de retrouver "
            "et de justifier chaque décision. Les captures d'écran figurent en annexe.")]

    # --- 4. Drivers
    s += [p("4. Ce qui détermine le rendement", H1),
          p("Pour comprendre le modèle, on mesure l'influence de chaque variable sur ses prévisions "
            "(méthode SHAP) : pour chaque prévision, de combien chaque variable fait monter ou baisser le "
            "rendement par rapport à la moyenne."),
          figure(f_importance, "Figure 3 - Importance des variables dans les prévisions du modèle."),
          *bullets([
              f"<b>La culture ({pct(share['Item'])})</b> : choisir la culture compte bien plus que tout "
              "autre facteur.",
              f"<b>Les pesticides ({pct(share['Pesticides_(tons)'])})</b> : un marqueur d'agriculture "
              "intensive (intrants, engrais, mécanisation), plutôt qu'un effet des pesticides seuls.",
              f"<b>La température ({pct(share[TEMP])})</b> : le facteur climatique le plus influent.",
              f"<b>Le pays ({pct(share['Area'])}) et la pluviométrie ({pct(share[RAIN])})</b> : des effets "
              "plus modestes une fois la culture et la température connues.",
          ]),
          p("L'application web montre aussi ce détail pour chaque prévision : un graphique indique, "
            "variable par variable, ce qui fait monter ou baisser le rendement attendu (explication "
            "locale).")]

    # --- 5. Recommendations
    s += [p("5. Recommandations pour l'agriculteur", H1),
          figure(f_temp, "Figure 4 - Effet de la température sur le rendement prévu, pour quatre cultures "
                         "(autres facteurs inchangés)."),
          p("Comparer les cultures en tonnes par hectare serait trompeur : une tonne de pommes de terre "
            "n'a pas la valeur d'une tonne de blé. Le tableau ci-dessous classe donc les cultures selon "
            "<b>le gain de rendement qu'un climat leur apporte</b>, par rapport à leur rendement dans les "
            "conditions réelles."),
          table([["Climat", "Cultures les plus favorisées", "Moins adaptée"]] + scenarios,
                [4.2 * cm, 8.3 * cm, 3.5 * cm]),
          Spacer(1, 8),
          *bullets([
              "<b>Climat frais et humide</b> (environ 10 °C, 1 500 mm/an) : les meilleures conditions "
              "pour les céréales. Privilégier le <b>maïs</b>, le <b>sorgho</b> et le <b>blé</b>.",
              "<b>Climat frais et sec</b> : les gains sont beaucoup plus faibles et le soja recule. L'eau "
              "est le facteur limitant : envisager l'irrigation.",
              "<b>Climat tempéré</b> (environ 18 °C) : par temps sec, les <b>patates douces</b> et les "
              "<b>pommes de terre</b> ; par temps humide, le <b>sorgho</b> et le <b>riz</b>. Le maïs recule "
              "de 20 à 25 %.",
              "<b>Climat chaud</b> (environ 26 °C) : aucune culture ne gagne en rendement. Les plus "
              "résistantes sont les <b>bananes plantains</b> et le <b>manioc</b> (meilleurs rendements vers "
              "28 °C). Éviter le maïs et le sorgho (près de -40 %).",
              "<b>Faible pluviométrie</b> : sous 500 mm/an, le sorgho, le blé, le maïs, les ignames, le riz "
              "et le soja perdent 10 à 30 % de rendement.",
          ]),
          p("Pour une situation précise, l'agriculteur utilise l'application : le mode "
            "<b>Recommandation</b> classe toutes les cultures pour son pays et son climat, et le mode "
            "<b>Prédiction</b> détaille le rendement attendu pour une culture.")]

    # --- 6. Production
    s += [p("6. Mise à disposition et automatisation", H1),
          p("Un service et une application", H2),
          table([
              ["Composant", "Rôle"],
              ["Service de prédiction (API)", "Reçoit un contexte et renvoie une prévision (/predict), un "
               "classement des cultures (/recommend) ou l'explication d'une prévision (/explain)."],
              ["Application web", "Interface simple : choix du mode, curseurs pour le climat, bouton, puis "
               "affichage du rendement, d'un graphique et d'un tableau. Elle interroge l'API et ne contient "
               "aucun calcul de prédiction."],
              ["Conteneur Docker", "Le service est empaqueté avec tout ce dont il a besoin : il fonctionne "
               "à l'identique sur n'importe quelle machine."],
          ], [4.5 * cm, 11.5 * cm]),
          p("Pipeline d'automatisation (MLOps et CI/CD)", H2),
          KeepTogether([
              p("À chaque modification du projet, une chaîne automatique vérifie, réentraîne et publie le "
                "service, sans intervention manuelle :"),
              pipeline_diagram(),
              p("Figure 5 - Étapes du pipeline automatique (GitHub Actions).", CAPTION),
          ]),
          *bullets([
              "<b>Tests</b> : 35 tests automatiques vérifient le service, l'entraînement et l'application.",
              "<b>Entraînement et évaluation</b> : le modèle est réentraîné à partir des données, puis "
              "évalué. Un <b>contrôle qualité</b> bloque la suite si le modèle se dégrade (R² inférieur "
              "à 0,90 ou moins de 65 % de prévisions à moins de 20 %).",
              "<b>Image Docker</b> : le service est construit avec le modèle tout juste entraîné, démarré "
              "et testé.",
              "<b>Publication</b> : l'image validée est publiée dans un registre, prête à être déployée.",
          ]),
          p("Chaque étape ne démarre que si la précédente a réussi : un modèle moins bon ou un service "
            "défaillant n'est jamais publié. En cas d'échec, une notification est envoyée par e-mail et "
            "le détail (journaux, métriques du modèle) est consultable dans GitHub.")]

    # --- 7. Limits
    s += [p("7. Limites et prochaines étapes", H1),
          *bullets([
              "<b>Rentabilité</b> : les données ne contiennent ni prix ni coûts de production. Le modèle "
              "classe les cultures par rendement, pas par revenu. Croiser les prévisions avec les prix de "
              "marché locaux est la prochaine étape pour recommander les cultures les plus rentables.",
              "<b>Échelle nationale</b> : les données sont des moyennes par pays et par année. Le modèle "
              "décrit une exploitation type, pas une parcelle précise (sol, irrigation et pratiques ne "
              "sont pas mesurés).",
              "<b>Corrélations, pas causes</b> : les pays frais sont aussi souvent plus riches et plus "
              "mécanisés, ce qui explique en partie les bons rendements céréaliers. Les scénarios très "
              "éloignés du climat réel d'un pays sont des extrapolations.",
              "<b>Données à enrichir</b> : des données à la parcelle (sol, irrigation, engrais) "
              "permettraient des recommandations plus personnalisées.",
          ])]

    # --- Appendix: MLflow screenshots
    s += [PageBreak(), p("Annexe - Suivi des expérimentations (MLflow)", H1)]
    shots = sorted(SCREENSHOTS.glob("*.png")) if SCREENSHOTS.exists() else []
    if shots:
        s.append(p("Captures de l'interface MLflow, le journal de bord des expérimentations."))
        for i, shot in enumerate(shots, 1):
            prefix = shot.stem.split("_")[0]
            label = SCREENSHOT_CAPTIONS.get(prefix, escape(shot.stem.replace("_", " ")))
            path, width = shot, 16 * cm
            if prefix in SCREENSHOT_CROPS:
                from PIL import Image as PILImage
                img = PILImage.open(shot)
                box = SCREENSHOT_CROPS[prefix]
                box = (box[0], box[1], min(box[2], img.width), min(box[3], img.height))
                FIG_DIR.mkdir(parents=True, exist_ok=True)
                path = FIG_DIR / f"capture_{shot.stem}.png"
                img.crop(box).save(path)
                width = 13 * cm
            s.append(figure(path, f"Capture {i} - {label}", width=width))
    else:
        s.append(p("<i>Captures d'écran à ajouter dans docs/mlflow/ puis régénérer le rapport.</i>"))

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm,
                            title="Prédiction du rendement des cultures - Rapport métier", author="Paul Larribet")
    doc.build(s, onFirstPage=on_page, onLaterPages=on_page)
    print(f"Report written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    build()

"""
Generate StudyIQ_Project_Report.pdf using ReportLab.
All evaluation numbers are read from results/model_metrics.json (real training results)
and the screenshots are the genuine ones captured from the running app.

Run:  python tools/generate_report.py
"""
import json
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

# ---- Student details ----
PROJECT_TITLE = "StudyIQ \u2013 AI-Powered Student Performance Prediction System"
STUDENT_NAME = "Anurag Mishra"
ENROLLMENT_NO = "2401031800137"
COLLEGE_NAME = "Silver Oak University"

BASE = Path(__file__).resolve().parent.parent
metrics = json.load(open(BASE / "results" / "model_metrics.json"))
df = pd.read_csv(BASE / "dataset" / "StudentPerformanceFactors.csv")

# ---- Styles ----
ss = getSampleStyleSheet()
NAVY = colors.HexColor("#1e3a8a")
body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=11, leading=16, alignment=TA_JUSTIFY, spaceAfter=6)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, textColor=NAVY, spaceBefore=10, spaceAfter=6)
center = ParagraphStyle("center", parent=body, alignment=TA_CENTER)
bullet = ParagraphStyle("bullet", parent=body, alignment=0, leftIndent=14, bulletIndent=2, spaceAfter=3)
caption = ParagraphStyle("caption", parent=center, fontSize=9.5, textColor=colors.grey)


def P(text):
    return Paragraph(text, body)


def bullets(items):
    return [Paragraph(i, bullet, bulletText="\u2022") for i in items]


def table(data, widths=None, header=True):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9ca3af")),
             ("FONTSIZE", (0, 0), (-1, -1), 9.5),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), NAVY),
                  ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    else:
        style += [("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                  ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eff6ff"))]
    t.setStyle(TableStyle(style))
    return t


def picture(name, max_w, max_h):
    path = BASE / "screenshots" / name
    w, h = PILImage.open(path).size
    scale = min(max_w / w, max_h / h)
    return Image(str(path), width=w * scale, height=h * scale)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 9)
    canvas.setFillColor(colors.grey)
    canvas.drawCentredString(A4[0] / 2, 1.2 * cm, f"StudyIQ Project Report | Page {doc.page}")
    canvas.restoreState()


story = []

# ---- Title block: project title + student details ----
story += [Spacer(1, 0.5 * cm),
          Paragraph("StudyIQ", ParagraphStyle("t", parent=center, fontSize=34, leading=40,
                                              textColor=NAVY, fontName="Helvetica-Bold")),
          Paragraph("AI-Powered Student Performance Prediction System",
                    ParagraphStyle("st", parent=center, fontSize=15, leading=20)),
          Spacer(1, 0.6 * cm),
          table([["Project Title", PROJECT_TITLE],
                 ["Student Name", STUDENT_NAME],
                 ["Enrollment Number", ENROLLMENT_NO],
                 ["College Name", COLLEGE_NAME]],
                widths=[4.5 * cm, 11.5 * cm], header=False),
          Spacer(1, 0.4 * cm)]

# ---- 1. Brief project overview ----
story += [Paragraph("1. Brief Project Overview", h1),
          P("StudyIQ is a web application that predicts a student's examination score from academic and personal "
            "factors such as hours studied, attendance, previous scores, sleep hours and tutoring sessions. A Random "
            "Forest Regression model is trained on the Kaggle dataset <i>Student Performance Factors</i> and used "
            "through a Streamlit interface with two pages: a Dashboard (dataset information, model metrics and "
            "charts) and a Student Performance Prediction form that shows the predicted score and a performance "
            "interpretation.")]

# ---- 2. Objectives ----
story += [Paragraph("2. Project Objectives", h1)]
story += bullets([
    "Inspect and clean the Student Performance Factors dataset.",
    "Train a Random Forest Regressor to predict <b>Exam_Score</b>.",
    "Evaluate the model using MAE, MSE, RMSE and R\u00b2 on unseen test data.",
    "Build a simple Streamlit application with input validation and a clear result display."])

# ---- 3. Technologies ----
story += [Paragraph("3. Technologies Used", h1),
          table([["Technology", "Purpose"],
                 ["Python", "Programming language"],
                 ["Pandas / NumPy", "Data loading, cleaning and numerical operations"],
                 ["Scikit-learn", "Preprocessing, Random Forest Regressor, evaluation metrics"],
                 ["Matplotlib / Seaborn", "Data visualisation"],
                 ["Streamlit", "Web application interface"],
                 ["Joblib", "Saving and loading the trained model"]],
                widths=[4.5 * cm, 11.5 * cm])]

# ---- 4. Dataset description ----
mv = metrics["missing_values_before_cleaning"]
story += [Paragraph("4. Dataset Description", h1),
          P("Source: Kaggle - <i>Student Performance Factors</i> by Lai Ng. (license CC0: Public Domain), available at https://www.kaggle.com/datasets/lainguyn123/student-performance-factors, file "
            f"<i>StudentPerformanceFactors.csv</i>. It contains <b>{df.shape[0]:,} records</b> and "
            f"<b>{df.shape[1]} columns</b>. The target variable is <b>Exam_Score</b>; the other 19 columns are "
            "input features, including Hours_Studied, Attendance, Previous_Scores, Sleep_Hours, Tutoring_Sessions, "
            "Parental_Involvement, Motivation_Level and Family_Income. Missing values were found in "
            + ", ".join(f"{k} ({v})" for k, v in mv.items()) + ".")]
num = df.drop(columns="Exam_Score").select_dtypes("number").describe().T
rows = [["Numeric column", "Min", "Max", "Mean"]]
for c, r in num.iterrows():
    rows.append([c, f"{r['min']:.0f}", f"{r['max']:.0f}", f"{r['mean']:.2f}"])
rows.append(["Exam_Score (target)", f"{df.Exam_Score.min()}", f"{df.Exam_Score.max()}", f"{df.Exam_Score.mean():.2f}"])
story += [table(rows, widths=[6 * cm, 3 * cm, 3 * cm, 3 * cm])]

# ---- 5. Machine learning methodology ----
story += [Paragraph("5. Machine Learning Methodology", h1)]
story += bullets([
    "<b>Cleaning:</b> duplicate rows removed (none found); "
    f"{metrics['scores_capped_at_100']} exam score above 100 capped at 100.",
    "<b>Missing values:</b> numeric columns filled with the median, categorical columns with the most frequent value.",
    "<b>Encoding:</b> categorical columns converted with One-Hot Encoding inside a Scikit-learn Pipeline.",
    f"<b>Split:</b> 80:20 train/test split ({metrics['train_samples']:,} training and "
    f"{metrics['test_samples']:,} test records, random_state=42).",
    "<b>Algorithm:</b> Random Forest Regressor (n_estimators=200, max_depth=12, min_samples_leaf=3, "
    "random_state=42). It averages many decision trees, which reduces overfitting.",
    "<b>Saving:</b> the trained pipeline is saved with Joblib and loaded by the Streamlit app for predictions."])

# ---- 6. Evaluation results ----
story += [Paragraph("6. Actual Model Evaluation Results", h1),
          P("The values below were computed on the unseen test set during training and read from "
            "<i>results/model_metrics.json</i>."),
          table([["Metric", "Value", "Meaning"],
                 ["MAE", f"{metrics['MAE']:.4f}", "Average absolute error in marks"],
                 ["MSE", f"{metrics['MSE']:.4f}", "Average squared error"],
                 ["RMSE", f"{metrics['RMSE']:.4f}", "Square root of MSE, in marks"],
                 ["R\u00b2 Score", f"{metrics['R2']:.4f}", "Share of score variance explained"]],
                widths=[3.5 * cm, 3.5 * cm, 9 * cm]),
          Spacer(1, 6)]
fi = list(metrics["feature_importance"].items())[:3]
story.append(P("Most important features: " + ", ".join(f"{k} ({v * 100:.1f}%)" for k, v in fi) + "."))
story.append(PageBreak())

# ---- 7. Screenshots ----
story += [Paragraph("7. Application Screenshots", h1),
          P("Screenshot 1: Dashboard with dataset information, model metrics and charts."),
          picture("dashboard.png", 11.5 * cm, 21 * cm),
          Paragraph("Figure 1: StudyIQ Dashboard (running application)", caption),
          PageBreak(),
          P("Screenshot 2: Student Performance Prediction with valid input and the predicted result."),
          picture("prediction.png", 12.5 * cm, 21 * cm),
          Paragraph("Figure 2: Prediction form, predicted exam score, interpretation and model information", caption)]

# ---- 8. Conclusion ----
story += [Paragraph("8. Conclusion", h1),
          P("StudyIQ shows that a Random Forest Regressor can estimate student examination scores from study habits "
            f"and background factors with an average error of about {metrics['MAE']:.2f} marks (R\u00b2 = "
            f"{metrics['R2']:.2f}). Attendance and hours studied were the most influential features. The Streamlit "
            "application makes the trained model easy to use. Predictions are estimates and not guaranteed "
            "examination results.")]

doc = SimpleDocTemplate(str(BASE / "StudyIQ_Project_Report.pdf"), pagesize=A4,
                        leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                        title="StudyIQ Project Report", author=STUDENT_NAME)
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("PDF created")

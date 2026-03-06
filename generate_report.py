"""
=============================================================
TITANIC SURVIVAL INSIGHT REPORT GENERATOR
=============================================================
Creates a 3-page professional PDF report using:
- Pandas
- NumPy
- FPDF

Dataset required:
data/titanic_with_predictions.csv
=============================================================
"""

import numpy as np
import pandas as pd
from fpdf import FPDF
from datetime import datetime


# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv("data/titanic_with_predictions.csv")

report_date = datetime.now().strftime("%B %d, %Y")


# =========================================================
# BASIC STATISTICS
# =========================================================

total_passengers = len(df)
total_survived = int(df["Survived"].sum())
overall_rate = total_survived / total_passengers * 100


# =========================================================
# SURVIVAL BY GENDER
# =========================================================

female_rate = df.loc[df["Sex"] == "female", "Survived"].mean() * 100
male_rate = df.loc[df["Sex"] == "male", "Survived"].mean() * 100


# =========================================================
# SURVIVAL BY CLASS
# =========================================================

class_rates = df.groupby("Pclass")["Survived"].mean() * 100

class1_rate = class_rates[1]
class2_rate = class_rates[2]
class3_rate = class_rates[3]


# =========================================================
# SURVIVAL BY AGE GROUP
# =========================================================

age_rates = df.groupby("AgeGroup")["Survived"].mean() * 100

child_rate = age_rates["Child"]
adult_rate = age_rates["Adult"]
senior_rate = age_rates["Senior"]


# =========================================================
# MODEL PERFORMANCE
# =========================================================

TP = len(df[(df["PredictedSurvival"] == 1) & (df["Survived"] == 1)])
TN = len(df[(df["PredictedSurvival"] == 0) & (df["Survived"] == 0)])
FP = len(df[(df["PredictedSurvival"] == 1) & (df["Survived"] == 0)])
FN = len(df[(df["PredictedSurvival"] == 0) & (df["Survived"] == 1)])

total_predictions = TP + TN + FP + FN

accuracy = (TP + TN) / total_predictions * 100
precision = TP / (TP + FP) * 100 if (TP + FP) else 0
recall = TP / (TP + FN) * 100 if (TP + FN) else 0


# =========================================================
# CORRELATIONS
# =========================================================

correlations = df.corr(numeric_only=True)["Survived"]

sex_corr = correlations["Sex_numeric"]
fare_corr = correlations["Fare"]
pclass_corr = correlations["Pclass"]


# =========================================================
# BASELINE MODEL
# =========================================================

baseline = max(df["Survived"].mean(), 1 - df["Survived"].mean()) * 100


# =========================================================
# CREATE PDF CLASS
# =========================================================

class PDF(FPDF):

    def header(self):

        self.set_font("Helvetica", "B", 10)
        self.set_text_color(100,100,100)

        self.cell(0,8,"Titanic Survival Intelligence Report",
                  align="C", new_x="LMARGIN", new_y="NEXT")

        self.line(10,self.get_y(),200,self.get_y())
        self.ln(3)


    def footer(self):

        self.set_y(-15)
        self.set_font("Helvetica","I",8)
        self.set_text_color(120,120,120)

        self.cell(0,10,f"Page {self.page_no()}/{{nb}}",
                  align="C")



pdf = PDF()
pdf.alias_nb_pages()
pdf.set_auto_page_break(auto=True, margin=20)



# =========================================================
# PAGE 1 : EXECUTIVE SUMMARY
# =========================================================

pdf.add_page()

pdf.set_font("Helvetica","B",20)
pdf.set_text_color(20,60,120)

pdf.cell(0,12,"Data-Driven Survival Intelligence",
         align="C", new_x="LMARGIN", new_y="NEXT")

pdf.set_font("Helvetica","",12)

pdf.cell(0,8,f"Titanic Disaster Analysis Report ({report_date})",
         align="C", new_x="LMARGIN", new_y="NEXT")

pdf.ln(5)


# Executive summary

pdf.set_font("Helvetica","B",13)
pdf.cell(0,8,"1. Executive Summary",
         new_x="LMARGIN", new_y="NEXT")

pdf.set_font("Helvetica","",10)

summary_text = f"""
Analysis of {total_passengers} passengers shows that
{total_survived} survived ({overall_rate:.1f}%).

Women survival rate: {female_rate:.1f}%
Men survival rate: {male_rate:.1f}%

1st class survival: {class1_rate:.1f}%
3rd class survival: {class3_rate:.1f}%

Our NumPy survival model achieved
{accuracy:.1f}% prediction accuracy.
"""

pdf.multi_cell(0,5,summary_text)


pdf.ln(3)



# =========================================================
# SURVIVAL TABLES
# =========================================================

pdf.set_font("Helvetica","B",13)
pdf.cell(0,8,"2. Survival Patterns",
         new_x="LMARGIN", new_y="NEXT")


pdf.set_font("Helvetica","B",10)
pdf.cell(60,6,"Gender",border=1,align="C")
pdf.cell(60,6,"Survival Rate",border=1,align="C")
pdf.ln()

pdf.set_font("Helvetica","",10)

pdf.cell(60,6,"Female",border=1,align="C")
pdf.cell(60,6,f"{female_rate:.1f}%",border=1,align="C")
pdf.ln()

pdf.cell(60,6,"Male",border=1,align="C")
pdf.cell(60,6,f"{male_rate:.1f}%",border=1,align="C")
pdf.ln(8)



# Class table

pdf.set_font("Helvetica","B",10)

pdf.cell(60,6,"Class",border=1,align="C")
pdf.cell(60,6,"Survival Rate",border=1,align="C")
pdf.ln()

pdf.set_font("Helvetica","",10)

for c,r in [(1,class1_rate),(2,class2_rate),(3,class3_rate)]:

    pdf.cell(60,6,f"Class {c}",border=1,align="C")
    pdf.cell(60,6,f"{r:.1f}%",border=1,align="C")
    pdf.ln()



# =========================================================
# PAGE 2 : MODEL
# =========================================================

pdf.add_page()

pdf.set_font("Helvetica","B",13)
pdf.cell(0,8,"3. Model Performance",
         new_x="LMARGIN", new_y="NEXT")

pdf.set_font("Helvetica","",10)

pdf.multi_cell(0,5,
"""
A custom survival scoring model was built
using NumPy without machine learning libraries.

Score combines gender, passenger class,
age and fare into a weighted formula.
""")



# Confusion matrix

pdf.ln(4)

pdf.set_font("Helvetica","B",10)

pdf.cell(50,6,"",border=1)
pdf.cell(50,6,"Predicted Dead",border=1,align="C")
pdf.cell(50,6,"Predicted Survived",border=1,align="C")
pdf.ln()

pdf.cell(50,6,"Actual Dead",border=1)
pdf.cell(50,6,str(TN),border=1,align="C")
pdf.cell(50,6,str(FP),border=1,align="C")
pdf.ln()

pdf.cell(50,6,"Actual Survived",border=1)
pdf.cell(50,6,str(FN),border=1,align="C")
pdf.cell(50,6,str(TP),border=1,align="C")


# Metrics

pdf.ln(10)

metrics = [
("Accuracy",accuracy),
("Precision",precision),
("Recall",recall)
]

for m,v in metrics:

    pdf.cell(60,6,m,border=1)
    pdf.cell(40,6,f"{v:.1f}%",border=1)
    pdf.ln()



# =========================================================
# PAGE 3 : RECOMMENDATIONS
# =========================================================

pdf.add_page()

pdf.set_font("Helvetica","B",13)

pdf.cell(0,8,"4. Recommendations",
         new_x="LMARGIN", new_y="NEXT")

pdf.set_font("Helvetica","",10)

recommendations = """
1. Increase lifeboat capacity for all passengers.
2. Ensure equal evacuation access across classes.
3. Prioritize vulnerable passengers in emergencies.
4. Monitor bias when using predictive systems.

Ethical AI design must ensure
fair treatment across gender,
age and economic status.
"""

pdf.multi_cell(0,5,recommendations)



# =========================================================
# SAVE PDF
# =========================================================

output_path = "Titanic_Insight_Report.pdf"

pdf.output(output_path)

print("Report created:", output_path)
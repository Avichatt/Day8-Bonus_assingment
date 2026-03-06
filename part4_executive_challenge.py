"""
=====================================================
PART 4 - EXECUTIVE CHALLENGE + BONUS
Titanic: Data-Driven Survival Intelligence
=====================================================
"""

import numpy as np
import pandas as pd

print("="*60)
print("PART 4: EXECUTIVE CHALLENGE")
print("="*60)

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

df = pd.read_csv("data/titanic_with_predictions.csv")

survived = df["Survived"].values
pclass = df["Pclass"].values
sex = df["Sex"].values
age = df["Age"].values


# ===================================================
# Q1 - WHO SHOULD BE PRIORITIZED FOR RESCUE
# ===================================================

print("\nQ1: Rescue Priority (Modern Ethics)\n")

child_rate = df[df["Age"] < 15]["Survived"].mean()*100
senior_rate = df[df["Age"] > 60]["Survived"].mean()*100
class1_rate = df[df["Pclass"]==1]["Survived"].mean()*100
class3_rate = df[df["Pclass"]==3]["Survived"].mean()*100

print(f"""
Priority 1: Children (<15)
Survival historically: {child_rate:.1f}%

Priority 2: Mothers with children

Priority 3: Elderly passengers (>60)
Historical survival: {senior_rate:.1f}%

Priority 4: Disabled / medical needs

Priority 5: Everyone else (no class discrimination)

Historic inequality:
1st class survival = {class1_rate:.1f}%
3rd class survival = {class3_rate:.1f}%

Modern rescue should prioritize vulnerability,
NOT wealth or ticket class.
""")


# ===================================================
# Q2 - ETHICAL CONCERNS
# ===================================================

print("\nQ2: Ethical Concerns\n")

print("""
1. WEALTH BIAS
Using Fare or Passenger Class means richer passengers
receive higher survival scores.

2. GENDER STEREOTYPING
Model favors females heavily which could reinforce
gender bias in automated decision systems.

3. AGE DISCRIMINATION
Older passengers receive lower survival scores,
which risks devaluing elderly lives.

Therefore life-and-death decisions should never be
fully automated.
""")


# ===================================================
# Q3 - INSURANCE UNDERWRITING
# ===================================================

print("\nQ3: Insurance Model Differences\n")

print("""
Insurance models predict RISK instead of survival.

Changes needed:

1. Reverse the objective
Higher score = higher risk.

2. Different important factors
Age → very important
Health → very important
Travel frequency → important

3. Remove restricted variables
Gender often illegal for pricing.

4. Continuous risk scoring
Premiums depend on risk bands.
""")


# ===================================================
# BONUS 1 - SURVIVAL BY CLASS (NUMPY ONLY)
# ===================================================

print("\nBONUS 1: Survival by Class (NumPy)")

mask1 = pclass == 1
mask2 = pclass == 2
mask3 = pclass == 3

print(f"""
Class 1 Survival: {np.mean(survived[mask1])*100:.1f}%
Class 2 Survival: {np.mean(survived[mask2])*100:.1f}%
Class 3 Survival: {np.mean(survived[mask3])*100:.1f}%
""")


# ===================================================
# BONUS 2 - SURVIVAL BY GENDER
# ===================================================

print("\nBONUS 2: Survival by Gender")

female_mask = sex == "female"
male_mask = sex == "male"

print(f"""
Female Survival: {np.mean(survived[female_mask])*100:.1f}%
Male Survival:   {np.mean(survived[male_mask])*100:.1f}%
""")


# ===================================================
# BONUS 3 - SURVIVAL PREDICTION FUNCTION
# ===================================================

print("\nBONUS 3: predict_survival() function")


def predict_survival(passenger):

    gender = 1 if passenger["Sex"]=="female" else 0

    age = passenger["Age"]/80
    pclass = (passenger["Pclass"]-1)/2
    fare = passenger["Fare"]/512

    family = passenger.get("SibSp",0)+passenger.get("Parch",0)+1
    family = (family-1)/10

    score = (
        0.4*gender +
        0.25*(1-pclass) +
        0.1*(1-age) +
        0.15*fare +
        0.1*(1-family)
    )

    prediction = "SURVIVED" if score>=0.5 else "DIED"

    return score, prediction


# ---------------------------------------------------
# TEST EXAMPLES
# ---------------------------------------------------

tests = [

{"Sex":"female","Pclass":1,"Age":25,"Fare":200},
{"Sex":"male","Pclass":3,"Age":30,"Fare":8},
{"Sex":"male","Pclass":2,"Age":5,"Fare":20},
{"Sex":"female","Pclass":3,"Age":65,"Fare":10},
]

for p in tests:

    score,pred = predict_survival(p)

    print(f"\nPassenger: {p}")
    print(f"Score: {score:.3f}")
    print(f"Prediction: {pred}")


print("\n"+"="*60)
print("PROJECT COMPLETE")
print("="*60)
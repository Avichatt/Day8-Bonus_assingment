"""
=============================================================
PART 2 - Advanced Pandas Engineering
=============================================================
Titanic: Data-Driven Survival Intelligence
Now using Pandas for advanced feature engineering.
=============================================================
"""

import numpy as np
import pandas as pd

# -------------------------------------------------------
# STEP 0: Load data with Pandas
# -------------------------------------------------------
print("=" * 60)
print("PART 2: ADVANCED PANDAS ENGINEERING")
print("=" * 60)

df = pd.read_csv("data/titanic.csv")

print("\nDataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nData Types:")
print(df.dtypes)


# -------------------------------------------------------
# TASK 1: Handle Missing Values
# -------------------------------------------------------
print("\n" + "-" * 60)
print("TASK 1: Handle Missing Values")
print("-" * 60)

# Age → fill with median age BY passenger class
# This is smarter than just using overall median
print("\nBefore filling - Missing Ages:", df["Age"].isnull().sum())

# Calculate median age for each class
median_class_1 = df[df["Pclass"] == 1]["Age"].median()
median_class_2 = df[df["Pclass"] == 2]["Age"].median()
median_class_3 = df[df["Pclass"] == 3]["Age"].median()

print(f"Median Age - Class 1: {median_class_1}")
print(f"Median Age - Class 2: {median_class_2}")
print(f"Median Age - Class 3: {median_class_3}")

# Fill missing ages based on class
for index in df.index:
    if pd.isnull(df.loc[index, "Age"]):
        pclass = df.loc[index, "Pclass"]
        if pclass == 1:
            df.loc[index, "Age"] = median_class_1
        elif pclass == 2:
            df.loc[index, "Age"] = median_class_2
        else:
            df.loc[index, "Age"] = median_class_3

print(f"After filling - Missing Ages: {df['Age'].isnull().sum()}")

# Embarked → fill with mode (most common value)
print(f"\nBefore filling - Missing Embarked: {df['Embarked'].isnull().sum()}")
most_common_embarked = df["Embarked"].mode()[0]  # mode() gives most frequent
print(f"Most common Embarked port: {most_common_embarked}")
df["Embarked"] = df["Embarked"].fillna(most_common_embarked)
print(f"After filling - Missing Embarked: {df['Embarked'].isnull().sum()}")


# -------------------------------------------------------
# TASK 2: Create New Features
# -------------------------------------------------------
print("\n" + "-" * 60)
print("TASK 2: Create New Features")
print("-" * 60)

# FamilySize = SibSp + Parch + 1
# SibSp = number of siblings/spouses on board
# Parch = number of parents/children on board
# +1 for the passenger themselves
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
print(f"FamilySize range: {df['FamilySize'].min()} to {df['FamilySize'].max()}")

# IsAlone = 1 if travelling alone, 0 otherwise
df["IsAlone"] = 0   # start with 0 for everyone
df.loc[df["FamilySize"] == 1, "IsAlone"] = 1   # set to 1 if alone
alone_count = df["IsAlone"].sum()
print(f"Passengers travelling alone: {alone_count} ({alone_count/len(df)*100:.1f}%)")

# FarePerPerson = Fare divided by FamilySize
df["FarePerPerson"] = df["Fare"] / df["FamilySize"]
print(f"Average FarePerPerson: ${df['FarePerPerson'].mean():.2f}")


# -------------------------------------------------------
# TASK 3: Create Categorical Bins
# -------------------------------------------------------
print("\n" + "-" * 60)
print("TASK 3: Create Categorical Bins")
print("-" * 60)

# AgeGroup: Child (0-14), Adult (15-60), Senior (60+)
def get_age_group(age):
    if age < 15:
        return "Child"
    elif age <= 60:
        return "Adult"
    else:
        return "Senior"

df["AgeGroup"] = df["Age"].apply(get_age_group)
print("\nAgeGroup distribution:")
print(df["AgeGroup"].value_counts())

# FareGroup: Low, Medium, High
# Using percentiles to decide the boundaries
fare_33 = df["Fare"].quantile(0.33)  # bottom 33%
fare_66 = df["Fare"].quantile(0.66)  # top 33%

def get_fare_group(fare):
    if fare <= fare_33:
        return "Low"
    elif fare <= fare_66:
        return "Medium"
    else:
        return "High"

df["FareGroup"] = df["Fare"].apply(get_fare_group)
print(f"\nFare boundaries: Low <= ${fare_33:.2f}, Medium <= ${fare_66:.2f}, High > ${fare_66:.2f}")
print("\nFareGroup distribution:")
print(df["FareGroup"].value_counts())


# -------------------------------------------------------
# TASK 4: Create Pivot Tables
# -------------------------------------------------------
print("\n" + "-" * 60)
print("TASK 4: Pivot Tables")
print("-" * 60)

# Pivot 1: Survival by Gender & Class
print("\n--- Survival Rate by Gender & Class ---")
pivot1 = pd.pivot_table(
    df,
    values="Survived",
    index="Sex",
    columns="Pclass",
    aggfunc="mean"
)
# Multiply by 100 to show as percentage
pivot1 = pivot1 * 100
pivot1 = pivot1.round(1)
print(pivot1)

print("\nKey Findings:")
print("- 1st Class Females have the HIGHEST survival rate")
print("- 3rd Class Males have the LOWEST survival rate")

# Pivot 2: Survival by FareGroup & Embarked
print("\n--- Survival Rate by FareGroup & Embarked ---")
pivot2 = pd.pivot_table(
    df,
    values="Survived",
    index="FareGroup",
    columns="Embarked",
    aggfunc="mean"
)
pivot2 = pivot2 * 100
pivot2 = pivot2.round(1)
print(pivot2)


# -------------------------------------------------------
# TASK 5: Correlation Matrix (numerical only)
# -------------------------------------------------------
print("\n" + "-" * 60)
print("TASK 5: Correlation Matrix")
print("-" * 60)

# Select only numerical columns
numeric_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", 
                "Fare", "FamilySize", "IsAlone", "FarePerPerson"]
correlation_matrix = df[numeric_cols].corr()

print("\nCorrelation with Survival:")
print(correlation_matrix["Survived"].sort_values(ascending=False))

print("\nFull Correlation Matrix:")
print(correlation_matrix.round(3))


# -------------------------------------------------------
# TASK 6: Rank Top 5 Features Affecting Survival
# -------------------------------------------------------
print("\n" + "-" * 60)
print("TASK 6: Top 5 Features Affecting Survival")
print("-" * 60)

# Get absolute correlation with Survived (ignore sign)
survival_corr = correlation_matrix["Survived"].drop("Survived")  # remove self-correlation
survival_corr_abs = survival_corr.abs().sort_values(ascending=False)

print("\nFeature Ranking by Correlation Strength:")
print(f"{'Rank':<5} {'Feature':<15} {'Correlation':<12} {'Abs Corr':<10}")
print("-" * 45)
for rank, (feature, abs_corr) in enumerate(survival_corr_abs.items(), 1):
    actual_corr = survival_corr[feature]
    direction = "+" if actual_corr > 0 else "-"
    print(f"{rank:<5} {feature:<15} {actual_corr:>+.4f}       {abs_corr:.4f}")
    if rank == 5:
        break

# Also check Gender (categorical) — we need to encode it
print("\n--- Special check: Gender effect ---")
gender_survival = df.groupby("Sex")["Survived"].mean() * 100
print(gender_survival)
print(f"\nFemale survival: {gender_survival['female']:.1f}%")
print(f"Male survival:   {gender_survival['male']:.1f}%")
print(f"Difference:      {gender_survival['female'] - gender_survival['male']:.1f} percentage points")

# Encode Sex as number for correlation
df["Sex_numeric"] = df["Sex"].map({"female": 1, "male": 0})
sex_corr = df["Sex_numeric"].corr(df["Survived"])
print(f"\nSex-Survival correlation: {sex_corr:.4f}")


# -------------------------------------------------------
# INSIGHT: Does wealth dominate gender in survival?
# -------------------------------------------------------
print("\n" + "=" * 60)
print("INSIGHT: Does wealth dominate gender in predicting survival?")
print("=" * 60)

print("\n--- Survival Rate by Gender within each Fare Group ---")
gender_fare = df.groupby(["FareGroup", "Sex"])["Survived"].agg(["mean", "count"])
gender_fare["mean"] = gender_fare["mean"] * 100
print(gender_fare.round(1))

print("\n--- Survival Rate by Gender within each Class ---")
gender_class = df.groupby(["Pclass", "Sex"])["Survived"].agg(["mean", "count"])
gender_class["mean"] = gender_class["mean"] * 100
print(gender_class.round(1))

print(f"""
CONCLUSION: Does wealth dominate gender?
-----------------------------------------
NO. Gender is a STRONGER predictor than wealth.

Evidence:
1. Sex-Survival correlation ({sex_corr:.4f}) is STRONGER than
   Fare-Survival correlation ({correlation_matrix.loc['Survived', 'Fare']:.4f}).

2. Even in LOW fare group, females survive much more than males.

3. Even 3rd class females ({df[(df['Pclass']==3) & (df['Sex']=='female')]['Survived'].mean()*100:.1f}% survival)
   survive more than 1st class males ({df[(df['Pclass']==1) & (df['Sex']=='male')]['Survived'].mean()*100:.1f}% survival).

4. The "women and children first" policy was the dominant factor.

5. Wealth (class/fare) is the SECOND most important factor,
   but it cannot override gender in most cases.

RANKING:
  1. Gender (strongest predictor)
  2. Passenger Class / Fare (second strongest)
  3. Age (weaker, but children had priority)
  4. Family Size (some effect)
""")

# -------------------------------------------------------
# Save cleaned dataset
# -------------------------------------------------------
print("\nSaving cleaned dataset...")
df.to_csv("data/titanic_cleaned.csv", index=False)
print("Saved as 'data/titanic_cleaned.csv'")

print("\nNew columns added:", ["FamilySize", "IsAlone", "FarePerPerson", 
                                "AgeGroup", "FareGroup", "Sex_numeric"])

print("\n" + "=" * 60)
print("PART 2 COMPLETE!")
print("=" * 60)

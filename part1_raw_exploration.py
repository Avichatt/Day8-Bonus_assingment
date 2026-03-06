import csv
import numpy as np

print("TITANIC DATA EXPLORATION")
print("-" * 40)

file_path = "data/titanic.csv"

rows = []

# -----------------------------
# Load CSV
# -----------------------------
import pandas as pd

file_path = "data/titanic.csv"

df = pd.read_csv(file_path)

print(df.head())


# -----------------------------
# Find column numbers
# -----------------------------
age_col = header.index("Age")
fare_col = header.index("Fare")
survived_col = header.index("Survived")

print("Age column:", age_col)
print("Fare column:", fare_col)
print("Survived column:", survived_col)


# -----------------------------
# Create age list
# -----------------------------
ages = []

for row in rows:
    if row[age_col] != "":
        ages.append(float(row[age_col]))

print("\nTotal ages:", len(ages))
print("First 10 ages:", ages[:10])


# -----------------------------
# Basic statistics
# -----------------------------
ages_np = np.array(ages)

print("\nAGE STATISTICS")
print("Mean age:", np.mean(ages_np))
print("Median age:", np.median(ages_np))
print("Youngest:", np.min(ages_np))
print("Oldest:", np.max(ages_np))


# -----------------------------
# Fare statistics
# -----------------------------
fares = []

for row in rows:
    if row[fare_col] != "":
        fares.append(float(row[fare_col]))

fares_np = np.array(fares)

print("\nFARE STATISTICS")
print("Average fare:", np.mean(fares_np))
print("Max fare:", np.max(fares_np))
print("Min fare:", np.min(fares_np))


# -----------------------------
# Survival by age group
# -----------------------------
child_total = 0
child_survived = 0

adult_total = 0
adult_survived = 0

for row in rows:

    if row[age_col] == "":
        continue

    age = float(row[age_col])
    survived = int(row[survived_col])

    if age < 15:
        child_total += 1
        child_survived += survived

    else:
        adult_total += 1
        adult_survived += survived


print("\nSURVIVAL BY AGE GROUP")

child_rate = child_survived / child_total * 100
adult_rate = adult_survived / adult_total * 100

print("Children survival rate:", round(child_rate, 2), "%")
print("Adult survival rate:", round(adult_rate, 2), "%")


# -----------------------------
# Age vs survival correlation
# -----------------------------
ages_list = []
survived_list = []

for row in rows:
    if row[age_col] != "":
        ages_list.append(float(row[age_col]))
        survived_list.append(int(row[survived_col]))

ages_np = np.array(ages_list)
survived_np = np.array(survived_list)

corr = np.corrcoef(ages_np, survived_np)[0,1]

print("\nAge vs Survival correlation:", round(corr, 3))
import pandas as pd
import numpy as np

# ── 1. Generate random DataFrame ──────────────────────────────────────────────
np.random.seed(42)
n = 200

raw_data = {
    "employee_id": range(1001, 1001 + n),
    "name": [f"Employee_{i}" for i in range(1, n + 1)],
    "department": np.random.choice(["Engineering", "Marketing", "Sales", "HR", "Finance"], n),
    "age": np.random.randint(22, 60, n),
    "salary": np.random.randint(30_000, 120_000, n).astype(float),
    "years_experience": np.random.randint(0, 35, n),
    "performance_score": np.round(np.random.uniform(1.0, 5.0, n), 2),
    "is_remote": np.random.choice([True, False], n),
}

# Inject some missing values
raw_data["salary"][np.random.choice(n, 10, replace=False)] = np.nan
raw_data["performance_score"][np.random.choice(n, 8, replace=False)] = np.nan

df = pd.DataFrame(raw_data)

print("=" * 60)
print("RAW DATA — first 5 rows")
print("=" * 60)
print(df.head())
print(f"\nShape : {df.shape}")
print(f"Missing values:\n{df.isnull().sum()}\n")

# ── 2. Handle missing values ──────────────────────────────────────────────────
df["salary"] = df["salary"].fillna(df["salary"].median())
df["performance_score"] = df["performance_score"].fillna(df["performance_score"].mean())

print("=" * 60)
print("AFTER FILLING MISSING VALUES")
print("=" * 60)
print(f"Remaining nulls:\n{df.isnull().sum()}\n")

# ── 3. Derived columns ────────────────────────────────────────────────────────
df["salary_per_year_exp"] = (df["salary"] / (df["years_experience"] + 1)).round(2)

df["seniority"] = pd.cut(
    df["years_experience"],
    bins=[-1, 2, 7, 15, 100],
    labels=["Junior", "Mid", "Senior", "Principal"],
)

df["performance_tier"] = pd.cut(
    df["performance_score"],
    bins=[0, 2.5, 3.5, 4.5, 5.0],
    labels=["Low", "Average", "Good", "Excellent"],
)

print("=" * 60)
print("DERIVED COLUMNS — sample")
print("=" * 60)
print(df[["name", "years_experience", "seniority", "performance_score", "performance_tier"]].head(10))

# ── 4. Filtering ──────────────────────────────────────────────────────────────
high_performers = df[(df["performance_score"] >= 4.0) & (df["salary"] > 80_000)]

print(f"\nHigh performers (score >= 4 & salary > 80k): {len(high_performers)} employees")

# ── 5. Group-by aggregations ──────────────────────────────────────────────────
dept_summary = (
    df.groupby("department")
    .agg(
        headcount=("employee_id", "count"),
        avg_salary=("salary", "mean"),
        avg_score=("performance_score", "mean"),
        avg_age=("age", "mean"),
        remote_pct=("is_remote", "mean"),
    )
    .round(2)
    .sort_values("avg_salary", ascending=False)
)

print("\n" + "=" * 60)
print("DEPARTMENT SUMMARY")
print("=" * 60)
print(dept_summary)

# ── 6. Sorting & ranking ──────────────────────────────────────────────────────
df["salary_rank"] = df["salary"].rank(ascending=False, method="min").astype(int)

top10 = df.nsmallest(10, "salary_rank")[["name", "department", "salary", "salary_rank"]]

print("\n" + "=" * 60)
print("TOP 10 EARNERS")
print("=" * 60)
print(top10.to_string(index=False))

# ── 7. Pivot table ────────────────────────────────────────────────────────────
pivot = df.pivot_table(
    values="salary",
    index="department",
    columns="seniority",
    aggfunc="mean",
    observed=False,
).round(0)

print("\n" + "=" * 60)
print("AVG SALARY BY DEPARTMENT × SENIORITY")
print("=" * 60)
print(pivot)

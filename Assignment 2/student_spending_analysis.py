import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from openpyxl.styles import Font, Border, Side, PatternFill

# ---------- settings ----------
CSV_FILE = "student_spending.csv"
OUTPUT_FOLDER = "output"
CHART_FOLDER = "charts"
EXCEL_FILE = os.path.join(OUTPUT_FOLDER, "student_spending_report.xlsx")

INCOME = "monthly_income"
GENDER = "gender"
AGE = "age"
RENT = "housing"
ENTERTAINMENT = "entertainment"

SPENDING_COLS = ["tuition", "housing", "food", "transportation", "books_supplies",
                 "entertainment", "personal_care", "technology", "health_wellness",
                 "miscellaneous"]
OUTLIER_COLS = ["food", "transportation", "entertainment", "technology",
                "tuition", "housing", "Total_Spending"]
SHOW_COLS = ["Student_ID", AGE, GENDER, INCOME, "Total_Spending",
             "Savings", "Spending_Category", "Risk_Level", "Budget_Status"]


# ---------- 1. load and check ----------
def load_data(path):
    try:
        df = pd.read_csv(path)
        print(f"Loaded '{path}' -> {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        print(f"ERROR: file '{path}' not found. Put it next to this script.")
    except Exception as e:
        print(f"ERROR while reading file: {e}")
    return None


def check_columns(df, needed):
    # keep only the columns that exist, warn about the missing ones
    missing = [c for c in needed if c not in df.columns]
    if missing:
        print(f"WARNING: these columns were not found and will be skipped: {missing}")
    return [c for c in needed if c in df.columns]


# ---------- 2. cleaning ----------
def clean_data(df):
    print("\n--- DATA CLEANING ---")
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])

    missing = df.isnull().sum()
    print("Missing values per column:")
    print(missing[missing > 0] if missing.sum() > 0 else "  None")

    # numbers -> median, text -> mode
    for col in df.columns:
        if df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])

    print(f"Duplicate records found: {df.duplicated().sum()}")
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Rows after removing duplicates: {len(df)}")

    # dataset has no id column, so make one
    if "Student_ID" not in df.columns:
        df.insert(0, "Student_ID", range(1, len(df) + 1))
    return df


# ---------- 3. new columns ----------
def transform_data(df, spend_cols):
    print("\n--- DATA TRANSFORMATION ---")
    df["Total_Spending"] = df[spend_cols].sum(axis=1)
    df["Savings"] = df[INCOME] - df["Total_Spending"]
    df["Savings_Status"] = np.select([df["Savings"] > 0, df["Savings"] < 0],
                                     ["Positive Savings", "Negative Savings"],
                                     default="No Savings")
    print("Added: Total_Spending, Savings, Savings_Status")
    return df


def classify_spending(df):
    df["Spending_Category"] = pd.qcut(df["Total_Spending"], q=3,
                                      labels=["Low Spender", "Medium Spender", "High Spender"],
                                      duplicates="drop")
    income = df[INCOME].replace(0, np.nan)
    ratio = (df["Savings"] / income).fillna(-1)
    df["Risk_Level"] = np.select([ratio >= 0.20, ratio >= 0],
                                 ["Low Risk", "Medium Risk"],
                                 default="High Risk")
    print("Added: Spending_Category, Risk_Level")
    return df


# ---------- 4. analysis ----------
def gender_analysis(df):
    return df.groupby(GENDER)[["Total_Spending", "Savings"]].mean().round(2).reset_index()


def age_analysis(df):
    df["Age_Group"] = pd.cut(df[AGE], bins=[0, 18, 21, 24, 100],
                             labels=["Under 18", "18-21", "22-24", "25+"])
    return (df.groupby("Age_Group", observed=True)[["Total_Spending", "Savings"]]
            .mean().round(2).reset_index())


def overspenders(df):
    return df[df["Total_Spending"] > df[INCOME]]


def category_contribution(df, spend_cols):
    totals = df[spend_cols].sum()
    return (totals / totals.sum() * 100).round(2).sort_values(ascending=False)


def correlations(df):
    c1 = np.corrcoef(df[INCOME], df["Total_Spending"])[0, 1]
    c2 = np.corrcoef(df[INCOME], df["Savings"])[0, 1]
    return round(c1, 3), round(c2, 3)


# ---------- 5. outliers (IQR) ----------
def detect_outliers(df, cols):
    ids = set()
    info = {}
    for col in cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (df[col] < low) | (df[col] > high)
        info[col] = {"lower": round(low, 2), "upper": round(high, 2), "count": int(mask.sum())}
        ids.update(df.loc[mask, "Student_ID"])
    return info, df[df["Student_ID"].isin(ids)]


# ---------- 6 and 7. recommendation + budget score ----------
def make_recommendation(row):
    tips = []
    if row[INCOME] > 0 and row[ENTERTAINMENT] > 0.15 * row[INCOME]:
        tips.append("Reduce entertainment expenses")
    if row[INCOME] > 0 and row[RENT] > 0.50 * row[INCOME]:
        tips.append("Review rent expenses (more than 50% of income)")
    if row["Savings"] < 0:
        tips.append("Reduce non-essential expenses")
    return "; ".join(tips) if tips else "Spending is well balanced. Keep it up!"


def budget_score(row):
    income = row[INCOME]
    if income <= 0:
        return 0
    score = 100
    ratio = row["Savings"] / income
    if ratio < 0:
        score -= 40
    elif ratio < 0.10:
        score -= 20
    elif ratio < 0.20:
        score -= 10
    if row[RENT] > 0.50 * income:
        score -= 25
    if row[ENTERTAINMENT] > 0.15 * income:
        score -= 15
    if row["Total_Spending"] > income:
        score -= 20
    return max(score, 0)


def add_budget_columns(df):
    df["Recommendation"] = df.apply(make_recommendation, axis=1)
    df["Budget_Health_Score"] = df.apply(budget_score, axis=1)
    df["Budget_Status"] = pd.cut(df["Budget_Health_Score"], bins=[-1, 39, 59, 79, 100],
                                 labels=["Poor", "Average", "Good", "Excellent"])
    return df


# ---------- 8. charts ----------
def save_chart(name):
    plt.savefig(os.path.join(CHART_FOLDER, name), bbox_inches="tight")
    plt.close()


def create_charts(df, gender_df, age_df):
    plt.figure(figsize=(8, 5))
    plt.scatter(df[INCOME], df["Total_Spending"], alpha=0.5, color="teal")
    plt.title("Monthly Income vs Total Spending")
    plt.xlabel("Monthly Income")
    plt.ylabel("Total Spending")
    save_chart("income_vs_spending.png")

    plt.figure(figsize=(8, 5))
    plt.plot(age_df["Age_Group"].astype(str), age_df["Total_Spending"], marker="o", color="purple")
    plt.title("Average Spending by Age Group")
    plt.xlabel("Age Group")
    plt.ylabel("Average Total Spending")
    plt.grid(True)
    save_chart("age_wise_spending.png")

    plt.figure(figsize=(8, 5))
    plt.bar(gender_df[GENDER].astype(str), gender_df["Total_Spending"],
            color=["#4c72b0", "#dd8452", "#55a868"][:len(gender_df)])
    plt.title("Average Spending by Gender")
    plt.xlabel("Gender")
    plt.ylabel("Average Total Spending")
    save_chart("gender_wise_spending.png")

    risk = df["Risk_Level"].value_counts().reindex(["Low Risk", "Medium Risk", "High Risk"]).fillna(0)
    plt.figure(figsize=(8, 5))
    plt.bar(risk.index, risk.values, color=["green", "orange", "red"])
    plt.title("Financial Risk Level Distribution")
    plt.xlabel("Risk Level")
    plt.ylabel("Number of Students")
    save_chart("risk_distribution.png")

    print(f"4 charts saved in '{CHART_FOLDER}' folder")


# ---------- 9. excel report ----------
def format_sheet(ws, savings_col=None, risk_col=None):
    side = Side(style="thin")
    border = Border(left=side, right=side, top=side, bottom=side)
    pink = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
    red = PatternFill(start_color="FF9999", end_color="FF9999", fill_type="solid")

    for cell in ws[1]:
        cell.font = Font(bold=True)

    for row in ws.iter_rows():
        for cell in row:
            cell.border = border

    for row in ws.iter_rows(min_row=2):
        if savings_col is not None:
            value = row[savings_col].value
            if isinstance(value, (int, float)) and value < 0:
                row[savings_col].fill = pink
        if risk_col is not None and row[risk_col].value == "High Risk":
            row[risk_col].fill = red

    for col in ws.columns:
        longest = max(len(str(c.value)) if c.value is not None else 0 for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(longest + 2, 50)


def create_excel_report(df, gender_df, age_df):
    risk_df = df.groupby("Risk_Level").agg(
        Students=("Student_ID", "count"),
        Avg_Spending=("Total_Spending", "mean"),
        Avg_Savings=("Savings", "mean"),
    ).round(2).reset_index()

    rec_df = df[["Student_ID", "Total_Spending", "Savings", "Risk_Level",
                 "Budget_Health_Score", "Budget_Status", "Recommendation"]]

    sheets = {"Cleaned Data": df, "Gender Analysis": gender_df, "Age Analysis": age_df,
              "Risk Analysis": risk_df, "Budget Recommendations": rec_df}

    try:
        with pd.ExcelWriter(EXCEL_FILE, engine="openpyxl") as writer:
            for name, data in sheets.items():
                data.to_excel(writer, sheet_name=name, index=False)

        wb = load_workbook(EXCEL_FILE)
        for name in sheets:
            ws = wb[name]
            headers = [c.value for c in ws[1]]
            if "Savings" in headers:
                format_sheet(ws, headers.index("Savings"), headers.index("Risk_Level"))
            else:
                format_sheet(ws)
        wb.save(EXCEL_FILE)
        print(f"Excel report saved: {EXCEL_FILE}")
    except PermissionError:
        print("ERROR: Close the Excel file first, then run again.")
    except Exception as e:
        print(f"ERROR while creating Excel report: {e}")


# ---------- 10. menu ----------
def search_by_id(df):
    try:
        sid = int(input("Enter Student ID: "))
    except ValueError:
        print("Invalid input. Please enter a number.")
        return
    result = df[df["Student_ID"] == sid]
    if result.empty:
        print("No student found with that ID.")
    else:
        print("\n", result.iloc[0].to_string())


def filter_students(df, column, hint, prompt, not_found):
    print(hint)
    value = input(prompt).strip().lower()
    result = df[df[column].astype(str).str.lower() == value]
    if result.empty:
        print(not_found)
    else:
        print(f"\n{len(result)} students found")
        print(result[SHOW_COLS].head(20).to_string(index=False))


def dashboard(df, spend_cols, gender_df, age_df, outlier_info, abnormal):
    print("\n" + "=" * 55)
    print("            STUDENT SPENDING DASHBOARD")
    print("=" * 55)
    print(f"Total students          : {len(df)}")
    print(f"Average income          : {df[INCOME].mean():.2f}")
    print(f"Average total spending  : {df['Total_Spending'].mean():.2f}")
    print(f"Average savings         : {df['Savings'].mean():.2f}")
    print(f"Students spending > income : {len(overspenders(df))}")

    print("\nSavings status:")
    print(df["Savings_Status"].value_counts().to_string())
    print("\nRisk levels:")
    print(df["Risk_Level"].value_counts().to_string())
    print("\nBudget status:")
    print(df["Budget_Status"].value_counts().to_string())

    print("\nGender-wise average spending:")
    print(gender_df.to_string(index=False))
    print("\nAge-group average spending:")
    print(age_df.to_string(index=False))

    print("\nCategory contribution (%):")
    print(category_contribution(df, spend_cols).to_string())

    c1, c2 = correlations(df)
    print(f"\nCorrelation (income vs spending): {c1}")
    print(f"Correlation (income vs savings) : {c2}")

    cols = ["Student_ID", AGE, GENDER, INCOME, "Total_Spending"]
    print("\nTop 5 highest spenders:")
    print(df.nlargest(5, "Total_Spending")[cols].to_string(index=False))
    print("\nTop 5 lowest spenders:")
    print(df.nsmallest(5, "Total_Spending")[cols].to_string(index=False))

    print("\nOutliers (IQR method):")
    for col, d in outlier_info.items():
        print(f"  {col:<16} count={d['count']:<4} range=({d['lower']}, {d['upper']})")
    print(f"Students with abnormal spending: {len(abnormal)}")
    print("=" * 55)


def menu(df, spend_cols, gender_df, age_df, outlier_info, abnormal):
    while True:
        print("\n========== MENU ==========")
        print("1. Search student by ID")
        print("2. Filter by gender")
        print("3. Filter by spending category")
        print("4. Filter by financial risk level")
        print("5. Show students with abnormal spending")
        print("6. Show dashboard summary")
        print("7. Exit")
        choice = input("Enter your choice (1-7): ").strip()

        try:
            if choice == "1":
                search_by_id(df)
            elif choice == "2":
                filter_students(df, GENDER, "Available: " + str(df[GENDER].unique().tolist()),
                                "Enter gender: ", "No students found.")
            elif choice == "3":
                filter_students(df, "Spending_Category",
                                "Options: Low Spender, Medium Spender, High Spender",
                                "Enter category: ", "No students found (check the spelling).")
            elif choice == "4":
                filter_students(df, "Risk_Level",
                                "Options: Low Risk, Medium Risk, High Risk",
                                "Enter risk level: ", "No students found (check the spelling).")
            elif choice == "5":
                print(f"\n{len(abnormal)} students with abnormal spending (showing first 20):")
                print(abnormal[SHOW_COLS].head(20).to_string(index=False))
            elif choice == "6":
                dashboard(df, spend_cols, gender_df, age_df, outlier_info, abnormal)
            elif choice == "7":
                print("Goodbye!")
                break
            else:
                print("Invalid choice. Please enter a number from 1 to 7.")
        except Exception as e:
            print(f"Something went wrong: {e}")


# ---------- main ----------
def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(CHART_FOLDER, exist_ok=True)

    df = load_data(CSV_FILE)
    if df is None:
        return

    spend_cols = check_columns(df, SPENDING_COLS)
    required = check_columns(df, [INCOME, GENDER, AGE])
    if not spend_cols or len(required) < 3:
        print("Required columns are missing. Please fix the column names at the top of the file.")
        return

    df = clean_data(df)
    df = transform_data(df, spend_cols)
    df = classify_spending(df)
    df = add_budget_columns(df)

    gender_df = gender_analysis(df)
    age_df = age_analysis(df)

    outlier_info, abnormal = detect_outliers(df, check_columns(df, OUTLIER_COLS))

    create_charts(df, gender_df, age_df)
    create_excel_report(df, gender_df, age_df)

    menu(df, spend_cols, gender_df, age_df, outlier_info, abnormal)


if __name__ == "__main__":
    main()

"""
Step 1: Look at the raw Kaggle dengue file before doing anything else.

Run:  python src/01_inspect_data.py
It only PRINTS information. It does not change any file.
"""
import pandas as pd
import config as C

df = pd.read_csv(C.DENGUE_CSV)

print("=== Shape (rows, columns) ===")
print(df.shape)

print("\n=== Column names ===")
print(list(df.columns))

print("\n=== First 5 rows ===")
print(df.head())

print("\n=== Data types ===")
print(df.dtypes)

print("\n=== Missing values per column ===")
print(df.isna().sum())

# The rest needs the column names in config.py to be correct
if C.COL_DIVISION in df.columns:
    print("\n=== Division names (check the spelling of Chattogram) ===")
    print(df[C.COL_DIVISION].value_counts())

if C.COL_DATE in df.columns:
    dates = pd.to_datetime(df[C.COL_DATE], format=C.DATE_FORMAT, errors="coerce")
    print("\n=== Date range ===")
    print("From:", dates.min().date(), " To:", dates.max().date())
    print("Dates that could not be read:", dates.isna().sum())

if {C.COL_DIVISION, C.COL_CASES} <= set(df.columns):
    ctg = df[df[C.COL_DIVISION] == C.DIVISION_NAME]
    print(f"\n=== {C.DIVISION_NAME} only ===")
    print("Rows:", len(ctg))
    print("Total cases:", ctg[C.COL_CASES].sum())
    print("Days with zero cases:", (ctg[C.COL_CASES] == 0).sum())
    print(ctg[C.COL_CASES].describe())
else:
    print("\n>>> Column names in config.py do not match the file. "
          "Copy the real names from the list above into config.py.")

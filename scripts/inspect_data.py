import pandas as pd, glob
for f in sorted(glob.glob("data/raw/**/*.csv", recursive=True)):
    df = pd.read_csv(f)
    print(f"\n== {f}: {len(df)} rows")
    print(df.columns.tolist())
    text = "text" if "text" in df.columns else df.columns[0]
    print("unique texts:", df[text].nunique())
    print(df[text].sample(5, random_state=0).tolist())
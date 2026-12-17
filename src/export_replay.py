from pathlib import Path
from features import build_dataset, clean_and_featurize

ROOT = Path(__file__).resolve().parent.parent

df = clean_and_featurize(build_dataset())
out = df.loc["2025-08-24":]  # 7 days of context before the first out-of-sample forecast
(ROOT / "deploy_data").mkdir(exist_ok=True)
out.to_csv(ROOT / "deploy_data" / "replay.csv")
print(out.shape, out.index.min(), out.index.max())
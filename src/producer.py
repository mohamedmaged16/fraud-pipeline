import os, sys, time
import pandas as pd

SRC = "data/raw/fraudTest.csv"
TMP, OUT = "data/stream_tmp", "data/stream_in"

chunk = int(sys.argv[1]) if len(sys.argv) > 1 else 50
pause = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
n_chunks = int(sys.argv[3]) if len(sys.argv) > 3 else 60

os.makedirs(TMP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

# عينة للعرض: 5% احتيال (في الداتا الأصلية أقل من 1%) عشان الإنذارات تبان
df = pd.read_csv(SRC)
total = chunk * n_chunks
n_fraud = int(total * 0.05)
fraud = df[df.is_fraud == 1].sample(n=n_fraud, random_state=1)
normal = df[df.is_fraud == 0].sample(n=total - n_fraud, random_state=1)
stream_df = pd.concat([fraud, normal]).sample(frac=1, random_state=1).reset_index(drop=True)

run_id = int(time.time())
for i in range(n_chunks):
    part = stream_df.iloc[i * chunk:(i + 1) * chunk]
    name = f"chunk_{run_id}_{i:05d}.csv"
    part.to_csv(f"{TMP}/{name}", index=False, header=False)
    os.replace(f"{TMP}/{name}", f"{OUT}/{name}")   # نقل ذري عشان Spark ماياخدش ملف نص مكتوب
    print(f"sent {name} ({len(part)} rows)", flush=True)
    time.sleep(pause)
print("producer done")

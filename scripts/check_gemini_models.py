import os
import re
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
env_path = ROOT / ".env"
load_dotenv(env_path)

api_key = os.getenv("GEMINI_API_KEY", "").strip()
if not api_key or api_key == "DAN_KEY_CUA_BAN_VAO_DAY":
    raise SystemExit("Chua co GEMINI_API_KEY hop le trong .env!")

client = genai.Client(api_key=api_key)

# Sap xep theo thu tu uu tien cho luan van StudyMate
CANDIDATES = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
]

working = []
print(f"{'Model ID':<26} | Trang thai")
print("-" * 65)

for m in CANDIDATES:
    try:
        resp = client.models.generate_content(
            model=m,
            contents="Reply with one word: OK",
            config=types.GenerateContentConfig(max_output_tokens=5, temperature=0),
        )
        ans = (resp.text or "").strip().replace("\n", " ")
        print(f"{m:<26} | [CHAY DUOC] -> {ans}")
        working.append(m)
    except Exception as e:
        msg = str(e)
        if "limit: 0" in msg:
            status = "[KHONG CO FREE TIER - limit: 0]"
        elif "429" in msg:
            status = "[TAM HET QUOTA PHUT/NGAY - 429]"
        elif "404" in msg:
            status = "[KHONG KHA DUNG - 404]"
        else:
            status = f"[LOI] {msg[:60]}"
        print(f"{m:<26} | {status}")

print("-" * 65)
if working:
    best = working[0]
    print(f"=> Model manh nhat dang chay duoc: {best}")
    env_text = env_path.read_text(encoding="utf-8-sig")
    if re.search(r"^GEMINI_MODEL=.*$", env_text, flags=re.MULTILINE):
        env_text = re.sub(r"^GEMINI_MODEL=.*$", f"GEMINI_MODEL={best}", env_text, flags=re.MULTILINE)
    else:
        env_text = env_text.rstrip() + f"\nGEMINI_MODEL={best}\n"
    env_path.write_text(env_text, encoding="utf-8")
    print(f"=> Da tu dong cap nhat GEMINI_MODEL={best} vao file .env!")
else:
    print("Khong co model nao trong danh sach co quota Free kha dung ngay luc nay.")
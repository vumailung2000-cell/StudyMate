import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(r"D:\LVTN_ThS\StudyMate")
load_dotenv(ROOT / ".env")
api_key = os.getenv("GEMINI_API_KEY", "").strip()
print("GEMINI_MODEL hien tai trong .env:", os.getenv("GEMINI_MODEL"))

client = genai.Client(api_key=api_key)

available = []
for m in client.models.list():
    actions = getattr(m, "supported_actions", None) or []
    name = (m.name or "").replace("models/", "")
    if "generateContent" in actions and any(k in name.lower() for k in ["flash", "lite", "gemini", "gemma"]):
        if not any(bad in name.lower() for bad in ["embedding", "imagen", "veo", "tts", "audio", "robotics", "computer-use", "live"]):
            available.append(name)

def priority(name):
    n = name.lower()
    if "lite" in n and "preview" not in n: return 0
    if "lite" in n: return 1
    if "flash" in n and "preview" not in n and "pro" not in n: return 2
    if "flash" in n: return 3
    if "gemma" in n: return 4
    return 5

candidates = sorted(set(available), key=priority)
print(f"Tim thay {len(candidates)} model ung vien. Dang kiem tra han muc Free Tier...\n")

working = []
for name in candidates[:12]:
    try:
        resp = client.models.generate_content(
            model=name,
            contents='Tra ve JSON: {"ok": true}',
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                max_output_tokens=30,
            ),
        )
        print(f"  [OK - DUNG DUOC] {name} -> {(resp.text or '').strip()[:40]}")
        working.append(name)
        break
    except Exception as e:
        msg = str(e)
        if "limit: 0" in msg:
            status = "Free Tier limit = 0"
        elif "429" in msg:
            status = "429 Vuot gioi han tam thoi"
        elif "json" in msg.lower() or "mime" in msg.lower():
            status = "Khong ho tro ep JSON"
        else:
            status = msg.replace("\n", " ")[:100]
        print(f"  [BO QUA] {name} -> {status}")

if working:
    best = working[0]
    env_path = ROOT / ".env"
    lines = env_path.read_text(encoding="utf-8-sig").splitlines()
    new_lines = [l for l in lines if not l.strip().startswith("GEMINI_MODEL=")]
    new_lines.append(f"GEMINI_MODEL={best}")
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    print(f"\n==> DA TU DONG CAP NHAT .env SANG: GEMINI_MODEL={best}")
else:
    print("\n==> KHONG CO MODEL NAO CON HAN MUC FREE TIER TREN KEY NAY.")
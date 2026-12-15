
from pathlib import Path
import csv
import unicodedata

from opencc import OpenCC
from rapidfuzz.distance import Levenshtein


# ==========================================
# 1. DUONG DAN
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results"

REFERENCE_FILE = RESULT_DIR / "reference_powerbi.txt"

MODEL_FILES = {
    "Paraformer": RESULT_DIR / "paraformer_full_traditional.txt",
    "SenseVoice": RESULT_DIR / "sensevoice_traditional.txt",
    "Breeze ASR 25": RESULT_DIR / "breeze_asr25_raw.txt",
}

CSV_FILE = RESULT_DIR / "asr_cer_comparison.csv"
REPORT_FILE = RESULT_DIR / "asr_cer_comparison.txt"


# ==========================================
# 2. KIEM TRA FILE
# ==========================================

required_files = [REFERENCE_FILE] + list(MODEL_FILES.values())

missing_files = [
    str(path)
    for path in required_files
    if not path.exists()
]

if missing_files:
    print("THIEU FILE:")
    for path in missing_files:
        print("-", path)

    raise SystemExit(
        "\nHay kiem tra cac file truoc khi danh gia."
    )


# ==========================================
# 3. CHUAN HOA VAN BAN
# ==========================================

converter = OpenCC("s2twp")


def normalize_text(text):
    """
    Chuyen ve tieng Trung phon the Dai Loan,
    xoa khoang trang va dau cau,
    giu lai chu Trung, chu Anh va chu so.
    """

    text = converter.convert(text)

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    characters = []

    for char in text:
        if char.isspace():
            continue

        category = unicodedata.category(char)

        if category.startswith("P"):
            continue

        characters.append(char)

    return "".join(characters)


# ==========================================
# 4. DOC BAN CHUAN
# ==========================================

reference_raw = REFERENCE_FILE.read_text(
    encoding="utf-8-sig"
)

reference = normalize_text(reference_raw)

if not reference:
    raise SystemExit(
        "Ban chuan dang rong. Hay kiem tra reference_powerbi.txt."
    )

print("\nSo ky tu trong ban chuan:", len(reference))


# ==========================================
# 5. TINH CER
# ==========================================

results = []

for model_name, file_path in MODEL_FILES.items():

    hypothesis_raw = file_path.read_text(
        encoding="utf-8-sig"
    )

    hypothesis = normalize_text(hypothesis_raw)

    if len(hypothesis) < len(reference) * 0.5:
        raise ValueError(
           f"{model_name}: Ket qua qua ngan, "
           "co the mo hinh da loi hoac file ket qua cu."
    )

    if not hypothesis:
        print(
            f"\nCanh bao: {model_name} co van ban rong."
        )
        continue

    # Khoang cach Levenshtein
    edit_distance = Levenshtein.distance(
        reference,
        hypothesis
    )

    # Phan tich loi
    operations = Levenshtein.editops(
        reference,
        hypothesis
    )

    substitutions = sum(
        op.tag == "replace"
        for op in operations
    )

    deletions = sum(
        op.tag == "delete"
        for op in operations
    )

    insertions = sum(
        op.tag == "insert"
        for op in operations
    )

    # CER
    cer = edit_distance / len(reference)

    results.append({
        "Model": model_name,
        "ReferenceCharacters": len(reference),
        "HypothesisCharacters": len(hypothesis),
        "Substitutions": substitutions,
        "Deletions": deletions,
        "Insertions": insertions,
        "EditDistance": edit_distance,
        "CER": cer,
        "CER_Percent": cer * 100,
    })


# ==========================================
# 6. SAP XEP KET QUA
# ==========================================

results.sort(
    key=lambda item: item["CER"]
)


# ==========================================
# 7. IN BANG KET QUA
# ==========================================

print("\n==========================================")
print("          ASR CER COMPARISON")
print("==========================================")

for index, item in enumerate(results, start=1):

    print(f"\nHang {index}: {item['Model']}")

    print(
        "CER:",
        f"{item['CER_Percent']:.2f}%"
    )

    print(
        "Edit distance:",
        item["EditDistance"]
    )

    print(
        "Substitutions:",
        item["Substitutions"]
    )

    print(
        "Deletions:",
        item["Deletions"]
    )

    print(
        "Insertions:",
        item["Insertions"]
    )

    print(
        "Reference characters:",
        item["ReferenceCharacters"]
    )

    print(
        "Hypothesis characters:",
        item["HypothesisCharacters"]
    )


# ==========================================
# 8. LUU CSV
# ==========================================

if results:

    with CSV_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)


# ==========================================
# 9. LUU BAO CAO TXT
# ==========================================

lines = [
    "ASR CER COMPARISON",
    "==================",
    "",
    f"Reference file: {REFERENCE_FILE.name}",
    f"Reference characters: {len(reference)}",
    "",
]

for item in results:

    lines.extend([
        f"Model: {item['Model']}",
        f"CER: {item['CER_Percent']:.2f}%",
        f"Edit distance: {item['EditDistance']}",
        f"Substitutions: {item['Substitutions']}",
        f"Deletions: {item['Deletions']}",
        f"Insertions: {item['Insertions']}",
        "",
    ])

REPORT_FILE.write_text(
    "\n".join(lines),
    encoding="utf-8"
)


# ==========================================
# 10. HOAN THANH
# ==========================================

print("\n==========================================")

print("Da luu bang CSV:")
print(CSV_FILE)

print("\nDa luu bao cao:")
print(REPORT_FILE)

if results:
    print("\nMo hinh co CER thap nhat:")
    print(results[0]["Model"])
    print(f"CER: {results[0]['CER_Percent']:.2f}%")

print("\nDanh gia hoan tat.")

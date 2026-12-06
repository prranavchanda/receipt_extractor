import json
import os
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocess import preprocess_receipt, get_pdf_page_count
from src.ocr_engine import run_ocr
from src.extractor import extract_with_regex, extract_with_llm

def evaluate_pipeline(api_key: str = ""):
    gt_path = os.path.join(os.path.dirname(__file__), "ground_truth.json")
    samples_dir = os.path.join(os.path.dirname(__file__), "test_samples")

    with open(gt_path, "r") as f:
        dataset = json.load(f)

    metrics = {
        "regex": {"vendor": 0, "date": 0, "total": 0, "latency": []},
        "llm": {"vendor": 0, "date": 0, "total": 0, "latency": []},
    }
    valid_count = 0

    for entry in dataset:
        file_path = os.path.join(samples_dir, entry["filename"])
        if not os.path.exists(file_path):
            print(f"Skipping {entry['filename']} (not found in evaluation/test_samples/)")
            continue

        valid_count += 1
        with open(file_path, "rb") as f:
            file_bytes = f.read()

        is_pdf = entry["filename"].lower().endswith(".pdf")
        pages = get_pdf_page_count(file_bytes) if is_pdf else 1
        all_items = []
        y_offset = 0

        for p in range(pages):
            orig, cleaned = preprocess_receipt(file_bytes, entry["filename"], page_num=p)
            items, _ = run_ocr(orig, cleaned)
            for item in items:
                item["y_position"] += y_offset
            all_items.extend(items)
            y_offset += orig.shape[0]

        t0 = time.time()
        res_regex = extract_with_regex(all_items)
        metrics["regex"]["latency"].append(time.time() - t0)

        if entry["vendor_name"].lower() in res_regex.vendor_name.lower():
            metrics["regex"]["vendor"] += 1
        if res_regex.date and entry["date"] in res_regex.date:
            metrics["regex"]["date"] += 1
        if res_regex.total_amount and abs(res_regex.total_amount - entry["total_amount"]) <= 1.0:
            metrics["regex"]["total"] += 1

        if api_key:
            t0 = time.time()
            res_llm = extract_with_llm(all_items, api_key)
            metrics["llm"]["latency"].append(time.time() - t0)

            if entry["vendor_name"].lower() in res_llm.vendor_name.lower():
                metrics["llm"]["vendor"] += 1
            if res_llm.date and entry["date"] in res_llm.date:
                metrics["llm"]["date"] += 1
            if res_llm.total_amount and abs(res_llm.total_amount - entry["total_amount"]) <= 1.0:
                metrics["llm"]["total"] += 1

    if valid_count == 0:
        print("\nAdd 5-10 receipt images/PDFs to evaluation/test_samples/ and update evaluation/ground_truth.json to run!")
        return

    print(f"\nBenchmark Results across {valid_count} Invoices/Receipts:")
    print("-" * 60)
    for mode_name, m in metrics.items():
        if mode_name == "llm" and not api_key:
            continue
        avg_lat = sum(m["latency"]) / len(m["latency"])
        print(
            f"{mode_name.upper():<8} | Vendor Acc: {m['vendor']/valid_count:.0%} | "
            f"Date Acc: {m['date']/valid_count:.0%} | Total Acc: {m['total']/valid_count:.0%} | "
            f"Avg Parse Time: {avg_lat:.2f}s"
        )

if __name__ == "__main__":
    key = os.getenv("GEMINI_API_KEY", "")
    evaluate_pipeline(api_key=key)

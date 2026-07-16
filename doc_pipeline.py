import os
import sys
import json
import base64
import re
from typing import Optional, Literal, List
from pathlib import Path

from pydantic import BaseModel, field_validator, ValidationError

_groq_client = None
def _get_groq_client():
    global _groq_client
    if _groq_client is None:
        try:
            from groq import Groq
        except ImportError:
            raise ImportError(
                "groq is not installed. Run: pip install groq"
            )
        api_key = "YOUR_GROQ_API_KEY"
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY environment variable is not set. "
                "Get one at https://console.groq.com/keys"
            )
        _groq_client = Groq(api_key=api_key)
    return _groq_client


# ================================================================
# CONFIGURATION
# ================================================================

MODEL_NAME = "meta-llama/llama-4-scout-17b-16e-instruct"
MAX_COMPLETION_TOKENS = 2048

DocType = Literal["invoice", "receipt", "unknown"]


# ===============================================================================
# PYDANTIC SCHEMAS
# ===============================================================================

def clean_money(v):

    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        cleaned = re.sub(r"[^0-9.\-]", "", v.strip())
        if cleaned in ("", "-", "."):
            raise ValueError(f"'{v}' is not a valid number")
        return float(cleaned)
    raise ValueError(f"Cannot convert {type(v).__name__} to float: {v}")


class LineItem(BaseModel):
    description: str
    quantity: float
    unit_price: float
    line_total: float

    @field_validator("quantity", "unit_price", "line_total", mode="before")
    @classmethod
    def _clean_money_fields(cls, v):
        return clean_money(v)


class Invoice(BaseModel):
    vendor_name: str
    invoice_number: str
    invoice_date: str
    bill_to: str
    line_items: List[LineItem]
    subtotal: Optional[float] = None
    tax: Optional[float] = None
    discount: Optional[float] = None
    total: float

    @field_validator("subtotal", "tax", "discount", "total", mode="before")
    @classmethod
    def _clean_money_fields(cls, v):
        return clean_money(v)


class ReceiptLineItem(BaseModel):
    description: str
    quantity: float
    unit_price: float
    line_total: float

    @field_validator("quantity", "unit_price", "line_total", mode="before")
    @classmethod
    def _clean_money_fields(cls, v):
        return clean_money(v)


class Receipt(BaseModel):
    merchant_name: str
    receipt_date: str
    line_items: List[ReceiptLineItem]
    subtotal: Optional[float] = None
    tax: Optional[float] = None
    total: float
    payment_method: Optional[str] = None

    @field_validator("subtotal", "tax", "total", mode="before")
    @classmethod
    def _clean_money_fields(cls, v):
        return clean_money(v)


class Classification(BaseModel):
    doc_type: DocType
    reasoning: str


class ExtractionError(Exception):
    pass


class ClassificationError(Exception):
    pass


# =============================================================================
# PROMPTS
# =============================================================================

CLASSIFICATION_PROMPT = """You are a document classifier. Look at the image and determine what type of financial document it is.

Return ONLY a JSON object with exactly these fields, no other text:
{
  "doc_type": "invoice" | "receipt" | "unknown",
  "reasoning": "brief explanation of why you chose this type"
}

Rules:
- "invoice" = formal bill from a vendor to a client, usually has invoice number, line items, payment terms
- "receipt" = proof of payment, usually from retail, has payment method, simpler format
- "unknown" = if you cannot determine the document type confidently
"""

INVOICE_EXTRACTION_PROMPT = """You are extracting structured data from an invoice image.

Return ONLY a JSON object with exactly these fields, no other text before or after:
{
  "vendor_name": string,
  "invoice_number": string,
  "invoice_date": string (as written on the document, don't reformat it),
  "bill_to": string,
  "line_items": [
    {"description": string, "quantity": number, "unit_price": number, "line_total": number}
  ],
  "subtotal": number or null,
  "tax": number or null,
  "discount": number or null,
  "total": number
}

Rules:
- All money fields must be plain numbers with no currency symbols, no commas, no text (e.g. 454.08, not "$454.08").
- If a field genuinely is not present anywhere on the document (e.g. no tax line exists), use null. Do NOT invent a value, and do NOT use 0 to mean "not present" unless the document literally shows a zero.
- If a field is present but you are not confident you read it correctly, still extract your best reading rather than guessing a placeholder like "N/A" or "Unknown".
- quantity may be a unit count or hours; read it exactly as shown.
- The invoice_number may be labeled differently (Invoice #, Ref#, Invoice No.) or embedded in a sentence — find it wherever it appears.
"""

RECEIPT_EXTRACTION_PROMPT = """You are extracting structured data from a receipt image.

Return ONLY a JSON object with exactly these fields, no other text before or after:
{
  "merchant_name": string,
  "receipt_date": string (as written on the document, don't reformat it),
  "line_items": [
    {"description": string, "quantity": number, "unit_price": number, "line_total": number}
  ],
  "subtotal": number or null,
  "tax": number or null,
  "total": number,
  "payment_method": string or null
}

Rules:
- All money fields must be plain numbers with no currency symbols, no commas, no text.
- If a field is not present, use null. Do NOT invent values.
- payment_method may be labeled as "Paid by", "Payment", "Card", etc.
"""


# ===============================================================================
# IMAGE UTILITIES
# ================================================================================

def load_image_as_base64(image_path: str) -> tuple[str, str]:
    ext = image_path.lower().split(".")[-1]
    media_type_map = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
        "gif": "image/gif",
        "bmp": "image/bmp",
    }

    if ext not in media_type_map:
        raise ValueError(f"Unsupported media type '.{ext}' for file: {image_path}")

    with open(image_path, "rb") as f:
        raw_bytes = f.read()

    b64_data = base64.b64encode(raw_bytes).decode("utf-8")
    return b64_data, media_type_map[ext]


# ===============================================================================
# VLM CALLS
# ===============================================================================

def _call_vlm(image_path: str, prompt: str, response_format: Optional[dict] = None) -> str:
    client = _get_groq_client()
    b64_data, media_type = load_image_as_base64(image_path)

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{media_type};base64,{b64_data}"},
                    },
                ],
            }
        ],
        "temperature": 0,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
    }
    if response_format:
        payload["response_format"] = response_format

    response = client.chat.completions.create(**payload)
    return response.choices[0].message.content


def classify_document(image_path: str) -> Classification:
    raw = _call_vlm(
        image_path,
        CLASSIFICATION_PROMPT,
        response_format={"type": "json_object"},
    )
    try:
        data = json.loads(raw)
        return Classification(**data)
    except (json.JSONDecodeError, ValidationError) as e:
        raise ClassificationError(f"Classification failed: {e}")


def extract_raw(image_path: str, prompt: str) -> str:
    return _call_vlm(
        image_path,
        prompt,
        response_format={"type": "json_object"},
    )


# ===============================================================================
# VALIDATION & PARSING
# ===============================================================================

def parse_and_validate_invoice(raw_text: str) -> Invoice:
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as e:
        raise ExtractionError(f"Model output was not valid JSON: {e}")

    try:
        return Invoice(**data)
    except ValidationError as e:
        raise ExtractionError(f"JSON parsed, but failed schema validation:\n{e}")


def parse_and_validate_receipt(raw_text: str) -> Receipt:
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as e:
        raise ExtractionError(f"Model output was not valid JSON: {e}")

    try:
        return Receipt(**data)
    except ValidationError as e:
        raise ExtractionError(f"JSON parsed, but failed schema validation:\n{e}")


# ===============================================================================
#  EXTRACTION WITH RETRY FALLBACK
# ===============================================================================

def extract_invoice(image_path: str, max_retries: int = 1) -> Invoice:
    prompt = INVOICE_EXTRACTION_PROMPT
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            raw = extract_raw(image_path, prompt=prompt)
            return parse_and_validate_invoice(raw)
        except ExtractionError as e:
            last_error = e
            prompt = INVOICE_EXTRACTION_PROMPT + f"""

            IMPORTANT: A previous attempt to extract this exact document failed with
            this specific error:
            {str(e)[:500]}

            Look at the image again carefully and correct this specific issue.
            Double check every field against what is actually printed on the document.
            Do not guess. If a field is truly missing, use null."""

    raise ExtractionError(
        f"Extraction failed after {max_retries + 1} attempt(s) on {image_path}. "
        f"Last error: {last_error}"
    )


def extract_receipt(image_path: str, max_retries: int = 1) -> Receipt:
    prompt = RECEIPT_EXTRACTION_PROMPT
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            raw = extract_raw(image_path, prompt=prompt)
            return parse_and_validate_receipt(raw)
        except ExtractionError as e:
            last_error = e
            prompt = RECEIPT_EXTRACTION_PROMPT + f"""

            IMPORTANT: A previous attempt to extract this exact document failed with
            this specific error:
            {str(e)[:500]}

            Look at the image again carefully and correct this specific issue.
            Double check every field against what is actually printed on the document.
            Do not guess. If a field is truly missing, use null."""

    raise ExtractionError(
        f"Extraction failed after {max_retries + 1} attempt(s) on {image_path}. "
        f"Last error: {last_error}"
    )


# ===============================================================================
# MAIN PIPELINE (callable from code, no argparse needed)
# ===============================================================================

def process_document(image_path: str, max_retries: int = 1) -> dict:
    
    result = {
        "image_path": image_path,
        "classification": None,
        "extracted_data": None,
        "success": False,
        "error": None,
    }

    try:
        classification = classify_document(image_path)
        result["classification"] = classification.model_dump()
    except ClassificationError as e:
        result["error"] = str(e)
        return result

    doc_type = classification.doc_type

    if doc_type == "invoice":
        try:
            invoice = extract_invoice(image_path, max_retries=max_retries)
            result["extracted_data"] = invoice.model_dump()
            result["success"] = True
        except ExtractionError as e:
            result["error"] = str(e)

    elif doc_type == "receipt":
        try:
            receipt = extract_receipt(image_path, max_retries=max_retries)
            result["extracted_data"] = receipt.model_dump()
            result["success"] = True
        except ExtractionError as e:
            result["error"] = str(e)

    else:
        result["error"] = f"Document type '{doc_type}' is not supported for extraction."

    return result


def batch_process(image_paths: List[str], max_retries: int = 1) -> List[dict]:
    results = []
    for path in image_paths:
        print(f"\n{'='*60}")
        print(f"Processing: {path}")
        print(f"{'='*60}")
        res = process_document(path, max_retries=max_retries)
        results.append(res)
        _print_result(res)
    return results


def _print_result(res: dict):
    print(f"  Classification: {res['classification']['doc_type'] if res['classification'] else 'FAILED'}")
    if res["classification"]:
        print(f"  Reasoning:      {res['classification']['reasoning']}")
    if res["success"]:
        print(f"  Status:           SUCCESS")
        data = res["extracted_data"]
        if "vendor_name" in data:
            print(f"    Vendor:       {data['vendor_name']}")
            print(f"    Invoice #:    {data['invoice_number']}")
            print(f"    Date:         {data['invoice_date']}")
            print(f"    Total:        {data['total']}")
            print(f"    Line items:   {len(data['line_items'])}")
        elif "merchant_name" in data:
            print(f"    Merchant:     {data['merchant_name']}")
            print(f"    Date:         {data['receipt_date']}")
            print(f"    Total:        {data['total']}")
    else:
        print(f"  Status:           FAILED")
        print(f"  Error:          {res['error']}")
    print()


# ===============================================================================
# CLI ENTRY POINT (Colab-safe)
# ===============================================================================

def _is_colab_invocation() -> bool:
    
    if len(sys.argv) < 2:
        return True 
    has_f_flag = "-f" in sys.argv
    has_image_args = any(
        arg.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"))
        for arg in sys.argv
    )

    is_kernel = "kernel" in sys.argv[0].lower() or "ipykernel" in sys.argv[0].lower()

    return (has_f_flag and not has_image_args) or (is_kernel and not has_image_args)


def _print_interactive_help():
    print("╔" + "═"*66 + "╗")
    print("║" + " "*12 + "DOCUMENT INTELLIGENCE PIPELINE" + " "*26 + "║")
    print("╚" + "═"*66 + "╝")
    print("\n This script is designed to be used as a LIBRARY in notebooks.")
    print("   Import it and call functions directly:\n")
    print("   from doc_pipeline import process_document, classify_document")
    print("   result = process_document('/path/to/invoice.png')")
    print("   print(result)\n")
    print(" For CLI usage, run from terminal:")
    print("   python doc_pipeline.py invoice.png")
    print("   python doc_pipeline.py --batch *.png")
    print("   python doc_pipeline.py --classify-only receipt.png")
    print("\n For a demo without API key:")
    print("   python demo_pipeline.py")


def _run_cli():
    import argparse

    if _is_colab_invocation():
        _print_interactive_help()
        return

    parser = argparse.ArgumentParser(
        description="Document Intelligence Pipeline — classify, extract, validate."
    )
    parser.add_argument("paths", nargs="*", help="Image file paths to process")
    parser.add_argument(
        "--batch", action="store_true", help="Process all paths as a batch"
    )
    parser.add_argument(
        "--classify-only",
        action="store_true",
        help="Only classify documents, skip extraction",
    )
    parser.add_argument(
        "--retries", type=int, default=1, help="Max retry attempts on failure (default: 1)"
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None, help="Save results to JSON file"
    )

    args = parser.parse_args()

    if not args.paths:
        parser.print_help()
        return

    valid_paths = [p for p in args.paths if Path(p).exists()]
    skipped = [p for p in args.paths if not Path(p).exists()]
    for p in skipped:
        print(f" File not found, skipping: {p}")

    if not valid_paths:
        print("No valid image paths provided.")
        return

    if args.classify_only:
        for path in valid_paths:
            print(f"\n{'='*60}")
            print(f"Classifying: {path}")
            print(f"{'='*60}")
            try:
                cls = classify_document(path)
                print(f"  Type:     {cls.doc_type}")
                print(f"  Reason:   {cls.reasoning}")
            except ClassificationError as e:
                print(f"    Error: {e}")
        return

    results = batch_process(valid_paths, max_retries=args.retries)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n  Results saved to: {args.output}")


if __name__ == "__main__":
    _run_cli()






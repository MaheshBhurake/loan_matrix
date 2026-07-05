# Copyright (c) maheshbhurake2003
import os
import sys

# Get base directory
base_dir = os.path.dirname(os.path.abspath(__file__))
pdf_paths = [
    os.path.join(base_dir, 'DOC', 'Loan1 (1).pdf'),
    os.path.join(base_dir, 'LoanMatrix_Publication_Ready.pdf'),
    r'D:\loan_matrix\LoanMatrix_Publication_Ready.pdf'
]

# Find the first existing PDF path
pdf_path = None
for path in pdf_paths:
    if os.path.exists(path):
        pdf_path = path
        break

if not pdf_path:
    print("ERROR: Could not find any target PDF file.")
    print("Looked in:")
    for path in pdf_paths:
        print(f"  - {path}")
    sys.exit(1)

# Check imports
has_pypdf = False
has_pdfplumber = False

try:
    from PyPDF2 import PdfReader
    has_pypdf = True
except ImportError:
    try:
        import pdfplumber
        has_pdfplumber = True
    except ImportError:
        pass

if not has_pypdf and not has_pdfplumber:
    print("ERROR: Neither PyPDF2 nor pdfplumber is installed.")
    print("Please run: pip install PyPDF2 pdfplumber")
    sys.exit(1)

# Extract text
print(f"Extracting text from: {pdf_path}")
try:
    if has_pypdf:
        reader = PdfReader(pdf_path)
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            print(f"\n===== PAGE {i+1} =====")
            print(text)
    elif has_pdfplumber:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                print(f"\n===== PAGE {i+1} =====")
                print(text)
except Exception as e:
    print(f"ERROR: Failed to extract text: {e}")
    sys.exit(1)

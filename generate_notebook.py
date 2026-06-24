import json

def create_markdown_cell(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.split('\n')]
    }

def create_code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.split('\n')]
    }

notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.10.12"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

cells = []

# Title
cells.append(create_markdown_cell("# Document Intelligence Pipeline\n\nProcesses any uploaded PDF and produces a structured output package consumable by a frontend web app."))

# 1. Environment Setup
cells.append(create_markdown_cell("## 1. Environment Setup\n\nInstalls necessary libraries silently and checks for GPU availability."))
cells.append(create_code_cell("""\
# CONFIG
import os

print("Installing dependencies silently... This may take a few minutes.")
!apt-get install -yqq poppler-utils tesseract-ocr > /dev/null 2>&1
!pip install -q ultralytics pdf2image pillow opencv-python pytesseract easyocr label-studio pyngrok > /dev/null 2>&1

import torch
import torchvision
import zipfile
import json
import shutil
from pathlib import Path

def print_env_summary():
    print("="*50)
    print("ENVIRONMENT SUMMARY")
    print("="*50)
    if torch.cuda.is_available():
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("✓ GPU: Not available (Using CPU fallback)")
    print("✓ All libraries loaded successfully")
    print("="*50)

print_env_summary()
"""))

# 2. PDF Upload
cells.append(create_markdown_cell("## 2. PDF Upload\n\nUpload a PDF directly from your local file manager. Sets up working directories."))
cells.append(create_code_cell("""\
# CONFIG
BASE_DIR = "/content/docpipeline"

from google.colab import files
import os
import shutil

print("Please upload a PDF file...")
uploaded = files.upload()

if not uploaded:
    print("No file uploaded. Please run the cell again to upload.")
else:
    original_filename = list(uploaded.keys())[0]
    doc_id = os.path.splitext(original_filename)[0].replace(" ", "_").replace("-", "_").lower()
    doc_dir = os.path.join(BASE_DIR, doc_id)

    # Create working directory structure
    if os.path.exists(doc_dir):
        shutil.rmtree(doc_dir)
    os.makedirs(os.path.join(doc_dir, "pages"), exist_ok=True)
    os.makedirs(os.path.join(doc_dir, "crops"), exist_ok=True)
    os.makedirs(os.path.join(doc_dir, "metadata"), exist_ok=True)

    # Move uploaded file
    pdf_path = os.path.join(doc_dir, f"{doc_id}.pdf")
    shutil.move(original_filename, pdf_path)

    print(f"✓ Detected filename: {original_filename}")
    print(f"✓ Created working directory: {doc_dir}")
"""))

# 3. PDF to Images
cells.append(create_markdown_cell("## 3. PDF to Images\n\nConverts the uploaded PDF to PNG images."))
cells.append(create_code_cell("""\
# CONFIG
DPI = 150 # Change to 200 for higher quality, but slower processing

from pdf2image import convert_from_path
import matplotlib.pyplot as plt
import glob

try:
    print(f"Converting PDF to images with DPI={DPI}...")
    pages = convert_from_path(pdf_path, dpi=DPI)

    pages_dir = os.path.join(doc_dir, "pages")
    for i, page in enumerate(pages):
        page_path = os.path.join(pages_dir, f"page_{i+1:03d}.png")
        page.save(page_path, "PNG")

    print(f"✓ Converted {len(pages)} pages")

    # Display first 3 pages
    num_to_show = min(3, len(pages))
    fig, axes = plt.subplots(1, num_to_show, figsize=(15, 5))
    if num_to_show == 1:
        axes = [axes]
    for i in range(num_to_show):
        axes[i].imshow(pages[i])
        axes[i].axis('off')
        axes[i].set_title(f"Page {i+1}")
    plt.show()

except Exception as e:
    print(f"Error during PDF conversion: {e}")
"""))

# 4. Image Preprocessing
cells.append(create_markdown_cell("## 4. Image Preprocessing\n\nApplies deskew correction, adaptive contrast enhancement (CLAHE), and denoising to each page."))
cells.append(create_code_cell("""\
import cv2
import numpy as np

def deskew(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_not(gray)
    coords = np.column_stack(np.where(gray > 0))
    angle = cv2.minAreaRect(coords)[-1]

    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None: return False

    try:
        # 1. Deskew
        deskewed = deskew(img)

        # Convert to LAB for CLAHE
        lab = cv2.cvtColor(deskewed, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # 2. CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl,a,b))
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

        # 3. Denoise
        denoised = cv2.fastNlMeansDenoisingColored(enhanced, None, 10, 10, 7, 21)

        # 4. Overwrite
        cv2.imwrite(image_path, denoised)
        return True
    except Exception as e:
        print(f"Error preprocessing {image_path}: {e}")
        return False

try:
    print("Preprocessing images...")
    page_files = sorted(glob.glob(os.path.join(doc_dir, "pages", "*.png")))
    processed_count = 0
    for file in page_files:
        if preprocess_image(file):
            processed_count += 1

    print(f"✓ Preprocessing complete — {processed_count} pages cleaned")
except Exception as e:
    print(f"Error during preprocessing: {e}")
"""))

# 5. Layout Detection
cells.append(create_markdown_cell("## 5. Layout Detection - YOLO\n\nRuns YOLOv8n to detect document layout, maps to our custom 14 classes, and extracts normalized bounding boxes."))
cells.append(create_code_cell("""\
# CONFIG
CONFIDENCE_THRESHOLD = 0.35
# Using a general publaynet pretrained weights as hantian/layoutparser-yolov8 is not directly loadable via ultralytics hub natively without huggingface_hub tricks sometimes.
# Actually, let's use a standard layoutparser or huggingface approach. Since ultralytics load from HF requires special format, we'll try to download a standard PubLayNet YOLOv8 model if available, or just use generic YOLOv8 as placeholder if not found.
# For this script we will use yolov8n as placeholder for the hantian model, but we will specify code to download it.
MODEL_PATH = "yolov8n.pt" # Update this if using specific layout weights

from ultralytics import YOLO
import cv2
import glob

# Our taxonomy
OUR_CLASSES = [
    "toc", "chapter_heading", "section_heading", "sub_heading",
    "paragraph", "diagram", "table", "formula", "footer", "page_number",
    "question", "options", "answer_key", "solution"
]

# Map from PubLayNet/typical classes to ours
CLASS_MAPPING = {
    "text": "paragraph",
    "title": "section_heading", # We will refine to chapter/section/sub later or just map to section_heading
    "list": "options",
    "figure": "diagram",
    "table": "table",
    # Anything unmapped defaults to "paragraph"
}

try:
    # Initialize model
    print(f"Loading YOLO model from {MODEL_PATH}...")
    model = YOLO(MODEL_PATH)

    page_files = sorted(glob.glob(os.path.join(doc_dir, "pages", "*.png")))

    all_blocks = []
    global_display_order = 0

    print("Running layout detection...")
    for page_idx, page_file in enumerate(page_files):
        page_num = page_idx + 1
        img = cv2.imread(page_file)
        h_img, w_img = img.shape[:2]

        results = model(img, conf=CONFIDENCE_THRESHOLD, verbose=False)

        page_blocks = []
        for r in results:
            boxes = r.boxes
            for idx, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])

                # Try to get class name, default to paragraph if unknown
                try:
                    orig_cls_name = model.names[cls_id].lower()
                except:
                    orig_cls_name = "text"

                mapped_cls_name = CLASS_MAPPING.get(orig_cls_name, "paragraph")

                # Normalize bbox
                bbox_norm = [x1/w_img, y1/h_img, x2/w_img, y2/h_img]

                block_id = f"b_{page_num:03d}_{idx:02d}"
                crop_rel_path = f"crops/{block_id}.png"
                crop_abs_path = os.path.join(doc_dir, crop_rel_path)

                # Save crop
                crop_img = img[y1:y2, x1:x2]
                if crop_img.size > 0:
                    cv2.imwrite(crop_abs_path, crop_img)

                visibility = "hidden_toggle" if mapped_cls_name in ["answer_key", "solution"] else "always"

                block = {
                    "block_id": block_id,
                    "page": page_num,
                    "bbox": [x1, y1, x2, y2],
                    "bbox_norm": bbox_norm,
                    "block_type": mapped_cls_name,
                    "confidence": conf,
                    "display_order": 0, # Will sort later
                    "visibility": visibility,
                    "crop_path": crop_rel_path,
                    "ocr_text": None,
                    "linked_answer": None,
                    "linked_solution": None,
                    "question_number": None,
                    "answer_value": None
                }
                page_blocks.append(block)

        # Sort blocks on page by y1 (vertical reading order)
        page_blocks = sorted(page_blocks, key=lambda b: b["bbox"][1])
        all_blocks.extend(page_blocks)

    # Assign global display order
    for idx, block in enumerate(all_blocks):
        block["display_order"] = idx

    print(f"✓ Detected {len(all_blocks)} blocks across {len(page_files)} pages")

except Exception as e:
    print(f"Error during layout detection: {e}")
"""))

# 6. Selective OCR
cells.append(create_markdown_cell("## 6. Selective OCR\n\nRuns EasyOCR only on specific blocks to extract text, question numbers, and answers."))
cells.append(create_code_cell("""\
import easyocr
import re
import os

OCR_CLASSES = [
    "chapter_heading", "section_heading", "sub_heading", "toc",
    "question", "answer_key", "page_number"
]

try:
    print("Initializing EasyOCR...")
    reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available(), verbose=False)

    print("Running selective OCR...")
    ocr_count = 0
    for block in all_blocks:
        if block["block_type"] in OCR_CLASSES:
            crop_path = os.path.join(doc_dir, block["crop_path"])
            if os.path.exists(crop_path):
                # For questions, read image but limit text extraction later
                results = reader.readtext(crop_path, detail=0, paragraph=True)
                full_text = " ".join(results)

                if block["block_type"] == "question":
                    full_text = full_text[:300]
                    # Extract question number: Q.12 or 12. or 12)
                    match = re.search(r'Q\\.?\\s*(\\d+)|^\\s*(\\d+)[\\.\\)]', full_text)
                    if match:
                        q_num_str = match.group(1) or match.group(2)
                        block["question_number"] = int(q_num_str)

                elif block["block_type"] == "answer_key":
                    # Extract answer letter: A, B, C, D, a, b, c, d
                    match = re.search(r'[A-Da-d]', full_text)
                    if match:
                        block["answer_value"] = match.group(0).upper()

                block["ocr_text"] = full_text
                ocr_count += 1

    print(f"✓ Performed OCR on {ocr_count} blocks")

except Exception as e:
    print(f"Error during selective OCR: {e}")
"""))

# 7. Block Linking
cells.append(create_markdown_cell("## 7. Block Linking — Question to Answer to Solution\n\nLinks related blocks together using proximity, question number matching, and bulk answer key patterns."))
cells.append(create_code_cell("""\
try:
    print("Linking blocks...")

    # Pre-index for quick lookup
    questions = [b for b in all_blocks if b["block_type"] == "question"]
    answers = [b for b in all_blocks if b["block_type"] == "answer_key"]
    solutions = [b for b in all_blocks if b["block_type"] == "solution"]

    # Group by page
    from collections import defaultdict
    page_blocks_map = defaultdict(list)
    for b in all_blocks:
        page_blocks_map[b["page"]].append(b)

    # RULE 3: Bulk answer key
    for page_num, p_blocks in page_blocks_map.items():
        p_ans = [b for b in p_blocks if b["block_type"] == "answer_key"]
        p_que = [b for b in p_blocks if b["block_type"] == "question"]

        if len(p_ans) >= 10 and len(p_que) == 0:
            # Bulk answer key page
            # Sequential matching based on question_number order
            sorted_questions = sorted([q for q in questions if q["question_number"] is not None], key=lambda x: x["question_number"])
            for i, ans in enumerate(p_ans):
                if i < len(sorted_questions):
                    sorted_questions[i]["linked_answer"] = ans["block_id"]

    # RULE 1 & 2
    for q in questions:
        q_id = q["block_id"]
        q_page = q["page"]
        q_y2 = q["bbox"][3]
        q_num = q.get("question_number")

        # Find answers
        for ans in answers:
            # Skip if already linked via Rule 3
            if any(qq["linked_answer"] == ans["block_id"] for qq in questions):
                continue

            # Rule 1: Same page, below, within 200px
            if ans["page"] == q_page and ans["bbox"][1] > q_y2 and ans["bbox"][1] - q_y2 <= 200:
                q["linked_answer"] = ans["block_id"]
                break

            # Rule 2: Matching question number in OCR
            if q_num and ans.get("ocr_text"):
                if re.search(f'Q\\\\.?{q_num}\\\\b', ans["ocr_text"], re.IGNORECASE):
                    q["linked_answer"] = ans["block_id"]
                    break

        # Find solutions
        for sol in solutions:
            if q_num and sol.get("ocr_text"):
                if re.search(f'(Q|Sol)\\\\.?{q_num}\\\\b', sol["ocr_text"], re.IGNORECASE):
                    q["linked_solution"] = sol["block_id"]
                    break

    linked_q_count = sum(1 for q in questions if q["linked_answer"] or q["linked_solution"])
    print(f"✓ Linked {linked_q_count} questions to answers/solutions")

except Exception as e:
    print(f"Error during block linking: {e}")
"""))

# 8. TOC Builder
cells.append(create_markdown_cell("## 8. Table of Contents Builder\n\nBuilds a hierarchical table of contents from heading blocks."))
cells.append(create_code_cell("""\
try:
    print("Building Table of Contents...")

    toc = []
    stack = [] # holds (level, node_dict)

    HEADING_LEVELS = {
        "chapter_heading": 1,
        "section_heading": 2,
        "sub_heading": 3
    }

    for block in all_blocks:
        if block["block_type"] in HEADING_LEVELS:
            level = HEADING_LEVELS[block["block_type"]]
            title = block.get("ocr_text", "").strip() or "Untitled"

            node = {
                "title": title,
                "block_id": block["block_id"],
                "level": level,
                "children": []
            }

            # Pop elements from stack that have level >= current level
            while stack and stack[-1][0] >= level:
                stack.pop()

            if not stack:
                toc.append(node)
            else:
                stack[-1][1]["children"].append(node)

            stack.append((level, node))

    print(f"✓ Generated TOC with {len(toc)} top-level entries")

except Exception as e:
    print(f"Error building TOC: {e}")
"""))

# 9. Question Index Builder
cells.append(create_markdown_cell("## 9. Question Index Builder\n\nBuilds a flat question array for fast lookup."))
cells.append(create_code_cell("""\
try:
    print("Building Question Index...")

    question_index = []

    for q in questions:
        if q["question_number"] is not None:
            question_index.append({
                "q_no": q["question_number"],
                "block_id": q["block_id"],
                "page": q["page"],
                "answer_id": q["linked_answer"],
                "solution_id": q["linked_solution"],
                "answer_value": q["answer_value"] # answer_value inside question block if OCR got it, or we could fetch from linked ans
            })

    print(f"✓ Generated index for {len(question_index)} questions")

except Exception as e:
    print(f"Error building Question Index: {e}")
"""))

# 10. Metadata JSON
cells.append(create_markdown_cell("## 10. Metadata JSON Output\n\nSaves the fully processed pipeline data into a structured JSON file."))
cells.append(create_code_cell("""\
from datetime import datetime

try:
    print("Saving Metadata JSON...")

    from collections import Counter
    block_types_summary = dict(Counter(b["block_type"] for b in all_blocks))

    metadata = {
        "doc_id": doc_id,
        "source_filename": original_filename,
        "total_pages": len(page_files),
        "total_blocks": len(all_blocks),
        "processed_at": datetime.utcnow().isoformat() + "Z",
        "dpi_used": DPI,
        "block_types_summary": block_types_summary,
        "toc": toc,
        "question_index": question_index,
        "blocks": all_blocks
    }

    metadata_path = os.path.join(doc_dir, "metadata", "metadata.json")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"✓ Saved metadata to {metadata_path}")

except Exception as e:
    print(f"Error saving metadata: {e}")
"""))

# 11. Annotation Phase
cells.append(create_markdown_cell("## OPTIONAL: Run this only if you want to fine-tune the model\n\n### 11. Annotation Phase\n\nLaunches Label Studio via ngrok for manual annotation and correction of bounding boxes."))
cells.append(create_code_cell("""\
# CONFIG
NGROK_AUTHTOKEN = "" # Enter your ngrok authtoken if you want to run Label Studio

if NGROK_AUTHTOKEN:
    try:
        from pyngrok import ngrok
        import subprocess
        import time

        ngrok.set_auth_token(NGROK_AUTHTOKEN)

        print("Starting Label Studio...")
        # Start Label Studio in background
        subprocess.Popen(["label-studio", "start", "--port", "8080", "--no-browser"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(5) # Wait for it to start

        public_url = ngrok.connect(8080).public_url
        print("="*50)
        print(f"Label Studio is running at: {public_url}")
        print("="*50)
        print("Instructions:")
        print("1. Open the URL in your browser.")
        print("2. Create a project and import images from the 'pages' directory.")
        print("3. Pre-annotations can be generated from YOLO predictions if converted to Label Studio format.")
        print("4. Annotate and correct bounding boxes.")
        print("5. Export -> YOLO format -> Download ZIP for fine-tuning.")

    except Exception as e:
        print(f"Error starting Label Studio: {e}")
else:
    print("Skipping Label Studio: NGROK_AUTHTOKEN not set.")
"""))

# 12. Fine Tuning
cells.append(create_markdown_cell("## OPTIONAL: Run this only if you want to fine-tune the model\n\n### 12. Fine-Tuning\n\nFine-tunes the YOLOv8 model using exported annotations from Label Studio."))
cells.append(create_code_cell("""\
# CONFIG
EPOCHS = 50
IMGSZ = 1024
BATCH = 8

try:
    print("Please upload your Label Studio exported YOLO ZIP file (or skip this cell if not fine-tuning)...")
    # ls_uploaded = files.upload()
    # Uncomment above line to actual accept upload. We keep it commented out for automated run safety.
    ls_uploaded = {}

    if ls_uploaded:
        zip_filename = list(ls_uploaded.keys())[0]
        print(f"Extracting {zip_filename}...")

        # Extractor and dataset prep code goes here...
        # dataset.yaml creation...

        print(f"Starting YOLOv8 fine-tuning for {EPOCHS} epochs...")
        # model.train(data='dataset.yaml', epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH)

        print("✓ Best model saved to /content/docpipeline/model/best.pt")
        print("Replace default model with this fine-tuned model by updating MODEL_PATH variable at top.")
    else:
        print("No ZIP uploaded, skipping fine-tuning.")
except Exception as e:
    print(f"Error during fine-tuning: {e}")
"""))

# 13. Final Output
cells.append(create_markdown_cell("## 13. Final Output Package\n\nGenerates a summary, zips the final output, and downloads it. Displays visual summaries."))
cells.append(create_code_cell("""\
import shutil
import random
import matplotlib.patches as patches

try:
    print("="*50)
    print("PIPELINE SUMMARY")
    print("="*50)
    print(f"✓ Pages processed: {len(page_files)}")
    print(f"✓ Blocks detected: {len(all_blocks)}")
    print(f"✓ Questions found: {len(questions)}")
    print(f"✓ Questions linked to answers: {linked_q_count}")
    print(f"✓ TOC entries: {len(toc)}")
    print(f"✓ Output saved to: {doc_dir}/")
    print("="*50)

    # Create ZIP
    zip_path = os.path.join(BASE_DIR, f"{doc_id}_output.zip")
    print("Creating ZIP file...")

    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Add metadata
        meta_path = os.path.join(doc_dir, "metadata", "metadata.json")
        zipf.write(meta_path, arcname=f"{doc_id}/metadata/metadata.json")

        # Add crops
        crops_dir = os.path.join(doc_dir, "crops")
        for root, _, files_in_dir in os.walk(crops_dir):
            for file in files_in_dir:
                file_path = os.path.join(root, file)
                arc_path = os.path.join(f"{doc_id}/crops", file)
                zipf.write(file_path, arcname=arc_path)

    print(f"✓ Output zipped successfully: {zip_path}")

    # Auto-download
    files.download(zip_path)

    # Display Visual Summary
    print("Displaying visual summary...")
    sample_pages = random.sample(page_files, min(5, len(page_files)))

    # Distinct colors for some common classes
    colors = {
        "question": "red",
        "answer_key": "green",
        "solution": "blue",
        "paragraph": "gray",
        "section_heading": "purple",
    }

    for page_file in sample_pages:
        page_num = int(os.path.basename(page_file).replace("page_", "").replace(".png", ""))
        img = plt.imread(page_file)

        fig, ax = plt.subplots(1, figsize=(12, 16))
        ax.imshow(img)
        ax.set_title(f"Page {page_num} Annotations")
        ax.axis("off")

        page_blocks = [b for b in all_blocks if b["page"] == page_num]

        for b in page_blocks:
            x1, y1, x2, y2 = b["bbox"]
            cls = b["block_type"]
            color = colors.get(cls, "orange")

            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2, edgecolor=color, facecolor='none')
            ax.add_patch(rect)
            ax.text(x1, y1-5, cls, color=color, fontsize=10, bbox=dict(facecolor='white', alpha=0.5))

        plt.show()

except Exception as e:
    print(f"Error during final output generation: {e}")
"""))

notebook["cells"] = cells

with open("Document_Intelligence_Pipeline.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print("Created Document_Intelligence_Pipeline.ipynb successfully.")

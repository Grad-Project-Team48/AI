import os
import cv2
import numpy as np
import re
import io
import torch
import uuid
import time
import requests
import base64
import json
from fastapi import FastAPI, UploadFile, File, Query
from fastapi.responses import JSONResponse
from paddleocr import PaddleOCR
from PIL import Image, ImageOps
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

app = FastAPI(title="Capstone AI Masking Engine (Local Server)")

ocr_engine = None
nlp_engine = None

# 🚨 네이버 콘솔 발급 URL과 시크릿 키
CLOVA_API_URL = "https://jlf9hkl0dd.apigw.ntruss.com/custom/v1/51376/396c976e55619a6b93abf0810945f904472eeb4bf0a05d9c80fcb18a55c1187d/general"
CLOVA_SECRET_KEY = "ZHBtVmRabGtHSkhhTnN2cmpSR0xYR0JVTndXb1hGcmc="

def run_clova_adapter(orig_img):
    t0 = time.perf_counter()
    
    buffered = io.BytesIO()
    orig_img.save(buffered, format="JPEG")
    img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
    prep_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    headers = {
        "X-OCR-SECRET": CLOVA_SECRET_KEY,
        "Content-Type": "application/json"
    }
    
    payload = {
        "version": "V2",
        "requestId": str(uuid.uuid4()),
        "timestamp": int(round(time.time() * 1000)),
        "images": [{"format": "jpg", "name": "target_image", "data": img_base64}]
    }

    try:
        response = requests.post(CLOVA_API_URL, headers=headers, data=json.dumps(payload), timeout=30)
        response.raise_for_status()
        res_json = response.json()
    except Exception as e:
        print(f"❌ Clova API 호출 실패: {e}")
        return [], prep_time, time.perf_counter() - t1

    ocr_time = time.perf_counter() - t1

    standardized_results = []
    if "images" in res_json and len(res_json["images"]) > 0:
        fields = res_json["images"][0].get("fields", [])
        for field in fields:
            text = field.get("inferText", "")
            confidence = field.get("inferConfidence", 0.0)
            vertices = field.get("boundingPoly", {}).get("vertices", [])
            raw_bbox = [[float(v.get("x", 0)), float(v.get("y", 0))] for v in vertices]
            
            standardized_results.append({
                "raw_bbox": raw_bbox,
                "text": text,
                "confidence": float(confidence)
            })

    return standardized_results, prep_time, ocr_time
    
def get_nlp_engine():
    global nlp_engine
    if nlp_engine is None:
        model_name = "ParkJunSeong/PIILOT_NER_Model"
        print(f"🧠 [시스템] '{model_name}' 로드 중... (KoELECTRA 기반)")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForTokenClassification.from_pretrained(model_name)
            nlp_engine = pipeline(
                "token-classification",
                model=model,
                tokenizer=tokenizer,
                aggregation_strategy="simple"
            )
            print("✅ [성공] AI 뇌가 정상적으로 이식되었습니다!")
        except Exception as e:
            print(f"❌ 로드 실패: {e}")
            print("🔄 [보험] seungkukim 모델로 전환합니다.")
            nlp_engine = pipeline("token-classification", model="seungkukim/korean-pii-masking", aggregation_strategy="simple")
    return nlp_engine

def get_ocr():
    global ocr_engine
    if ocr_engine is None:
        ocr_engine = PaddleOCR(
            lang='korean',
            use_gpu=False, # 로컬 테스트용이므로 CPU 모드로 안전하게 구동
            enable_mkldnn=False,
            det_limit_side_len=1536,
            det_db_unclip_ratio=1.8,
            det_db_box_thresh=0.3,
            drop_score=0.1
        )
    return ocr_engine

def detect_regex_patterns(text):
    rrn_pattern = r'\d{6}-\d{7}'
    phone_pattern = r'01[016789]-\d{3,4}-\d{4}'
    if re.search(rrn_pattern, text): return "주민등록번호"
    if re.search(phone_pattern, text): return "휴대전화번호"
    return "GENERAL"

def run_paddle_adapter(orig_img):
    img_array = np.array(orig_img)
    t0 = time.perf_counter()
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(blurred)
    processed_img = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    prep_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    ocr = get_ocr()
    ocr_results = ocr.ocr(processed_img, cls=True)
    ocr_time = time.perf_counter() - t1

    standardized_results = []
    if ocr_results[0] is not None:
        for line in ocr_results[0]:
            raw_bbox = [[float(pt[0]), float(pt[1])] for pt in line[0]]
            standardized_results.append({
                "raw_bbox": raw_bbox,
                "text": line[1][0],
                "confidence": float(line[1][1])
            })
    return standardized_results, prep_time, ocr_time

@app.post("/api/v1/analyze-image")
def analyze_image(
    file: UploadFile = File(None),
    engine: str = Query("CLOVA"),
    document_id: int = Query(999),
    page_number: int = Query(1)
):
    start_time = time.perf_counter()

    try:
        if file:
            contents = file.file.read()
            orig_img = Image.open(io.BytesIO(contents)).convert("RGB")
            orig_img = ImageOps.exif_transpose(orig_img)
        else:
            return JSONResponse(status_code=400, content={"message": "이미지가 없습니다."})

        if engine.lower() == "clova":
            print("사용 OCR 엔진 : Naver Clova")
            raw_results, prep_time, ocr_time = run_clova_adapter(orig_img)
        else:
            print("사용 OCR 엔진 : PaddleOCR")
            raw_results, prep_time, ocr_time = run_paddle_adapter(orig_img)

        # NLP 분석
        t_nlp = time.perf_counter()
        full_text = " ".join([item["text"] for item in raw_results])
        nlp = get_nlp_engine()
        ner_results = []
        chunk_size = 500
        for i in range(0, len(full_text), chunk_size):
            chunk = full_text[i : i + chunk_size]
            ner_results.extend(nlp(chunk))

        label_map = {
            "p_nm": "이름", "p_rrn": "주민등록번호", "p_ph": "휴대전화번호",
            "p_em": "이메일", "p_add": "상세주소", "p_ip": "IP주소",
            "p_acn": "계좌번호", "p_pp": "여권번호"
        }

        found_pii_words = []
        for entity in ner_results:
            raw_label = entity.get('entity_group') or entity.get('entity')
            word = entity['word'].replace('##', '').strip()
            score = entity['score']

            if raw_label in label_map and score > 0.4 and len(word) > 1:
                system_label = label_map[raw_label]
                if not any(p['word'] == word for p in found_pii_words):
                    found_pii_words.append({"word": word, "label": system_label})

        nlp_time = time.perf_counter() - t_nlp
        print(f"찾은 개인정보: {found_pii_words}")

        # 역추론 매칭 로직
        t2 = time.perf_counter()
        detections = []
        for item in raw_results:
            raw_bbox = item["raw_bbox"]
            text = item["text"]
            confidence = item["confidence"]

            x_coords = [point[0] for point in raw_bbox]
            y_coords = [point[1] for point in raw_bbox]
            x_min, x_max = int(min(x_coords)), int(max(x_coords))
            y_min, y_max = int(min(y_coords)), int(max(y_coords))
            clean_bbox = [x_min, y_min, x_max - x_min, y_max - y_min]

            p_type = detect_regex_patterns(text)

            if p_type == "GENERAL":
                for pii in found_pii_words:
                    if pii["word"] in text:
                        p_type = pii["label"]
                        break

            c_grade = "HIGH" if (p_type != "GENERAL" or confidence >= 0.85) else ("MEDIUM" if confidence >= 0.4 else "LOW")

            detections.append({
                "box_id": f"box_{uuid.uuid4().hex[:8]}",
                "pii_type": p_type,
                "text": text,
                "bbox": clean_bbox,
                "confidence_score": round(confidence, 4),
                "confidence_grade": c_grade
            })
        parse_time = time.perf_counter() - t2

        # 시각화 및 저장
        t3 = time.perf_counter()
        vis_img = cv2.cvtColor(np.array(orig_img), cv2.COLOR_RGB2BGR)
        for det in detections:
            x, y, w, h = det["bbox"]
            pii_type = det["pii_type"]

            if pii_type != "GENERAL":
                color = (0, 0, 200) # 개인정보 (빨강)
                thickness = 5
            else:
                color = (0, 180, 0) # 일반 텍스트 (초록)
                thickness = 2
            cv2.rectangle(vis_img, (x, y), (x + w, y + h), color, thickness)

        output_filename = f"result_doc_{document_id}_page_{page_number}.jpg"
        cv2.imwrite(output_filename, vis_img)
        vis_time = time.perf_counter() - t3
        
        total_time = round(time.perf_counter() - start_time, 3)

        print(f"\n" + "="*40)
        print(f" 성능 분석 (Doc: {document_id})")
        print(f" 1. OpenCV 전처리 : {prep_time:.3f} 초")
        print(f" 2. OCR  : {ocr_time:.3f} 초")
        print(f" 3. NLP 분석: {nlp_time + parse_time:.3f} 초")
        print(f" 4. 이미지 저장   : {vis_time:.3f} 초")
        print(f" 총 소요 시간     : {total_time:.3f} 초 | 발견: {len(detections)}개")
        print("="*40 + "\n")

        return {
            "metadata": {
                "document_id": document_id,
                "page_number": page_number,
                "processing_time_sec": total_time,
                "saved_image": output_filename
            },
            "detections": detections
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"message": str(e)})

if __name__ == "__main__":
    import uvicorn
    # reload=True 옵션으로 코드를 수정하고 저장하면 서버가 알아서 재시작됩니다.
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
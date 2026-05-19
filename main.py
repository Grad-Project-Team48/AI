import os
import cv2
import numpy as np
import re
import io
import boto3
import torch
import uuid
import time
import requests
import base64
import json
import regex
from io import BytesIO
from pydantic import BaseModel
from typing import List, Optional
from ultralytics import YOLO
from fastapi import FastAPI, UploadFile, File, Query
from fastapi.responses import JSONResponse
from paddleocr import PaddleOCR
from PIL import Image, ImageOps
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

app = FastAPI(title="Capstone AI Masking Engine (Local Server)")

ocr_engine = None
nlp_engine = None

# 네이버 콘솔 발급 URL과 시크릿 키
CLOVA_API_URL = "https://jlf9hkl0dd.apigw.ntruss.com/custom/v1/51376/396c976e55619a6b93abf0810945f904472eeb4bf0a05d9c80fcb18a55c1187d/general"
CLOVA_SECRET_KEY = "ZHBtVmRabGtHSkhhTnN2cmpSR0xYR0JVTndXb1hGcmc="

# 데이터 명세서, 백 <-> AI
class PageInfo(BaseModel):
    page_number: int
    image_key: str
    width: int
    height: int

class DetectRequest(BaseModel):
    job_id: int
    document_id: int
    ocr_engine: str
    pages: List[PageInfo]

s3_client = boto3.client(
    's3',
    endpoint_url='http://localhost:9000', # 중요: MinIO 주소
    aws_access_key_id='minioadmin',       # 팀원 settings.py 기본값
    aws_secret_access_key='minioadmin',   # 팀원 settings.py 기본값
    region_name='ap-northeast-2'
)
BUCKET_NAME = "documents" # settings.py에 정의된 버킷 이름

def get_bbox_from_indices(start_idx, end_idx, char_to_box_map, raw_results):
    """문자열 인덱스를 바탕으로 원본 OCR 결과의 물리적 BBox 좌표를 역산합니다."""
    end_idx = end_idx - 1
    if start_idx >= len(char_to_box_map) or end_idx >= len(char_to_box_map):
        return None
        
    involved_boxes = list(set(char_to_box_map[start_idx:end_idx+1]))
    if not involved_boxes:
        return None
        
    all_x, all_y = [], []
    for b_idx in involved_boxes:
        for pt in raw_results[b_idx]["raw_bbox"]:
            all_x.append(pt[0])
            all_y.append(pt[1])
            
    return [int(min(all_x)), int(min(all_y)), int(max(all_x) - min(all_x)), int(max(all_y) - min(all_y))]

def check_2d_proximity(target_bbox, keywords, raw_results, threshold=300):
    """
    대상 BBox의 중심점과 키워드 BBox의 중심점 사이의 거리가 threshold 이내인지 확인합니다.
    (OCR 띄어쓰기 및 대소문자 변형 방어 적용)
    """
    if not target_bbox or not keywords:
        return False
        
    # 대상의 중심점 계산
    cx1 = target_bbox[0] + target_bbox[2] / 2
    cy1 = target_bbox[1] + target_bbox[3] / 2
    
    for item in raw_results:
        item_text = item["text"].replace(" ", "").upper()
        
        # 키워드 중 하나라도 근처에 있는지 검사
        if any(kw.replace(" ", "").upper() in item_text for kw in keywords):
            pts = item["raw_bbox"]
            cx2 = sum(p[0] for p in pts) / len(pts)
            cy2 = sum(p[1] for p in pts) / len(pts)
            
            # 유클리디안 거리(직선 거리) 연산
            dist = math.sqrt((cx2 - cx1)**2 + (cy2 - cy1)**2)
            if dist <= threshold:
                return True
    return False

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
        print(f"[모델] '{model_name}' 로드 중")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForTokenClassification.from_pretrained(model_name)
            nlp_engine = pipeline(
                "token-classification",
                model=model,
                tokenizer=tokenizer,
                aggregation_strategy="simple"
            )
        except Exception as e:
            print(f"NLP 모델 로드에 실패했습니다: {e}")
        
    return nlp_engine

def get_ocr():
    global ocr_engine
    if ocr_engine is None:
        ocr_engine = PaddleOCR(
            lang='korean',
            use_gpu=True, # CPU로 구동시 False로 바꾸기
            enable_mkldnn=False,
            det_limit_side_len=1536,
            det_db_unclip_ratio=1.8,
            det_db_box_thresh=0.3,
            drop_score=0.1
        )
    return ocr_engine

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

def detect_red_seals(orig_img: Image.Image):
    # OpenCV HSV 색상 필터를 사용하여 이미지 내의 빨간색 도장(인감) BBOX 좌표를 추출
    # 1. PIL 이미지를 OpenCV에서 쓸 수 있는 numpy 배열(BGR)로 변환
    img_cv = cv2.cvtColor(np.array(orig_img), cv2.COLOR_RGB2BGR)
    
    # 2. 색상 추출에 유리한 HSV 색상 공간으로 변환
    hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)
    
    # 3. 빨간색의 범위 지정 (빨간색은 HSV 스펙트럼의 양 끝단에 걸쳐 있음)
    lower_red1 = np.array([0, 70, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 70, 50])
    upper_red2 = np.array([180, 255, 255])
    
    # 빨간색 픽셀만 하얗게(255) 남기고 나머지는 검게(0) 만드는 마스크 생성
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = mask1 + mask2
    
    # 4. 노이즈 제거 (점 튀는 것들 없애고, 도장 안의 빈 공간 메우기)
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel) # 자잘한 노이즈 제거
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) # 뭉친 픽셀 구멍 메우기
    
    # 5. 남아있는 하얀색 덩어리들(Contours)의 외곽선 찾기
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    seal_bboxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        aspect_ratio = w / float(h)
        
        # 6. 크기와 비율 필터링 (너무 작거나/크거나, 너무 길쭉한 노이즈 제외)
        # 도장은 대개 정사각형(비율 0.5 ~ 2.0 사이)이며, 일정 크기 이상이어야 함
        if 400 < area < 50000 and 0.5 < aspect_ratio < 2.0:
            seal_bboxes.append([int(x), int(y), int(w), int(h)])
            
    return seal_bboxes

@app.post("/detect")
def analyze_image(payload: DetectRequest):
    start_time = time.perf_counter()
    all_regions = [] # 백에 보낼 최종 데이터

    try:
        engine = payload.ocr_engine
        
        for page in payload.pages:
            try:
                s3_response = s3_client.get_object(Bucket=BUCKET_NAME, Key=page.image_key)
                image_bytes = s3_response['Body'].read()

                orig_img = Image.open(BytesIO(image_bytes)).convert("RGB")
                orig_img = ImageOps.exif_transpose(orig_img)
            
            except Exception as e:
                print(f"이미지 로드 실패 (키 : {page.image_key}): {e}")
                continue 

            if engine.lower() == "clova":
                print("사용 OCR 엔진 : Naver Clova")
                raw_results, prep_time, ocr_time = run_clova_adapter(orig_img)
            else:
                print("사용 OCR 엔진 : PaddleOCR")
                raw_results, prep_time, ocr_time = run_paddle_adapter(orig_img)

            # ==========================================
            # Step 1. 텍스트 직렬화 및 인덱스 매핑
            # ==========================================
            full_text = ""
            char_to_box_map = [] 

            for box_idx, item in enumerate(raw_results):
                start_char_idx = len(full_text)
                full_text += item["text"] + " "
                end_char_idx = len(full_text)
                char_to_box_map.extend([box_idx] * (end_char_idx - start_char_idx))

            # ==========================================
            # Step 2-1. 정규식 스윕 & 2D 문맥 교차 검증
            # ==========================================
            detected_entities = [] 
            regex_results = regex.extract_all_pii(full_text) 
            
            for res in regex_results:
                if not res.get("needs_2d_check", False):
                    # 하이패스 통과 (완벽한 형태)
                    detected_entities.append({
                        "label": res["label"], "start": res["start"], "end": res["end"],
                        "grade": "HIGH", "score": 0.99 
                    })
                else:
                    # 2D 검증 필요 대상군
                    target_bbox = get_bbox_from_indices(res["start"], res["end"], char_to_box_map, raw_results)
                    kw_dict = res.get("target_keywords", {"specific": [], "general": []})
                    
                    # [2D 검사 1] 특정 은행명(Specific)이 반경 300px 이내에 있는가?
                    if kw_dict.get("specific") and check_2d_proximity(target_bbox, kw_dict["specific"], raw_results, threshold=300):
                        detected_entities.append({
                            "label": res["label"], "start": res["start"], "end": res["end"],
                            "grade": "HIGH", "score": 0.90 # 은행명 일치 시 높은 신뢰도
                        })
                    # [2D 검사 2] 일반 키워드(General)가 반경 300px 이내에 있는가?
                    elif kw_dict.get("general") and check_2d_proximity(target_bbox, kw_dict["general"], raw_results, threshold=300):
                        detected_entities.append({
                            "label": res["label"], "start": res["start"], "end": res["end"],
                            "grade": "MEDIUM", "score": 0.60 # 범용 키워드만 있으면 애매(사용자 검수)
                        })
                    # [2D 검사 3] 주변에 아무 단어도 없으면 완전히 버림 (DROP)

            # ==========================================
            # Step 2-2. NLP 스윕 (MEDIUM)
            # ==========================================
            t_nlp = time.perf_counter()
            nlp = get_nlp_engine()
            label_map = {"p_nm": "이름", "p_add": "상세주소", "p_acn": "계좌번호"}

            ner_raw_results = []
            chunk_size = 500
            stride = 400 

            for i in range(0, len(full_text), stride):
                for entity in nlp(full_text[i : i + chunk_size]):
                    entity["start"] += i
                    entity["end"] += i
                    ner_raw_results.append(entity)

            for entity in ner_raw_results:
                raw_label = entity.get('entity_group') or entity.get('entity')
                score = entity['score']
                clean_word = entity.get('word', '').replace('##', '').strip()
                
                if raw_label in label_map and score >= 0.5:
                    if label_map[raw_label] == "계좌번호":
                        digits_only = re.sub(r'\D', '', clean_word)
                        if len(digits_only) < 8:
                            continue
                        # 🌟 현우님 기획 반영: NLP가 찾은 계좌번호는 맹신 방지를 위해 0.6으로 제한
                        score = min(float(score), 0.60)
                    
                    actual_len = len(clean_word.replace(" ", ""))
                    sliced_len = len(full_text[entity["start"]:entity["end"]].replace(" ", ""))
                    compensated_end = entity["end"]
                    
                    if sliced_len < actual_len:
                        compensated_end = min(compensated_end + (actual_len - sliced_len), len(full_text))

                    detected_entities.append({
                        "label": label_map[raw_label], "word": clean_word,
                        "start": entity["start"], "end": compensated_end,
                        "grade": "MEDIUM", "score": float(score)
                    })

            # ==========================================
            # Step 2-3. label propagation
            # ==========================================
            propagated_words = {ent["word"]: ent["label"] for ent in detected_entities if ent["grade"] == "MEDIUM" and "word" in ent and len(ent["word"]) >= 2}
            for word, label in propagated_words.items():
                for match in re.finditer(re.escape(word), full_text):
                    detected_entities.append({
                        "label": label, "word": word, "start": match.start(), "end": match.end(),
                        "grade": "MEDIUM", "score": 0.6
                    })

            # ==========================================
            # Step 3. 충돌 병합 (NMS)
            # ==========================================
            detected_entities.sort(key=lambda x: (x["grade"] != "HIGH", x["start"], x["score"] == 0.6, -(x["end"] - x["start"])))
            
            final_entities = []
            for current in detected_entities:
                is_overlapping = False
                for kept in final_entities:
                    overlap_start, overlap_end = max(current["start"], kept["start"]), min(current["end"], kept["end"])
                    if overlap_start < overlap_end and full_text[overlap_start:overlap_end].strip() != "":
                        is_overlapping = True
                        break
                if not is_overlapping:
                    final_entities.append(current)

            # ==========================================
            # Step 4. 역추론 박스 병합 (Reverse Mapping & Box Merging)
            # ==========================================
            detections = []
            for ent in final_entities:
                # 🌟 새롭게 만든 헬퍼 함수를 사용하여 코드가 매우 간결해짐
                clean_bbox = get_bbox_from_indices(ent["start"], ent["end"], char_to_box_map, raw_results)
                
                if clean_bbox:
                    extracted_text = ent.get("word", full_text[ent["start"]:ent["end"]])
                    detections.append({
                        "box_id": f"box_{uuid.uuid4().hex[:8]}",
                        "pii_type": ent["label"],
                        "text": extracted_text.strip(),
                        "bbox": clean_bbox,
                        "confidence_score": round(ent["score"], 4),
                        "confidence_grade": ent["grade"]
                    })

            # ==========================================
            # Step 5. 이미지 비전 탐지 (Track A: 얼굴 등 객체 탐지)
            # ==========================================
            t_vision = time.perf_counter()
            
            # 1. 사전 학습된 YOLOv8 Face 모델 로드 
            current_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(current_dir, "yolov8n-face.pt")
            face_model = YOLO(model_path)
            
            # 2. YOLO 추론 수행 (conf=0.5 이상만 탐지)
            face_results = face_model(orig_img, conf=0.5)
            
            # 3. 탐지된 얼굴 좌표를 기존 텍스트 detections 리스트에 통합
            for box in face_results[0].boxes:
                # [x1, y1, x2, y2] 좌표 반환
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                w = x2 - x1
                h = y2 - y1
                score = float(box.conf[0])
                
                detections.append({
                    "box_id": f"box_{uuid.uuid4().hex[:8]}",
                    "pii_type": "얼굴", 
                    "text": "[FACE_REDACTED]", 
                    "bbox": [int(x1), int(y1), int(w), int(h)],
                    "confidence_score": round(score, 4),
                    "confidence_grade": "HIGH"
                })
                
            vision_time = time.perf_counter() - t_vision

            # ==========================================
            # Step 5-2. 도장 탐지 (OpenCV 색상 기반)
            # ==========================================
            t_seal = time.perf_counter()
            seal_boxes = detect_red_seals(orig_img)
            
            for box in seal_boxes:
                x, y, w, h = box
                detections.append({
                    "box_id": f"seal_{uuid.uuid4().hex[:8]}",
                    "pii_type": "도장", 
                    "text": "[SEAL_REDACTED]", 
                    "bbox": [x, y, w, h],
                    "confidence_score": 0.99, # 색상 기반이므로  높게 부여
                    "confidence_grade": "HIGH"
                })
            seal_time = time.perf_counter() - t_seal
            print(f"도장 탐지 완료: {len(seal_boxes)}개 발견")

            # ==========================================
            # Step 6. 백 <-> AI 통합
            # ==========================================
            img_w = page.width if page.width > 0 else orig_img.width
            img_h = page.height if page.height > 0 else orig_img.height

            for det in detections:
                x, y, w, h = det["bbox"]
                
                # 백 명세에 맞춰 0~1 사이의 비율로 좌표 정규화
                norm_x = round(x / img_w, 4)
                norm_y = round(y / img_h, 4)
                norm_w = round(w / img_w, 4)
                norm_h = round(h / img_h, 4)

                all_regions.append({
                    "page_number": page.page_number,
                    "pii_type": det["pii_type"], 
                    "original_text": det["text"],
                    "x": norm_x,
                    "y": norm_y,
                    "width": norm_w,
                    "height": norm_h,
                    "confidence_score": det["confidence_score"],
                    "confidence_grade": det["confidence_grade"].lower(),
                })

        total_time = round(time.perf_counter() - start_time, 3)
        print(f"완료. {len(all_regions)}개 탐지, 소요시간: {total_time}초")

        return {
            "regions": all_regions
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"message": str(e)})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
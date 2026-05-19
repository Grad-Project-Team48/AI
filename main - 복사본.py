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
            char_to_box_map = [] # 글자 인덱스가 원래 어떤 박스 번호인지 추적

            for box_idx, item in enumerate(raw_results):
                text = item["text"]
                start_char_idx = len(full_text)
                full_text += text + " "
                end_char_idx = len(full_text)
                
                # 해당 글자 길이만큼 현재 박스 번호(box_idx)를 기록
                char_to_box_map.extend([box_idx] * (end_char_idx - start_char_idx))

            # ==========================================
            # Step 2. 병렬 탐지 (Parallel Detection)
            # ==========================================
            detected_entities = [] # {"label": "", "start": 0, "end": 0, "grade": ""}

            # 2-1. 정규식 스윕
            regex_results = regex.extract_all_pii(full_text) 
            for res in regex_results:
                detected_entities.append({
                    "label": res["label"],
                    "start": res["start"],
                    "end": res["end"],
                    "grade": "HIGH",
                    "score": 0.99 # 정규식에 걸리면 99% 확신
                })

            # ==========================================
            # Step 2-2. NLP 스윕 (MEDIUM)
            # ==========================================
            t_nlp = time.perf_counter()
            nlp = get_nlp_engine()
            
            label_map = {
                "p_nm": "이름", "p_add": "상세주소", "p_acn": "계좌번호"
            }

            # 오버래핑 청크 (Sliding Window) 도입: 단어/문맥 절단 방어
            ner_raw_results = []
            chunk_size = 500
            stride = 400 # 400글자씩 전진하며 500글자를 읽음 (100글자는 겹치게)

            for i in range(0, len(full_text), stride):
                chunk = full_text[i : i + chunk_size]
                chunk_results = nlp(chunk)
                for entity in chunk_results:
                    # 청크(Chunk) 단위로 쪼개졌던 인덱스를 전체 텍스트 기준(i)으로 원상 복구
                    entity["start"] += i
                    entity["end"] += i
                    ner_raw_results.append(entity)

            for entity in ner_raw_results:
                raw_label = entity.get('entity_group') or entity.get('entity')
                score = entity['score']
                clean_word = entity.get('word', '').replace('##', '').strip()
                
                # OCR 순서 꼬임(Y축 역전)에 대비해 Threshold를 0.4으로 넉넉하게 하향
                if raw_label in label_map and score >= 0.5:

                    # 가짜 계좌번호(생년월일 등) 입구컷 후처리 로직
                    if label_map[raw_label] == "계좌번호":
                        # 특수문자(., - 등) 다 떼고 순수 숫자만 추출
                        digits_only = re.sub(r'\D', '', clean_word)
                        
                        if len(digits_only) < 8:
                            continue
                    
                    # 토크나이저 Offset 버그 보정 로직
                    actual_len = len(clean_word.replace(" ", ""))
                    sliced_text = full_text[entity["start"]:entity["end"]]
                    sliced_len = len(sliced_text.replace(" ", ""))
                    
                    compensated_end = entity["end"]
                    
                    if sliced_len < actual_len:
                        compensated_end += (actual_len - sliced_len)
                        compensated_end = min(compensated_end, len(full_text))

                    detected_entities.append({
                        "label": label_map[raw_label],
                        "word": clean_word,
                        "start": entity["start"],
                        "end": compensated_end,
                        "grade": "MEDIUM",
                        "score": float(score)
                    })
            nlp_time = time.perf_counter() - t_nlp

            # ==========================================
            # Step 2-3. label propagation
            # ==========================================
            # AI가 문맥을 통해 한 번이라도 확실하게 찾은 단어(이름 등) 수집
            propa_score = 0.6
            propagated_words = {}
            for ent in detected_entities:
                # 정규식이 아닌 NLP(MEDIUM)가 찾은 2글자 이상의 의미 있는 단어만 타겟팅
                if ent["grade"] == "MEDIUM" and "word" in ent:
                    word = ent["word"]
                    if len(word) >= 2 and word not in propagated_words:
                        propagated_words[word] = ent["label"]
            
            # 수집된 단어들을 full_text 전체에서 다시 검색하여 놓친 인덱스 강제 추가
            for word, label in propagated_words.items():
                # 정규식으로 전체 텍스트에서 해당 단어의 모든 등장 위치(Start~End)를 찾음
                for match in re.finditer(re.escape(word), full_text):
                    detected_entities.append({
                        "label": label,
                        "word": word,
                        "start": match.start(),
                        "end": match.end(),
                        "grade": "MEDIUM",
                        "score": propa_score # 전파된 엔티티의 기본 보정 점수
                    })

            # ==========================================
            # Step 3. 충돌 병합 (NMS)
            # ==========================================
            # 우선순위: 1.정규식(HIGH) > 2.시작위치 > 3.원본NER(score != 0.6) > 4.글자길이
            detected_entities.sort(
                key=lambda x: (
                    x["grade"] != "HIGH",      # 1. 정규식이 무조건 1등 (False가 0이므로 앞섬)
                    x["start"],                # 2. 텍스트 시작 인덱스 순서대로
                    x["score"] == 0.6,         # 3. 원본 NER 우선! (전파된 점수 0.6이면 True(1)가 되어 뒤로 밀림)
                    -(x["end"] - x["start"])   # 4. 위 조건이 다 똑같으면 길이가 긴 놈 우선
                )
            )
            
            final_entities = []
            for current in detected_entities:
                is_overlapping = False
                for kept in final_entities:
                    # 1. 겹치는 구간(교집합)의 시작과 끝 인덱스 계산
                    overlap_start = max(current["start"], kept["start"])
                    overlap_end = min(current["end"], kept["end"])
                    
                    # 2. 인덱스상으로 겹치는 부분이 존재한다면?
                    if overlap_start < overlap_end:
                        # 3. 겹치는 부분의 실제 텍스트를 추출
                        overlap_text = full_text[overlap_start:overlap_end]
                        
                        # 4. 핵심 방어 로직: 겹치는 텍스트가 단순 공백(띄어쓰기)이 아닐 때만 진짜 충돌로 간주
                        if overlap_text.strip() != "":
                            is_overlapping = True
                            break
                
                if not is_overlapping:
                    final_entities.append(current)

            # ==========================================
            # Step 4. 역추론 박스 병합 (Reverse Mapping & Box Merging)
            # ==========================================
            t2 = time.perf_counter()
            detections = []
            
            for ent in final_entities:
                start_idx = ent["start"]
                end_idx = ent["end"] - 1 # 마지막 글자 인덱스
                
                # 인덱스 방어 로직
                if start_idx >= len(char_to_box_map) or end_idx >= len(char_to_box_map):
                    continue
                    
                # 이 엔티티가 포함된 모든 원본 박스 번호를 가져옴 (중복 제거)
                involved_box_indices = list(set(char_to_box_map[start_idx:end_idx+1]))
                if not involved_box_indices:
                    continue 
                # 띄어쓰기(공백) 때문에 박스 인덱스가 공란인 경우 배제 로직 추가 가능
                
                # 관련된 모든 박스들의 좌표를 모아서 가장 큰 Bounding Box 생성
                all_x = []
                all_y = []
                for b_idx in involved_box_indices:
                    box_coords = raw_results[b_idx]["raw_bbox"]
                    all_x.extend([pt[0] for pt in box_coords])
                    all_y.extend([pt[1] for pt in box_coords])
                    
                merged_x_min = int(min(all_x))
                merged_y_min = int(min(all_y))
                merged_x_max = int(max(all_x))
                merged_y_max = int(max(all_y))
                
                clean_bbox = [merged_x_min, merged_y_min, merged_x_max - merged_x_min, merged_y_max - merged_y_min]
                
                # 추출된 텍스트 복원
                extracted_text = ent.get("word") if ent.get("word") else full_text[start_idx:end_idx+1]

                detections.append({
                    "box_id": f"box_{uuid.uuid4().hex[:8]}",
                    "pii_type": ent["label"],
                    "text": extracted_text.strip(),
                    "bbox": clean_bbox,
                    "confidence_score": round(ent["score"], 4),
                    "confidence_grade": ent["grade"]
                })
                
            parse_time = time.perf_counter() - t2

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
                    "height": norm_h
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
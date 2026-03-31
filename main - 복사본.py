import os
import cv2
import numpy as np
import re
import io
import uuid
import time 
from fastapi import FastAPI, UploadFile, File, Body, Query
from fastapi.responses import JSONResponse
from paddleocr import PaddleOCR
from PIL import Image
import uvicorn

# ==============================================================================
# [Step 0] 환경 설정 및 PaddleOCR 초기화
# ==============================================================================
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["FLAGS_use_mkldnn"] = "0"

SHARED_STORAGE_PATH = "./shared_media" 

app = FastAPI(title="Capstone AI Masking Engine - Phase 1 (Two-Track Architecture)")

ocr_engine = None

def get_ocr():
    global ocr_engine
    if ocr_engine is None:
        model_dir = "C:/capstone/models"

        ocr_engine = PaddleOCR(
            lang='korean', 
            use_gpu=False, 
            enable_mkldnn=False,
            # 아래 3줄을 추가해서 이미 다운받은 모델을 직접 바라보게 합니다.
            det_model_dir=f"{model_dir}/det", 
            rec_model_dir=f"{model_dir}/rec", 
            cls_model_dir=f"{model_dir}/cls",

            det_limit_side_len=1536,  
            det_db_unclip_ratio=1.8,  
            det_db_box_thresh=0.3,    
            drop_score=0.1            
        )
    return ocr_engine

# ==============================================================================
# [Step 1] 개인정보(PII) 패턴 탐지 (정규표현식)
# ==============================================================================
def detect_patterns(text):
    rrn_pattern = r'\d{6}-\d{7}'
    phone_pattern = r'01[016789]-\d{3,4}-\d{4}'
    
    if re.search(rrn_pattern, text): return "RRN"
    if re.search(phone_pattern, text): return "PHONE"
    
    return "GENERAL"

# ==============================================================================
# [Step 2] 엔진별 어댑터 (Adapter) 및 전처리
# ==============================================================================
def run_paddle_adapter(orig_img):
    """PaddleOCR 전용 흐름: 흑백/CLAHE 전처리 후 추론"""
    img_array = np.array(orig_img)
    
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(blurred)
    processed_img = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    
    ocr = get_ocr()
    ocr_results = ocr.ocr(processed_img, cls=True)
    
    standardized_results = []
    if ocr_results[0] is not None:
        for line in ocr_results[0]:
            standardized_results.append({
                "raw_bbox": line[0],          # 8점 좌표
                "text": line[1][0],           # 텍스트
                "confidence": float(line[1][1]) # 확신도
            })
    return standardized_results

def run_clova_adapter(orig_img):
    """Naver Clova 전용 흐름: 전처리 없이 원본 컬러 이미지 전송"""
    img_array = np.array(orig_img)
    # TODO: Clova API 호출 로직 구현 예정
    standardized_results = []
    return standardized_results

# ==============================================================================
# [Step 3] 메인 분석 엔드포인트
# ==============================================================================
@app.post("/api/v1/analyze-image")
async def analyze_image(
    file: UploadFile = File(None), 
    file_path: str = Body(None),
    engine: str = Query("paddle", description="사용할 OCR 엔진 ('paddle' 또는 'clova')"),
    document_id: int = Query(None, description="백엔드의 문서 고유 ID"),
    page_number: int = Query(None, description="백엔드의 페이지 번호")
):
    start_time = time.perf_counter()
    
    try:
        # 1. 이미지 로드
        if file:
            contents = await file.read()
            orig_img = Image.open(io.BytesIO(contents)).convert("RGB")
        elif file_path:
            full_path = os.path.join(SHARED_STORAGE_PATH, file_path)
            orig_img = Image.open(full_path).convert("RGB")
        else:
            return JSONResponse(status_code=400, content={"message": "이미지 데이터가 없습니다."})

        # ---------------------------------------------------------
        # 2. 엔진 분기 (라우팅) 및 표준화된 결과 획득
        # ---------------------------------------------------------
        if engine.lower() == "clova":
            raw_results = run_clova_adapter(orig_img)
        else:
            raw_results = run_paddle_adapter(orig_img)

        # ---------------------------------------------------------
        # 3. 공통 분석 로직 (DB 스키마 완벽 동기화)
        # ---------------------------------------------------------
        detections = []
        for item in raw_results:
            raw_bbox = item["raw_bbox"]
            text = item["text"]
            confidence = item["confidence"]
            
            # 절대 좌표계 변환 [x, y, w, h]
            x_coords = [point[0] for point in raw_bbox]
            y_coords = [point[1] for point in raw_bbox]
            x_min, x_max = int(min(x_coords)), int(max(x_coords))
            y_min, y_max = int(min(y_coords)), int(max(y_coords))
            w = x_max - x_min
            h = y_max - y_min
            clean_bbox = [x_min, y_min, w, h]

            # 타입 검사
            p_type = detect_patterns(text)
            
            # DB의 confidence_grade Enum(HIGH/MEDIUM/LOW) 에 맞춰서 할당
            if p_type != "GENERAL" or confidence >= 0.85:
                c_grade = "HIGH"
            elif confidence >= 0.5:
                c_grade = "MEDIUM"
            else:
                c_grade = "LOW"
            
            box_id = f"box_{uuid.uuid4().hex[:8]}" 

            # 백엔드 개인정보탐지영역 테이블 스키마에 1:1 매칭되는 JSON 포맷
            detections.append({
                "box_id": box_id,
                "pii_type": p_type,
                "text": text,
                "bbox": clean_bbox,      
                "confidence_score": round(confidence, 4),
                "confidence_grade": c_grade
            })

        end_time = time.perf_counter()
        process_time_sec = round(end_time - start_time, 3)
        print(f"[{engine.upper()}] Doc: {document_id}, Page: {page_number} 완료 | 소요 시간: {process_time_sec}초 | 객체 수: {len(detections)}개")

        # ==============================================================================
        # 4. 최종 JSON 응답
        # ==============================================================================
        return {
            "metadata": {
                "document_id": document_id,       # 백엔드가 준 문서 ID 그대로 반환
                "page_number": page_number,       # 백엔드가 준 페이지 번호 그대로 반환
                "engine_used": engine.lower(),
                "document_width": orig_img.width,
                "document_height": orig_img.height,
                "processing_time_sec": process_time_sec,
                "engine_raw_response": raw_results 
            },
            "detections": detections
        }

    except Exception as e:
        error_time = round(time.perf_counter() - start_time, 3)
        return JSONResponse(status_code=500, content={
            "message": f"Server Error: {str(e)}", 
            "document_id": document_id, 
            "page_number": page_number, 
            "failed_after_sec": error_time
        })
    
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
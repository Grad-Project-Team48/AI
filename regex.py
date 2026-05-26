import re
from datetime import datetime

# 신한은행 100~161 범위 자동 생성
shinhan_codes = [str(i) for i in range(100, 162)] + ["298", "268", "269", "155", "156", "157", "158", "159", "150", "151", "152", "153", "154", "140", "141", "142", "143", "144", "145", "146", "147", "148", "149"]

BANK_RULES = [
    {
        "name": "국민",
        "keywords": ["국민", "KB", "국민은행"],
        "rules": [
            {"len": 10, "prefix": ["0", "9"]},
            {"len": 11, "prefix": ["0"]},
            {"len": 12, "sub_start": 3, "sub_len": 2, "codes": ["01", "21", "24", "05", "04", "25", "26"]},
            {"len": 12, "sub_start": 4, "sub_len": 2, "codes": ["06", "18"]},
            {"len": 14, "sub_start": 4, "sub_len": 2, "codes": ["92", "01", "02", "25", "37", "90"]}
        ]
    },
    {
        "name": "신한",
        "keywords": ["신한", "조흥", "SH", "신한은행"],
        "rules": [
            {"len": 12, "sub_start": 0, "sub_len": 3, "codes": shinhan_codes},
            {"len": 14, "sub_start": 0, "sub_len": 3, "codes": ["560", "561", "562"]},
            {"len": 11, "sub_start": 3, "sub_len": 2, "codes": ["01","09","61","04","05","06","08","02","07","03","11","12","13","99"]},
            {"len": 13, "sub_start": 3, "sub_len": 2, "codes": ["81", "82"]},
            {"len": 14, "sub_start": 3, "sub_len": 3, "codes": ["901"]},
            {"len": 11} # 3-2-6 형태 (과목코드 제약 없음)
        ]
    },
    {
        "name": "우리",
        "keywords": ["우리", "WOORI", "우리은행"],
        "rules": [
            {"len": 13, "prefix": ["1"], "sub_start": 1, "sub_len": 3, "codes": ["006", "007", "002", "004", "003", "005"]},
            {"len": 14, "sub_start": 9, "sub_len": 2, "codes": ["18", "92", "01", "15", "02", "12", "04", "03", "13"]},
            {"len": 11, "sub_start": 3, "sub_len": 2, "codes": ["05", "06", "07", "08", "02", "01", "04"]},
            {"len": 12, "sub_start": 3, "sub_len": 2, "codes": ["01", "21", "24", "05", "04", "25", "09"]}
        ]
    },
    {
        "name": "하나",
        "keywords": ["하나", "외환", "HANA", "KEB", "하나은행"],
        "rules": [
            {"len": 11, "sub_start": 3, "sub_len": 2, "codes": ["13", "33", "18", "38", "19", "39", "26", "11", "22"]},
            {"len": 12, "sub_start": 0, "sub_len": 3, "codes": ["611", "610", "620", "600", "601", "630", "621", "631"]},
            {"len": 14, "sub_start": 12, "sub_len": 2, "codes": ["05", "07", "08", "02", "01", "04", "94", "37", "60"]}
        ]
    },
    {
        "name": "농협",
        "keywords": ["농협", "NH", "중앙회", "지역농협", "단위농협", "축협"],
        "rules": [
            {"len": 11, "sub_start": 3, "sub_len": 2, "codes": ["01","02","12","06","05","17","04","10","14","21","24","34","45","47","49","59","80","28","31","43","46","79","81","86","87","88"]},
            {"len": 12, "sub_start": 4, "sub_len": 2, "codes": ["01","02","12","06","05","17","04","10","14","21","24","34","45","47","49","59","80","28","31","43","46","79","81","86","87","88"]},
            {"len": 13, "sub_start": 0, "sub_len": 3, "codes": ["301","302","312","306","305","317","304","310","314","321","324","334","345","347","349","359","380","028","031","043","046","079","081","086","087","088"], "suffix_in": ["1", "2"]},
            {"len": 13, "sub_start": 0, "sub_len": 3, "codes": ["351","352","356","355","354","360","384","394","398","028"], "suffix_in": ["3", "4", "5"]},
            {"len": 14, "sub_start": 6, "sub_len": 2, "codes": ["64", "65", "51", "52", "56", "55", "66", "67"]},
            {"len": 14, "sub_start": 0, "sub_len": 3, "codes": ["790", "791", "792"]}
        ]
    },
    {
        "name": "기업",
        "keywords": ["기업", "IBK", "기업은행"],
        "rules": [
            {"len": 10},
            {"len": 11},
            {"len": 12, "sub_start": 3, "sub_len": 2, "codes": ["01","02","03","13","07","06","04"]},
            {"len": 14, "sub_start": 9, "sub_len": 2, "codes": ["01","02","03","13","07","06","04"]}
        ]
    },
    {
        "name": "카카오뱅크",
        "keywords": ["카카오", "카뱅", "KAKAO"],
        "rules": [{"len": 13}]
    },
    {
        "name": "토스뱅크",
        "keywords": ["토스", "TOSS"],
        "rules": [
            {"len": 12, "sub_start": 0, "sub_len": 3, "codes": ["100", "150"]},
            {"len": 12, "prefix": ["17", "19"]}
        ]
    }
]

def is_valid_rrn(text: str) -> bool:
    """
    주민등록번호(내/외국인) 정규식 + 유효성(날짜, 체크섬) 검증 함수
    """
    # 앞뒤 숫자 경계선 추가 (?<!\d), (?!\d)
    pattern = re.compile(r"(?<!\d)(\d{6})[-\s]?([1-8]\d{6})(?!\d)")
    match = pattern.search(text)
    
    if not match:
        return False
        
    front, back = match.group(1), match.group(2)
    seventh = int(back[0])

    try:
        yy, mm, dd = int(front[:2]), int(front[2:4]), int(front[4:6])
        year = (1900 if seventh in (1, 2, 5, 6) else 2000) + yy
        birth = datetime(year, mm, dd)
    except ValueError:
        return False  

    if birth >= datetime(2020, 10, 1):
        return True

    digits = [int(c) for c in (front + back)]
    weights = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
    s = sum(d * w for d, w in zip(digits[:12], weights))
    
    if seventh in (1, 2, 3, 4):
        checksum = (11 - (s % 11)) % 10
    else:
        checksum = ((11 - (s % 11)) % 10 + 2) % 10
        
    return checksum == digits[12]


def is_valid_phone(text: str) -> bool:
    """
    휴대전화번호 정규식 + 실무형 검증 로직 (OCR 친화적, 골드번호 허용)
    """
    # [-\.\s]? -> [-\.\s]{0,2} 로 변경하여 "- " 처럼 2개가 겹친 구분자 허용
    pattern = re.compile(
        r"(?<!\d)(?:(?:01[016789][-\.\s]{0,2}\d{3,4}[-\.\s]{0,2}\d{4})|(?:\+82[-\.\s]{0,2}1[016789][-\.\s]{0,2}\d{3,4}[-\.\s]{0,2}\d{4}))(?!\d)"
    )
    
    match = pattern.search(text)
    if not match:
        return False
        
    raw = match.group(0)
    digits_only = re.sub(r"\D", "", raw)
    
    if digits_only.startswith("82") and len(digits_only) > 10:
        digits_only = "0" + digits_only[2:]
        
    if not (digits_only.startswith("01") and len(digits_only) in (10, 11)):
        return False
        
    tail = digits_only[3:] 
    if tail in ("0000000", "00000000", "11111111", "99999999"):
        return False
        
    return True

def is_valid_email(text: str) -> bool:
    """
    이메일 정규식: OCR 강제 띄어쓰기(박스 분리) 완벽 대비
    예: "hyunu @ gmail . com" 도 하나로 합쳐서 잡아냄
    """
    pattern = re.compile(r"[a-zA-Z0-9._%+-]+\s*@\s*[a-zA-Z0-9.-]+\s*\.\s*[a-zA-Z]{2,}")
    return bool(pattern.search(text))

def is_valid_passport(text: str) -> bool:
    """
    여권번호 정규식: 구형(영문2+숫자7) 및 신형/여행증명서(영문1+숫자8) 완벽 통합
    """
    # 1. 앞뒤로 다른 영문이나 숫자가 붙어있지 않은 독립된 문자열만 허용
    # 신형(M,S,R,G,D,T + 숫자 8) OR 구형(영문 아무거나 2 + 숫자 7)
    pattern = re.compile(
        r"(?<![A-Za-z0-9])(?:[MSRGDTmsrgdt]\d{8}|[A-Za-z]{2}\d{7})(?![A-Za-z0-9])"
    )
    
    match = pattern.search(text)
    if not match:
        return False
        
    raw = match.group(0).upper() # 검사를 위해 대문자로 통일
    
    # 2. 일련번호가 모두 0인 가짜 데이터 배제 (신형/구형 모두 적용)
    if raw.endswith("0000000") or raw.endswith("00000000"):
        return False
        
    return True

def is_valid_address(text: str) -> bool:
    """
    주소 정규식 (Strict Mode)
    """
    pattern = re.compile(
        r"(([가-힣]+(시|도)|서울|인천|대전|광주|대구|울산|부산|제주|세종|경기|강원|충북|충남|전북|전남|경북|경남)\s*" 
        r"[가-힣]+(시|군|구)\s*"                                 
        r"[가-힣0-9\s]+(읍|면|동|리|로|길|가)\s*"                     
        r"\d{1,4}(?:-\d{1,4})?)"                               
    )
    
    match = pattern.search(text)
    
    if match and len(match.group(0)) >= 8:
        return True
        
    return False

def is_valid_ip(text: str) -> bool:
    """
    IP 주소 (IPv4) 정규식 (Strict Mode)
    - 0~255 범위 내의 숫자 4개가 점(.)으로 연결된 경우만 허용.
    - 버전 번호(v1.2.3.4)나 목차(1.2.3.4.)는 경계선(Boundary) 조건으로 걸러냄.
    """
    # 0~255를 나타내는 정규식 블록
    octet = r"(25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
    
    # 앞뒤로 알파벳이나 다른 마침표가 없어야 함 (버전명, 연달아 나온 목차 배제)
    # 4개의 octet이 3개의 마침표로 연결됨
    pattern = re.compile(
        rf"(?<![a-zA-Z0-9\.]){octet}\.{octet}\.{octet}\.{octet}(?![a-zA-Z0-9\.])"
    )
    
    return bool(pattern.search(text))

def is_valid_birth(text: str) -> bool:
    """ 생년월일 """

    pattern = re.compile(r"(?<!\d)(\d{4})([.\-\s,]+)(\d{1,2})([.\-\s,]+)(\d{1,2})(?!\d)")
    
    match = pattern.search(text)
    if not match:
        return False
    
    y_str, sep1, m_str, sep2, d_str = match.groups()
    
    try:
        year = int(y_str)
        month = int(m_str)
        day = int(d_str)
        
        # 실제 존재하는 날짜인지 검증 (예: 2024-02-30 등 차단)
        datetime(year, month, day)
        return True
        
    except ValueError:
        return False

def get_dynamic_keywords(clean_number: str) -> dict:
    acc_len = len(clean_number)
    matched_keywords = []

    for bank in BANK_RULES:
        for rule in bank["rules"]:
            if rule["len"] != acc_len:
                continue 
            
            is_match = True
            if "prefix" in rule and not clean_number.startswith(tuple(rule["prefix"])):
                is_match = False
            if is_match and "sub_start" in rule:
                start = rule["sub_start"]
                code = clean_number[start : start + rule["sub_len"]]
                if code not in rule["codes"]:
                    is_match = False
            if is_match and "suffix_in" in rule and clean_number[-1] not in rule["suffix_in"]:
                is_match = False
                    
            if is_match:
                matched_keywords.extend(bank["keywords"])
                break

    if matched_keywords:
        return {
            "specific": list(set(matched_keywords)),  # 예: ["농협", "NH", "단위농협"]
            "general": ["계좌", "은행", "입금", "출금", "송금", "예금주"]
        }
    else:
        # 매칭되는 은행이 없으면 특정 키워드는 비워두고, 범용 키워드만 넓게 줌
        return {
            "specific": [], 
            "general": ["계좌", "은행", "입금", "출금", "송금", "예금주", "통장", "정산", "납부"]
        }
    
def is_obviously_not_account(clean_digits: str) -> bool:
    """
    계좌번호로 오해받기 쉬운 고객센터/해외/상담 전화번호 패턴을 원천 차단합니다.
    """
    # 1. 대표번호 (15xx, 16xx, 18xx 등 8자리)
    if len(clean_digits) == 8 and clean_digits[:2] in ("15", "16", "18", "19"):
        return True
    
    # 2. 수신자부담 (080)
    if clean_digits.startswith("080") and len(clean_digits) in (9, 10):
        return True
    
    # 3. 국가번호 포함 유선전화 (82-2-..., 82-10-...)
    if clean_digits.startswith("822") or clean_digits.startswith("821"):
        return True
        
    return False

def extract_all_pii(full_text: str):
    """
    Track 1(Strict)과 Track 2(Loose)를 분리하여 스윕합니다.
    - needs_2d_check가 True인 데이터는 main.py에서 물리적 거리(BBox) 검증을 받습니다.
    """
    results = []
    
    # 모든 Track 1(확실한 PII)이 차지한 영토를 기록 (Cross-collision 완벽 차단)
    global_strict_spans = []

    # =========================================================
    # [1] 이메일 & IP 주소 (가장 뚜렷한 포맷 먼저 선점)
    # =========================================================
    email_strict_pat = re.compile(r"[a-zA-Z0-9._%+-]+\s*@\s*[a-zA-Z0-9.-]+\s*\.\s*[a-zA-Z]{2,}")
    email_masked_pat = re.compile(r"[a-zA-Z0-9._%+\-*●xX]+\s*@\s*[a-zA-Z0-9.\-*●xX]+\s*\.\s*[a-zA-Z*●xX]{2,}")
    
    for m in email_strict_pat.finditer(full_text):
        results.append({"label": "이메일", "start": m.start(), "end": m.end(), "needs_2d_check": False})
        global_strict_spans.append(m.span())
        
    for m in email_masked_pat.finditer(full_text):
        if not any(max(s, m.start()) < min(e, m.end()) for s, e in global_strict_spans):
            results.append({
                "label": "이메일", "start": m.start(), "end": m.end(), "needs_2d_check": True,
                "target_keywords": {"specific": [], "general": ["이메일", "E-mail", "Email", "메일", "전자우편"]}
            })

    octet = r"(25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
    ip_strict_pat = re.compile(rf"(?<![a-zA-Z0-9\.]){octet}\.{octet}\.{octet}\.{octet}(?![a-zA-Z0-9\.])")
    ip_loose_pat = re.compile(r"(?<![\w\.])[0-9lOI]{1,3}\.[0-9lOI]{1,3}\.[*●xX0-9lOI]{1,3}\.[*●xX0-9lOI]{1,3}(?![\w\.])")
    
    for m in ip_strict_pat.finditer(full_text):
        if is_valid_ip(m.group(0)):
            results.append({"label": "IP주소", "start": m.start(), "end": m.end(), "needs_2d_check": False})
            global_strict_spans.append(m.span())
            
    for m in ip_loose_pat.finditer(full_text):
        if not any(max(s, m.start()) < min(e, m.end()) for s, e in global_strict_spans):
            results.append({
                "label": "IP주소", "start": m.start(), "end": m.end(), "needs_2d_check": True,
                "target_keywords": {"specific": [], "general": ["IP", "아이피", "접속", "로그", "네트워크"]}
            })

    # =========================================================
    # [2] 주민등록번호
    # =========================================================
    rrn_strict_pat = re.compile(r"(?<!\d)(\d{6})[-\s]?([1-8]\d{6})(?!\d)")
    rrn_loose_pat = re.compile(r"(?<![a-zA-Z0-9])(\d{2}[0-1]\d[0-3]\d)[-\s]?([A-Za-z1-8][A-Za-z0-9]{6})(?![a-zA-Z0-9])")
    rrn_masked_pat = re.compile(r"(?<!\d)(\d{2}[0-1]\d[0-3]\d)[-\.\s]?([1-8][*●xX]{6})")

    for m in rrn_strict_pat.finditer(full_text):
        if is_valid_rrn(m.group(0)):
            results.append({"label": "주민등록번호", "start": m.start(), "end": m.end(), "needs_2d_check": False})
            global_strict_spans.append(m.span())
            
    for m in rrn_loose_pat.finditer(full_text):
        if not any(max(s, m.start()) < min(e, m.end()) for s, e in global_strict_spans):
            results.append({
                "label": "주민등록번호", "start": m.start(), "end": m.end(), "needs_2d_check": True, 
                "target_keywords": {"specific": [], "general": ["주민", "등록번호", "주민등록번호", "주민번호", "RRN"]}
            })
            
    for m in rrn_masked_pat.finditer(full_text):
        if not any(max(s, m.start()) < min(e, m.end()) for s, e in global_strict_spans):
            results.append({
                "label": "주민등록번호", "start": m.start(), "end": m.end(), "needs_2d_check": True, 
                "target_keywords": {"specific": [], "general": ["주민", "등록번호", "주민등록번호", "주민번호", "RRN"]}
            })

    # =========================================================
    # [3] 휴대전화번호
    # =========================================================
    # 1. 휴대전화 (엄격/느슨) - 구분자 2개까지 허용
    phone_strict_pat = re.compile(r"(?<!\d)(?:(?:01[016789][-\.\s]{0,2}\d{3,4}[-\.\s]{0,2}\d{4})|(?:\+82[-\.\s]{0,2}1[016789][-\.\s]{0,2}\d{3,4}[-\.\s]{0,2}\d{4}))(?!\d)")
    phone_loose_pat = re.compile(r"(?<![a-zA-Z0-9])(?:[O0][l1I][O0][-\.\s]{0,2}[A-Za-z0-9]{3,4}[-\.\s]{0,2}[A-Za-z0-9]{4})(?![a-zA-Z0-9])")

    # 2. 일반 전화번호 (유선전화, 인터넷전화) 추가
    # 02, 031~064, 070, 050 등. (일반 전화는 숫자만 연속되면 날짜/사번과 헷갈리므로 구분자 {1,2}를 필수로 요구함)
    landline_pat = re.compile(r"(?<!\d)(?:02|0[3-9][0-9])[-\.\s]{1,2}\d{3,4}[-\.\s]{1,2}\d{4}(?!\d)")

    # 탐지 실행
    global_strict_spans = []

    # (1) 휴대전화 (엄격)
    for m in phone_strict_pat.finditer(full_text):
        if is_valid_phone(m.group(0)):
            results.append({"label": "전화번호", "start": m.start(), "end": m.end(), "needs_2d_check": False})
            global_strict_spans.append(m.span())

    # (2) 휴대전화 (느슨 - OCR 오인식 대응)
    for m in phone_loose_pat.finditer(full_text):
        if not any(max(s, m.start()) < min(e, m.end()) for s, e in global_strict_spans):
            results.append({
                "label": "전화번호", "start": m.start(), "end": m.end(), "needs_2d_check": True,
                "target_keywords": {"specific": [], "general": ["전화", "휴대폰", "연락처", "H.P", "핸드폰"]}
            })

    # (3) 일반 전화번호 (02, 031 등)
    for m in landline_pat.finditer(full_text):
        if not any(max(s, m.start()) < min(e, m.end()) for s, e in global_strict_spans):
            results.append({
                "label": "전화번호", "start": m.start(), "end": m.end(), 
                # 일반전화는 사번/문서번호와 헷갈릴 수 있으므로 2D 문맥 검증을 태우는 것이 안전합니다.
                "needs_2d_check": True, 
                "target_keywords": {"specific": [], "general": ["전화", "연락처", "TEL"]}
            })

    # =========================================================
    # [4] 여권번호
    # =========================================================
    passport_strict_pat = re.compile(r"(?<![A-Za-z0-9])(?:[MSRGDTmsrgdt]\d{8}|[A-Za-z]{2}\d{7})(?![A-Za-z0-9])")
    passport_loose_pat = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{1,2}[0-9lOI*●xX]{7,8}(?![A-Za-z0-9])")
    
    for m in passport_strict_pat.finditer(full_text):
        if is_valid_passport(m.group(0)):
            results.append({"label": "여권번호", "start": m.start(), "end": m.end(), "needs_2d_check": False})
            global_strict_spans.append(m.span())
            
    for m in passport_loose_pat.finditer(full_text):
        if not any(max(s, m.start()) < min(e, m.end()) for s, e in global_strict_spans):
            results.append({
                "label": "여권번호", "start": m.start(), "end": m.end(), "needs_2d_check": True,
                "target_keywords": {"specific": [], "general": ["여권", "Passport", "여권번호", "PP", "PASS"]}
            })

    # =========================================================
    # [5] 생년월일
    # =========================================================
    birth_strict_pat = re.compile(r"(?<!\d)(\d{4})([.\-\s,]+)(\d{1,2})([.\-\s,]+)(\d{1,2})(?!\d)")
    birth_loose_pat = re.compile(r"(?<!\d)(?:\d{2}[0-1]\d[0-3]\d|\d{4}[.\-\s,]+\d{1,2}[.\-\s,]+[*●xX]{1,2})(?!\d)")
    
    for m in birth_strict_pat.finditer(full_text):
        if is_valid_birth(m.group(0)):
            results.append({"label": "생년월일", "start": m.start(), "end": m.end(), "needs_2d_check": False})
            global_strict_spans.append(m.span())
            
    for m in birth_loose_pat.finditer(full_text):
        if not any(max(s, m.start()) < min(e, m.end()) for s, e in global_strict_spans):
            results.append({
                "label": "생년월일", "start": m.start(), "end": m.end(), "needs_2d_check": True,
                "target_keywords": {"specific": [], "general": ["생년월일", "생일", "출생", "DOB", "나이", "연령"]}
            })

    # =========================================================
    # [6] 상세주소
    # =========================================================
    addr_strict_pat = re.compile(
        r"(([가-힣]+(시|도)|서울|인천|대전|광주|대구|울산|부산|제주|세종|경기|강원|충북|충남|전북|전남|경북|경남)\s*" 
        r"[가-힣]+(시|군|구)\s*"                                 
        r"[가-힣0-9\s]+(읍|면|동|리|로|길|가)\s*"                     
        r"\d{1,4}(?:-\d{1,4})?)"
    )
    addr_loose_pat = re.compile(r"[가-힣]+(시|군|구)\s+[가-힣0-9\s]+(읍|면|동|리|로|길|가)\s+[*●xX\d-]+")
    
    for m in addr_strict_pat.finditer(full_text):
        if is_valid_address(m.group(0)):
            results.append({"label": "상세주소", "start": m.start(), "end": m.end(), "needs_2d_check": False})
            global_strict_spans.append(m.span())
            
    for m in addr_loose_pat.finditer(full_text):
        if not any(max(s, m.start()) < min(e, m.end()) for s, e in global_strict_spans):
            results.append({
                "label": "상세주소", "start": m.start(), "end": m.end(), "needs_2d_check": True,
                "target_keywords": {"specific": [], "general": ["주소", "거주지", "자택", "소재지", "위치"]}
            })

    # =========================================================
    # [7] 계좌번호 (가장 마지막에 투망을 던져 남은 숫자 덩어리 수집)
    # =========================================================
    # 8자리부터 토스 14자리 가상계좌까지 포괄
    bank_loose_pat = re.compile(r"(?<![\d*●xX])(?:[\d*●xX][\s\-\.]*){8,14}(?![\d*●xX])")
    
    for m in bank_loose_pat.finditer(full_text):
        # 이미 주민번호, 휴대전화 등 명확한 PII로 잡힌건 피해감
        if not any(max(s, m.start()) < min(e, m.end()) for s, e in global_strict_spans):
            clean_digits = re.sub(r"[\D*●xX]", "", m.group(0))
            
            if is_obviously_not_account(clean_digits):
                continue

            target_kw = get_dynamic_keywords(clean_digits) 
            
            results.append({
                "label": "계좌번호", "start": m.start(), "end": m.end(),
                "needs_2d_check": True, 
                "target_keywords": target_kw
            })

    return results
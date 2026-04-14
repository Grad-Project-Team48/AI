import re
from datetime import datetime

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
    # +82 뒤에 하이픈/마침표 구분자 허용: \+82[-\.\s]?
    pattern = re.compile(
        r"(?<!\d)(?:(?:01[016789][-\.\s]?\d{3,4}[-\.\s]?\d{4})|(?:\+82[-\.\s]?1[016789][-\.\s]?\d{3,4}[-\.\s]?\d{4}))(?!\d)"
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

def is_valid_bank_account(text: str) -> bool:
    # [-\.] 앞뒤로 \s*(공백 0개 이상)을 추가하여, OCR 박스 분리로 인한 띄어쓰기 극복
    # 예: "0248- 1357- 2581" 도 완벽하게 하나로 잡음
    bank_patterns = [
        r"(?<!\d)\d{3}\s*[-\.]\s*\d{3}\s*[-\.]\s*\d{6}(?!\d)",       # 신한 등
        r"(?<!\d)\d{4,6}\s*[-\.]\s*\d{2}\s*[-\.]\s*\d{6,7}(?!\d)",   # 국민, 카카오 등
        r"(?<!\d)\d{4}\s*[-\.]\s*\d{3}\s*[-\.]\s*\d{6}(?!\d)",       # 우리 등
        r"(?<!\d)\d{3}\s*[-\.]\s*\d{6}\s*[-\.]\s*\d{2,5}(?!\d)",     # 하나 등
        r"(?<!\d)\d{3}\s*[-\.]\s*\d{4}\s*[-\.]\s*\d{4}\s*[-\.]\s*\d{2}(?!\d)", # 농협 등
        r"(?<!\d)\d{4}\s*[-\.]\s*\d{4}\s*[-\.]\s*\d{4}(?!\d)"        # 토스뱅크 등
    ]
    
    for pat in bank_patterns:
        if re.search(pat, text):
            return True
            
    return False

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

def extract_all_pii(full_text: str):
    """
    전체 텍스트(full_text)에서 모든 정규식 패턴을 스윕(Sweep)하여 
    PII의 라벨과 위치(start, end)를 리스트로 반환합니다.
    """
    results = []
    
    # 0. 생년월일
    birth_pat = re.compile(r"(?<!\d)(\d{4})([.\-\s,]+)(\d{1,2})([.\-\s,]+)(\d{1,2})(?!\d)")
    for m in birth_pat.finditer(full_text):
        if is_valid_birth(m.group(0)):
            results.append({"label": "생년월일", "start": m.start(), "end": m.end()})
            
    # 1. 이메일
    email_pat = re.compile(r"[a-zA-Z0-9._%+-]+\s*@\s*[a-zA-Z0-9.-]+\s*\.\s*[a-zA-Z]{2,}")
    for m in email_pat.finditer(full_text):
        results.append({"label": "이메일", "start": m.start(), "end": m.end()})
        
    # 2. 휴대전화번호
    phone_pat = re.compile(r"(?<!\d)(?:(?:01[016789][-\.\s]?\d{3,4}[-\.\s]?\d{4})|(?:\+82[-\.\s]?1[016789][-\.\s]?\d{3,4}[-\.\s]?\d{4}))(?!\d)")
    for m in phone_pat.finditer(full_text):
        if is_valid_phone(m.group(0)):
            results.append({"label": "휴대전화번호", "start": m.start(), "end": m.end()})

    # 3. 주민등록번호
    rrn_pat = re.compile(r"(?<!\d)(\d{6})[-\s]?([1-8]\d{6})(?!\d)")
    for m in rrn_pat.finditer(full_text):
        if is_valid_rrn(m.group(0)):
            results.append({"label": "주민등록번호", "start": m.start(), "end": m.end()})

    # 4. 여권번호
    passport_pat = re.compile(r"(?<![A-Za-z0-9])(?:[MSRGDTmsrgdt]\d{8}|[A-Za-z]{2}\d{7})(?![A-Za-z0-9])")
    for m in passport_pat.finditer(full_text):
        if is_valid_passport(m.group(0)):
            results.append({"label": "여권번호", "start": m.start(), "end": m.end()})

    # 5. 계좌번호 (여러 패턴을 순회하며 검색)
    bank_patterns = [
        r"(?<!\d)\d{3}\s*[-\.]\s*\d{3}\s*[-\.]\s*\d{6}(?!\d)",       # 신한 등
        r"(?<!\d)\d{4,6}\s*[-\.]\s*\d{2}\s*[-\.]\s*\d{6,7}(?!\d)",   # 국민, 카카오 등
        r"(?<!\d)\d{4}\s*[-\.]\s*\d{3}\s*[-\.]\s*\d{6}(?!\d)",       # 우리 등
        r"(?<!\d)\d{3}\s*[-\.]\s*\d{6}\s*[-\.]\s*\d{2,5}(?!\d)",     # 하나 등
        r"(?<!\d)\d{3}\s*[-\.]\s*\d{4}\s*[-\.]\s*\d{4}\s*[-\.]\s*\d{2}(?!\d)", # 농협 등
        r"(?<!\d)\d{4}\s*[-\.]\s*\d{4}\s*[-\.]\s*\d{4}(?!\d)"        # 토스뱅크 등
    ]
    for pat in bank_patterns:
        for m in re.finditer(pat, full_text):
            if is_valid_bank_account(m.group(0)):
                results.append({"label": "계좌번호", "start": m.start(), "end": m.end()})

    # 6. 상세주소
    addr_pat = re.compile(
        r"(([가-힣]+(시|도)|서울|인천|대전|광주|대구|울산|부산|제주|세종|경기|강원|충북|충남|전북|전남|경북|경남)\s*" 
        r"[가-힣]+(시|군|구)\s*"                                 
        r"[가-힣0-9\s]+(읍|면|동|리|로|길|가)\s*"                     
        r"\d{1,4}(?:-\d{1,4})?)"
    )
    for m in addr_pat.finditer(full_text):
        if is_valid_address(m.group(0)):
            results.append({"label": "상세주소", "start": m.start(), "end": m.end()})

    # 7. IP 주소
    octet = r"(25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
    ip_pat = re.compile(rf"(?<![a-zA-Z0-9\.]){octet}\.{octet}\.{octet}\.{octet}(?![a-zA-Z0-9\.])")
    for m in ip_pat.finditer(full_text):
        if is_valid_ip(m.group(0)):
            results.append({"label": "IP주소", "start": m.start(), "end": m.end()})

    return results
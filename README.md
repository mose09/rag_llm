# PDF 질의응답 시스템

폐쇄망 환경에서 동작하는 PDF 질의응답 시스템입니다. 랭체인과 Ollama를 활용하여 PDF 문서를 임베딩하고 AI 기반 질의응답을 제공합니다.

## 🚀 시스템 개요

- **목적**: 랭체인을 활용한 폐쇄망 환경에서 PDF 파일을 임베딩하여 질의응답을 받을 수 있는 시스템
- **아키텍처**: React 프론트엔드 + FastAPI 백엔드 + Ollama LLM 서버 + FAISS 벡터 DB

## 🛠️ 기술 스택

### 백엔드 (Python FastAPI)
- **FastAPI**: 웹 프레임워크
- **LangChain**: 문서 처리 및 임베딩
- **FAISS**: 벡터 데이터베이스
- **PyMuPDF**: PDF 텍스트 추출
- **Tesseract**: OCR 처리
- **Ollama**: LLM 서버 통신

### 프론트엔드 (React)
- **React**: 사용자 인터페이스
- **Ant Design**: UI 컴포넌트
- **Recharts**: 데이터 시각화
- **Axios**: HTTP 통신

### LLM 서버
- **Ollama**: 로컬 LLM 서버 (10.250.141.23:11434)
- **모델**: orieg/gemma3-tools:27b
- **임베딩 모델**: hf.co/Qwen/Qwen3-Embedding-8B-GGUF:Q4_K_M

## 📁 프로젝트 구조

```
project/
├── backend/
│   ├── main.py                 # FastAPI 메인 애플리케이션
│   ├── requirements.txt        # Python 의존성
│   ├── uploads/                # 업로드된 PDF 파일 저장
│   ├── vector_index/           # FAISS 벡터 인덱스 및 메타데이터
│   └── services/
│       ├── __init__.py
│       ├── file_upload_service.py  # 파일 업로드 및 임베딩
│       ├── qa_service.py           # 질의응답 처리
│       ├── monitoring_service.py   # 모니터링
│       └── image_processing_service.py # 이미지 처리
├── frontend/
│   ├── package.json            # Node.js 의존성
│   ├── public/
│   │   └── index.html
│   └── src/
│       ├── App.js              # 메인 앱 컴포넌트
│       ├── App.css
│       ├── index.js
│       ├── index.css
│       ├── components/
│       │   └── Navigation.js   # 네비게이션
│       └── pages/
│           ├── Monitoring.js   # 모니터링 페이지
│           ├── FileUpload.js   # 파일 업로드 페이지
│           ├── QAPage.js       # 질의응답 페이지
│           └── ImageGallery.js # 이미지 갤러리 페이지
├── README.md
├── start_backend.sh
└── start_frontend.sh
```

## 🚀 시작하기

### 사전 요구사항

1. **Python 3.8+**
2. **Node.js 16+**
3. **Ollama 서버** (10.250.141.23:11434)
4. **Tesseract OCR**

### 설치 및 실행

#### 1. 백엔드 서버 시작

```bash
# 스크립트 실행 권한 확인
chmod +x start_backend.sh

# 백엔드 서버 시작
./start_backend.sh
```

또는 수동으로:

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
mkdir -p uploads vector_index
python main.py
```

#### 2. 프론트엔드 서버 시작

새 터미널에서:

```bash
# 스크립트 실행 권한 확인
chmod +x start_frontend.sh

# 프론트엔드 서버 시작
./start_frontend.sh
```

또는 수동으로:

```bash
cd frontend
npm install
npm start
```

### 3. 접속

- **프론트엔드**: http://localhost:3000
- **백엔드 API**: http://localhost:8000
- **API 문서**: http://localhost:8000/docs

## 🔧 환경 설정

### 백엔드 환경 변수

백엔드 디렉토리에 `.env` 파일을 생성하여 환경 변수를 설정할 수 있습니다:

```env
# Ollama 설정
OLLAMA_BASE_URL=http://10.250.141.23:11434
LLM_MODEL=orieg/gemma3-tools:27b
EMBEDDING_MODEL=hf.co/Qwen/Qwen3-Embedding-8B-GGUF:Q4_K_M

# 업로드 설정
MAX_FILE_SIZE=10485760  # 10MB
UPLOAD_DIR=uploads
VECTOR_INDEX_DIR=vector_index

# OCR 설정
TESSERACT_CONFIG=--oem 3 --psm 6 -l eng+kor
```

## 📋 주요 기능

### 1. 파일 업로드
- PDF 파일 업로드 (최대 10MB)
- 자동 텍스트 추출 및 요구사항 단위 분할
- 이미지 추출 및 OCR 처리
- FAISS 벡터 인덱스 생성

### 2. 질의응답
- 키워드 기반 필터링
- 요구사항 ID 직접 검색 (SFR-051, ECR-001 등)
- 유사도 기반 문서 검색
- 컨텍스트 길이 제한 (최대 8000자)
- 재시도 로직 (최대 3회)

### 3. 모니터링
- 시스템 리소스 모니터링 (CPU, 메모리, 디스크)
- 파일 업로드 통계
- 벡터 DB 정보
- LLM 서버 상태 확인

### 4. 이미지 처리
- PDF 이미지 추출
- 이미지 타입 분류 (표, 다이어그램, 그래프, 캡처)
- OCR 텍스트 추출 (한글+영어)
- 이미지 캡션 생성

## 🔗 API 엔드포인트

### 파일 관리
- `POST /upload` - PDF 파일 업로드 및 임베딩
- `GET /files` - 업로드된 파일 목록 조회
- `GET /file-chunks` - 특정 파일의 청크 리스트 반환
- `POST /reset-vector-db` - 벡터 DB 초기화
- `POST /delete-all-files` - 업로드된 파일 전체 삭제

### 질의응답
- `GET /qa` - 질의응답 처리 (GET 방식)
- `POST /qa` - 질의응답 처리 (POST 방식)

### 모니터링
- `GET /monitoring` - 시스템 모니터링 데이터 조회

### 이미지 처리
- `GET /images/{filename}` - 파일의 모든 이미지 정보 조회
- `GET /images` - 모든 파일의 이미지 정보 조회
- `GET /image-preview/{filename}` - 이미지 미리보기 URL 생성

## 🛡️ 보안 고려사항

- 폐쇄망 환경에서 동작하도록 설계
- 파일 업로드 크기 제한 (10MB)
- PDF 파일 형식 검증
- CORS 설정으로 안전한 통신

## 🐛 문제 해결

### 일반적인 문제

1. **Ollama 서버 연결 실패**
   - 서버 주소 확인: `http://10.250.141.23:11434`
   - 네트워크 연결 상태 확인
   - 필요한 모델 설치 확인

2. **OCR 처리 실패**
   - Tesseract 설치 확인: `tesseract --version`
   - 한글 언어 팩 설치 확인
   - 이미지 품질 확인

3. **메모리 부족**
   - 시스템 리소스 모니터링
   - 대용량 파일 분할 처리
   - 벡터 인덱스 정리

### 로그 확인

```bash
# 백엔드 로그
tail -f backend/logs/app.log

# 프론트엔드 로그
# 브라우저 개발자 도구 Console 탭 확인
```

## 📄 라이센스

이 프로젝트는 MIT 라이센스 하에 배포됩니다.

## 🤝 기여

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📞 지원

문제가 발생하거나 질문이 있으시면 Issue를 생성해주세요.

---

**PDF 질의응답 시스템 v1.0.0** - 2024년 제작 
## 🔧 설정 관리 (Configuration Management)

### 환경 변수 설정
1. `.env.example`을 복사하여 `.env` 파일 생성:
```bash
cp backend/.env.example backend/.env
```

2. `.env` 파일에서 환경에 맞게 값 수정:
```bash
# 서버 설정
BACKEND_HOST=0.0.0.0
BACKEND_PORT=8000

# Ollama LLM 서버 설정  
OLLAMA_BASE_URL=http://10.250.141.23:11434
LLM_MODEL=orieg/gemma3-tools:27b

# 성능 설정
MAX_RETRIES=3
MAX_CONTEXT_LENGTH=8000
```

### 환경별 설정
- **개발환경**: `ENVIRONMENT=development`
- **운영환경**: `ENVIRONMENT=production`  
- **테스트환경**: `ENVIRONMENT=testing`

### 주요 설정 항목
- **서버 설정**: 호스트, 포트, CORS 설정
- **Ollama 설정**: LLM 서버 URL, 모델명
- **성능 설정**: 재시도 횟수, 타임아웃, 컨텍스트 길이
- **저장소 설정**: 업로드 디렉토리, 벡터 인덱스 디렉토리
- **로깅 설정**: 로그 레벨, 로그 파일 경로


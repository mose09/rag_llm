#!/bin/bash

# PDF 질의응답 시스템 백엔드 시작 스크립트 (Python 3.13)

echo "=== PDF 질의응답 시스템 백엔드 시작 (Python 3.13) ==="

# 현재 디렉토리 확인
echo "현재 디렉토리: $(pwd)"

# Python 3.13 가상환경 확인 및 생성
if [ ! -d "venv" ]; then
    echo "Python 3.13 가상환경을 생성합니다..."
    /usr/local/bin/python3 -m venv venv
fi

# 가상환경 활성화
echo "Python 3.13 가상환경을 활성화합니다..."
source venv/bin/activate

# Python 버전 확인
echo "사용 중인 Python 버전: $(python --version)"

# 의존성 설치 (필요시에만)
if [ ! -f "venv/.dependencies_installed" ]; then
    echo "의존성을 설치합니다..."
    pip install --upgrade pip
    pip install setuptools wheel
    pip install -r backend/requirements.txt
    touch venv/.dependencies_installed
    echo "의존성 설치 완료"
else
    echo "의존성이 이미 설치되어 있습니다."
fi

# 백엔드 디렉토리로 이동 (가상환경 유지)
cd backend

# 가상환경 재확인
echo "백엔드 디렉토리에서 사용 중인 Python: $(which python)"

# 필요한 디렉토리 생성
echo "필요한 디렉토리를 생성합니다..."
mkdir -p uploads
mkdir -p vector_index

# 환경 변수 설정
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# 서버 시작
echo "백엔드 서버를 시작합니다..."
echo "서버 주소: http://localhost:8000"
echo "API 문서: http://localhost:8000/docs"
echo ""
echo "서버를 중지하려면 Ctrl+C를 누르세요."
echo ""

../venv/bin/python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload 
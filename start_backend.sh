#!/bin/bash

# PDF 질의응답 시스템 백엔드 시작 스크립트

echo "=== PDF 질의응답 시스템 백엔드 시작 ==="

# 현재 디렉토리 확인
echo "현재 디렉토리: $(pwd)"

# 백엔드 디렉토리로 이동
cd backend

# Python 가상환경 확인 및 생성
if [ ! -d "venv" ]; then
    echo "Python 가상환경을 생성합니다..."
    python3 -m venv venv
fi

# 가상환경 활성화
echo "가상환경을 활성화합니다..."
source venv/bin/activate

# 의존성 설치
echo "의존성을 설치합니다..."
pip install -r requirements.txt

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

python main.py 
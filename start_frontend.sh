#!/bin/bash

# PDF 질의응답 시스템 프론트엔드 시작 스크립트

echo "=== PDF 질의응답 시스템 프론트엔드 시작 ==="

# 현재 디렉토리 확인
echo "현재 디렉토리: $(pwd)"

# 프론트엔드 디렉토리로 이동
cd frontend

# Node.js 및 npm 확인
if ! command -v node &> /dev/null; then
    echo "Node.js가 설치되어 있지 않습니다. Node.js를 설치해주세요."
    exit 1
fi

if ! command -v npm &> /dev/null; then
    echo "npm이 설치되어 있지 않습니다. npm을 설치해주세요."
    exit 1
fi

echo "Node.js 버전: $(node --version)"
echo "npm 버전: $(npm --version)"

# 의존성 설치
if [ ! -d "node_modules" ]; then
    echo "의존성을 설치합니다..."
    npm install
else
    echo "의존성이 이미 설치되어 있습니다."
fi

# 개발 서버 시작
echo "프론트엔드 개발 서버를 시작합니다..."
echo "서버 주소: http://localhost:3000"
echo ""
echo "서버를 중지하려면 Ctrl+C를 누르세요."
echo ""

npm start 
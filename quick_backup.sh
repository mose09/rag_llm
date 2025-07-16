#!/bin/bash

# 빠른 백업 스크립트 (한 줄로 사용 가능)
# 사용법: ./quick_backup.sh

# 색상 정의
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

TIMESTAMP=$(date '+%Y%m%d_%H%M%S')

echo -e "${BLUE}⚡ 빠른 백업 실행...${NC}"

git add . && git commit -m "⚡ 빠른백업_${TIMESTAMP}" && echo -e "${GREEN}✅ 백업 완료! (${TIMESTAMP})${NC}" 
#!/bin/bash

# 자동 백업 스크립트
# 사용법: ./auto_backup.sh "수정 설명"

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 현재 시간
TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')

# 수정 설명 (인수로 받음)
DESCRIPTION=${1:-"자동 백업"}

echo -e "${BLUE}🔄 자동 백업 시작...${NC}"

# Git 상태 확인
if [ ! -d ".git" ]; then
    echo -e "${RED}❌ Git 저장소가 아닙니다. git init을 먼저 실행하세요.${NC}"
    exit 1
fi

# 변경사항이 있는지 확인
if git diff --quiet && git diff --staged --quiet; then
    echo -e "${YELLOW}⚠️  변경사항이 없습니다.${NC}"
    exit 0
fi

# 변경된 파일 목록 표시
echo -e "${YELLOW}📝 변경된 파일들:${NC}"
git diff --name-only
git diff --staged --name-only

# 모든 변경사항을 스테이징
git add .

# 커밋 메시지 생성
COMMIT_MSG="🔄 자동백업: ${DESCRIPTION} (${TIMESTAMP})"

# 커밋 실행
if git commit -m "$COMMIT_MSG"; then
    echo -e "${GREEN}✅ 백업 완료: $COMMIT_MSG${NC}"
    
    # 최근 5개 커밋 표시
    echo -e "${BLUE}📋 최근 백업 기록:${NC}"
    git log --oneline -5
else
    echo -e "${RED}❌ 백업 실패${NC}"
    exit 1
fi

echo -e "${GREEN}🎉 자동 백업이 완료되었습니다!${NC}" 
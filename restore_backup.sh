#!/bin/bash

# 백업 복원 스크립트
# 사용법: ./restore_backup.sh [커밋번호]

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

echo -e "${BLUE}🔙 백업 복원 시작...${NC}"

# Git 상태 확인
if [ ! -d ".git" ]; then
    echo -e "${RED}❌ Git 저장소가 아닙니다.${NC}"
    exit 1
fi

# 커밋번호가 제공되지 않은 경우 최근 백업 목록 표시
if [ -z "$1" ]; then
    echo -e "${CYAN}📋 최근 백업 목록:${NC}"
    echo ""
    git log --oneline -10 --color=always
    echo ""
    echo -e "${YELLOW}사용법: ./restore_backup.sh [커밋번호]${NC}"
    echo -e "${YELLOW}예시: ./restore_backup.sh 5bd1f1b${NC}"
    echo ""
    read -p "복원할 커밋번호를 입력하세요: " COMMIT_HASH
    
    if [ -z "$COMMIT_HASH" ]; then
        echo -e "${RED}❌ 커밋번호가 입력되지 않았습니다.${NC}"
        exit 1
    fi
else
    COMMIT_HASH=$1
fi

# 커밋이 존재하는지 확인
if ! git rev-parse --verify "$COMMIT_HASH" >/dev/null 2>&1; then
    echo -e "${RED}❌ 커밋 '$COMMIT_HASH'를 찾을 수 없습니다.${NC}"
    exit 1
fi

# 현재 변경사항이 있다면 먼저 백업
if ! git diff --quiet || ! git diff --staged --quiet; then
    echo -e "${YELLOW}⚠️  현재 변경사항을 먼저 백업합니다...${NC}"
    TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')
    git add .
    git commit -m "🔄 복원 전 자동백업 (${TIMESTAMP})"
fi

# 복원할 커밋 정보 표시
echo -e "${CYAN}📖 복원할 커밋 정보:${NC}"
git show --no-patch --format="커밋: %h%n날짜: %cd%n제목: %s%n작성자: %an" "$COMMIT_HASH"
echo ""

# 확인 요청
read -p "이 커밋으로 복원하시겠습니까? (y/N): " -n 1 -r
echo ""

if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo -e "${YELLOW}❌ 복원이 취소되었습니다.${NC}"
    exit 0
fi

# 복원 실행
echo -e "${BLUE}🔄 복원 중...${NC}"

if git reset --hard "$COMMIT_HASH"; then
    echo -e "${GREEN}✅ 복원 완료!${NC}"
    echo -e "${CYAN}📊 현재 상태:${NC}"
    git log --oneline -1
    echo ""
    echo -e "${YELLOW}💡 참고: 복원된 상태에서 새로운 작업을 시작할 수 있습니다.${NC}"
    echo -e "${YELLOW}    복원 전 상태로 돌아가려면 'git reflog'로 커밋을 찾아 다시 복원하세요.${NC}"
else
    echo -e "${RED}❌ 복원 실패${NC}"
    exit 1
fi

echo -e "${GREEN}🎉 백업 복원이 완료되었습니다!${NC}" 
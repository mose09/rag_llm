# 🔄 자동 백업 시스템 사용 가이드

이 프로젝트에는 파일 수정 시 자동으로 백업을 생성하고, 이전 상태로 복원할 수 있는 시스템이 구축되어 있습니다.

## 🚨 필수 규칙 - 절대 놓치지 마세요!

**모든 코드 수정 작업 전에 반드시 백업을 먼저 수행해야 합니다!**

```bash
# 수정 전 필수 백업
./quick_backup.sh
# 또는
./auto_backup.sh "수정 내용 설명"
```

**이 규칙을 지키지 않으면 문제 발생 시 복원이 불가능할 수 있습니다!**

## 📁 백업 스크립트 목록

### 1. 🔄 `auto_backup.sh` - 상세 백업
```bash
./auto_backup.sh "수정 내용 설명"
```
- 변경된 파일 목록 표시
- 상세한 커밋 메시지와 함께 백업
- 최근 5개 백업 기록 표시

**예시:**
```bash
./auto_backup.sh "QAPage 디자인 수정"
./auto_backup.sh "LLM 서버 상태 체크 로직 개선"
```

### 2. ⚡ `quick_backup.sh` - 빠른 백업
```bash
./quick_backup.sh
```
- 설명 없이 빠른 백업 (타임스탬프 자동 추가)
- 한 줄로 간단하게 실행

### 3. 🔙 `restore_backup.sh` - 백업 복원
```bash
./restore_backup.sh [커밋번호]
```
- 커밋번호 없이 실행하면 최근 백업 목록 표시
- 선택한 백업으로 완전 복원
- 현재 변경사항은 자동으로 백업 후 복원

**예시:**
```bash
./restore_backup.sh           # 목록에서 선택
./restore_backup.sh 5bd1f1b   # 특정 커밋으로 복원
```

## 🚀 사용 워크플로우

### 1. 파일 수정 전 백업 (🚨 필수!)
```bash
# 현재 상태 백업 (반드시 먼저 실행!)
./auto_backup.sh "작업 시작 전 백업"

# 또는 빠른 백업 (반드시 먼저 실행!)
./quick_backup.sh
```

### 2. 파일 수정 작업
```bash
# 원하는 파일 수정
code frontend/src/pages/QAPage.js
```

### 3. 수정 후 백업
```bash
# 수정 내용과 함께 백업
./auto_backup.sh "QA 페이지 레이아웃 수정 완료"
```

### 4. 문제 발생 시 복원
```bash
# 이전 상태로 복원
./restore_backup.sh
```

## 📊 백업 상태 확인

### 최근 백업 목록 보기
```bash
git log --oneline -10
```

### 변경사항 확인
```bash
git status
git diff
```

### 모든 백업 기록 보기
```bash
git log --oneline --all
```

## 🔧 고급 기능

### 특정 파일만 백업
```bash
git add frontend/src/pages/QAPage.js
git commit -m "QAPage만 수정"
```

### 백업 기록 검색
```bash
git log --grep="QAPage"
git log --oneline --grep="디자인"
```

### 파일별 변경 이력
```bash
git log --follow frontend/src/pages/QAPage.js
```

## ⚠️ 주의사항

1. **🚨 백업 필수**: 모든 코드 수정 전에 반드시 백업을 수행하세요!
2. **복원은 완전히 덮어씀**: `restore_backup.sh`는 현재 모든 변경사항을 백업 상태로 되돌립니다.
3. **현재 작업 보호**: 복원 전에 현재 변경사항은 자동으로 백업됩니다.
4. **브랜치 사용**: 큰 실험을 할 때는 새 브랜치를 만드는 것을 권장합니다.

## 🎯 팁

- **🚨 모든 작업 전에 백업하세요** (가장 중요!)
- 중요한 작업 전에는 항상 백업하세요
- 의미 있는 커밋 메시지를 작성하세요
- 정기적으로 `git log`로 백업 상태를 확인하세요
- 복원 전에 현재 작업이 저장되었는지 확인하세요

## 🆘 문제 해결

### Git 저장소 초기화
```bash
git init
git add .
git commit -m "Initial commit"
```

### 스크립트 실행 권한 부여
```bash
chmod +x *.sh
```

### 모든 백업 기록 확인 (삭제된 커밋 포함)
```bash
git reflog
```

---

이제 안전하게 파일을 수정하고 언제든지 이전 상태로 돌아갈 수 있습니다! 🎉 
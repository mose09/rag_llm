import re
from typing import List, Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

class ContextService:
    """컨텍스트 구성 및 처리 서비스"""
    
    def __init__(self, max_context_length: int = 8000):
        self.max_context_length = max_context_length
        
        # 조문번호 패턴
        self.article_patterns = [
            r'제\s*(\d+)\s*조',
            r'조\s*(\d+)',
            r'(\d+)\s*조',
            r'Article\s*(\d+)',
            r'조문\s*(\d+)',
            r'제(\d+)조',
        ]
    
    def build_context(self, results: List[Dict[str, Any]]) -> str:
        """기본 컨텍스트 구성"""
        context_parts = []
        current_length = 0
        
        try:
            for i, result in enumerate(results):
                content = result.get("content", "")
                chunk_id = result.get("chunk_id", f"chunk_{i}")
                search_type = result.get("search_type", "")
                article_number = result.get("article_number", "")
                requirement_id = result.get("requirement_id", "")
                
                # 검색 타입에 따른 헤더 구성
                chunk_header = self._get_chunk_header(search_type, article_number, requirement_id, result, chunk_id)
                chunk_content = f"{content}\n"
                
                # 길이 확인
                additional_length = len(chunk_header) + len(chunk_content)
                if current_length + additional_length > self.max_context_length:
                    break
                
                context_parts.append(chunk_header)
                context_parts.append(chunk_content)
                current_length += additional_length
            
            context = "".join(context_parts)
            logger.info(f"컨텍스트 구성 완료: {len(context)}자")
            return context
            
        except Exception as e:
            logger.error(f"컨텍스트 구성 오류: {str(e)}")
            return ""
    
    def build_curated_context(self, question: str, results: List[Dict[str, Any]]) -> str:
        """법령 문서용 특화 컨텍스트 구성"""
        try:
            # 조문번호 및 법률명 식별
            target_article, target_law = self._detect_target_article_and_law(question, results)
            if not target_article:
                return ""
            
            # 관련 청크 선택
            selected_chunks = self._select_relevant_chunks(results, target_article, target_law)
            if not selected_chunks:
                return ""
            
            # 텍스트 정리
            cleaned_texts = []
            for chunk in selected_chunks:
                cleaned_texts.append(self._clean_legal_content(chunk.get("content", "")))
            
            merged_text = "\n".join([t for t in cleaned_texts if t.strip()])
            if not merged_text.strip():
                return ""
            
            # 구조화
            structure = self._structure_legal_article(merged_text)
            
            # 최종 컨텍스트 구성
            curated = self._compose_curated_context(target_article, target_law, structure, merged_text)
            return curated
            
        except Exception as e:
            logger.error(f"특화 컨텍스트 구성 오류: {str(e)}")
            return ""
    
    def prepare_source_documents(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """소스 문서 정리"""
        source_documents = []
        
        try:
            for result in results[:5]:
                search_type = result.get("search_type", "similarity")
                article_number = result.get("article_number", "")
                requirement_id = result.get("requirement_id", "")
                
                search_description = self._get_search_description(search_type, article_number, requirement_id, result)
                
                doc = {
                    "filename": result.get("filename", ""),
                    "chunk_id": result.get("chunk_id", ""),
                    "content": self._truncate_content(result.get("content", "")),
                    "metadata": result.get("metadata", {}),
                    "similarity_score": result.get("similarity_score", 0),
                    "search_type": search_type,
                    "search_description": search_description,
                    "article_number": article_number,
                    "requirement_id": requirement_id,
                    "match_source": result.get("match_source", "")
                }
                
                # 이미지 청크 처리
                if result.get("metadata", {}).get("chunk_type") == "image":
                    doc["base64_data"] = result.get("metadata", {}).get("base64_data", "")
                    doc["image_type"] = result.get("metadata", {}).get("image_type", "")
                
                source_documents.append(doc)
            
            return source_documents
            
        except Exception as e:
            logger.error(f"소스 문서 정리 오류: {str(e)}")
            return []
    
    def _get_chunk_header(self, search_type: str, article_number: str, requirement_id: str, result: Dict[str, Any], chunk_id: str) -> str:
        """청크 헤더 생성"""
        if search_type == "article_metadata":
            return f"\n[조문 {article_number} - 메타데이터 매칭: {chunk_id}]\n"
        elif search_type == "article_content":
            return f"\n[조문 {article_number} - 내용 매칭: {chunk_id}]\n"
        elif search_type == "requirement_id":
            return f"\n[요구사항 {requirement_id}: {chunk_id}]\n"
        elif search_type == "keyword":
            matched_keyword = result.get("matched_keyword", "")
            return f"\n[키워드 '{matched_keyword}': {chunk_id}]\n"
        else:
            return f"\n[유사도 검색: {chunk_id}]\n"
    
    def _get_search_description(self, search_type: str, article_number: str, requirement_id: str, result: Dict[str, Any]) -> str:
        """검색 설명 생성"""
        if search_type == "article_metadata":
            return f"조문 {article_number} (메타데이터 매칭)"
        elif search_type == "article_content":
            return f"조문 {article_number} (내용 매칭)"
        elif search_type == "requirement_id":
            return f"요구사항 {requirement_id}"
        elif search_type == "keyword":
            matched_keyword = result.get("matched_keyword", "")
            return f"키워드 '{matched_keyword}'"
        else:
            return "유사도 검색"
    
    def _truncate_content(self, content: str, max_length: int = 300) -> str:
        """내용 자르기"""
        if len(content) > max_length:
            return content[:max_length] + "..."
        return content
    
    def _detect_target_article_and_law(self, question: str, results: List[Dict[str, Any]]) -> Tuple[Optional[str], Optional[str]]:
        """조문번호 및 법률명 추출"""
        try:
            # 질문에서 조문 추출
            article_candidates = []
            for pattern in self.article_patterns:
                for m in re.finditer(pattern, question):
                    article_candidates.append(m.group(0))
            
            normalized = [self._normalize_article_number(x) for x in article_candidates]
            
            # 질문에서 법률명 추출
            law_name = None
            for pattern in [r'([가-힣]+법)(?=\(법률\))', r'([가-힣]+법)']:
                mm = re.search(pattern, question)
                if mm:
                    law_name = mm.group(1)
                    break
            
            # 결과에서 보강
            if not normalized:
                for r in results:
                    if r.get("article_number"):
                        normalized.append(self._normalize_article_number(r["article_number"]))
                        break
            
            if not law_name:
                for r in results:
                    meta = r.get("metadata", {})
                    if meta.get("law_name"):
                        law_name = meta.get("law_name")
                        break
            
            target_article = normalized[0] if normalized else None
            return target_article, law_name
            
        except Exception:
            return None, None
    
    def _normalize_article_number(self, value: str) -> str:
        """조문번호 정규화"""
        value = str(value).strip()
        value = re.sub(r'제\s+(\d+)\s+조', r'제\1조', value)
        return value
    
    def _select_relevant_chunks(self, results: List[Dict[str, Any]], article_number: str, law_name: Optional[str]) -> List[Dict[str, Any]]:
        """관련 청크 선택"""
        selected = []
        article_num_digits = re.sub(r'[^0-9]', '', article_number)
        
        for r in results:
            meta = r.get("metadata", {})
            r_article = self._normalize_article_number(r.get("article_number", meta.get("article_number", meta.get("조문번호", ""))))
            r_law = meta.get("law_name") or r.get("law_name")
            content = r.get("content", "")
            
            # 조문번호 필터링
            if r_article and r_article != article_number:
                continue
            
            # 법률명 필터링
            if law_name and r_law and (r_law != law_name):
                continue
            
            # 다른 조문 헤더 체크
            first_line = content.strip().split('\n', 1)[0] if content else ""
            if first_line:
                if re.search(r'^\s*제\s*(\d+)\s*조', first_line):
                    first_digits = re.sub(r'[^0-9]', '', first_line)
                    if first_digits and first_digits != article_num_digits:
                        continue
            
            selected.append(r)
        
        return selected
    
    def _clean_legal_content(self, text: str) -> str:
        """법령 내용 정리"""
        if not text:
            return ""
        
        lines = []
        for line in text.split('\n'):
            s = line.strip()
            if not s:
                continue
            
            # 노이즈 제거
            if re.search(r'https?://', s):
                continue
            if any(k in s for k in ["광고", "배너", "국가법령정보센터", "법제처", "판례", "개정이력", "[시행", "[법률"]):
                continue
            
            lines.append(s)
        
        return "\n".join(lines)
    
    def _structure_legal_article(self, text: str) -> Dict[str, str]:
        """법령 조문 구조화"""
        principle = ""
        limitation = ""
        exception = ""
        
        for line in text.split('\n'):
            if not principle and ("목적" in line and ("범위" in line or "권리" in line or "의무" in line)):
                principle = line
                continue
            if not limitation and ("무효" in line or "제한" in line):
                limitation = line
                continue
            if not exception and ("다만" in line or "선의" in line):
                exception = line
                continue
        
        return {
            "principle": principle,
            "limitation": limitation,
            "exception": exception
        }
    
    def _compose_curated_context(self, article_number: str, law_name: Optional[str], structure: Dict[str, str], raw_text: str) -> str:
        """특화 컨텍스트 구성"""
        law_label = f"{law_name} " if law_name else ""
        rows = []
        
        if structure.get("principle"):
            rows.append(f"| 원칙 | {structure['principle']} |")
        if structure.get("limitation"):
            rows.append(f"| 제한 | {structure['limitation']} |")
        if structure.get("exception"):
            rows.append(f"| 예외 | {structure['exception']} |")
        
        table = "\n".join(["| 구분 | 내용 |", "|--------|------|"] + rows) if rows else ""
        
        parts = []
        parts.append(f"[법령 정보]\n{law_label}{article_number}는 법인의 권리·의무 범위를 다음과 같이 규정한다.")
        
        seq = []
        if structure.get("principle"):
            seq.append(f"[원칙] {structure['principle']}")
        if structure.get("limitation"):
            seq.append(f"[제한] {structure['limitation']}")
        if structure.get("exception"):
            seq.append(f"[예외] {structure['exception']}")
        
        if seq:
            parts.append("\n".join(seq))
        if table:
            parts.append("\n" + table)
        
        # 설명 추가
        easy_lines = []
        easy_lines.append(f"{law_label}{article_number}는 법인이 할 수 있는 일의 범위를 정한 조항이다.")
        if structure.get("principle"):
            easy_lines.append("- 법인은 법률 또는 정관의 목적 범위 내에서만 권리와 의무의 주체가 된다.")
        if structure.get("limitation"):
            easy_lines.append("- 목적을 벗어난 행위는 효력이 없다(무효).")
        if structure.get("exception"):
            easy_lines.append("- 다만 상대방이 선의(몰랐던 경우)라면 그 행위는 유효하다.")
        
        parts.append("\n[설명]\n" + "\n".join(easy_lines))
        parts.append("\n[원문 발췌(정리본)]\n" + raw_text)
        
        return "\n\n".join(parts)
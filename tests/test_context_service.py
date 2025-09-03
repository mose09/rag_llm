import pytest
from backend.services.context_service import ContextService

class TestContextService:
    """ContextService 테스트"""
    
    @pytest.fixture
    def context_service(self):
        return ContextService(max_context_length=1000)
    
    def test_build_context_basic(self, context_service):
        """기본 컨텍스트 구성 테스트"""
        results = [
            {
                "content": "테스트 내용 1",
                "chunk_id": "chunk_1",
                "search_type": "similarity"
            },
            {
                "content": "테스트 내용 2", 
                "chunk_id": "chunk_2",
                "search_type": "keyword",
                "matched_keyword": "테스트"
            }
        ]
        
        context = context_service.build_context(results)
        
        assert "테스트 내용 1" in context
        assert "테스트 내용 2" in context
        assert "[유사도 검색: chunk_1]" in context
        assert "[키워드 '테스트': chunk_2]" in context
    
    def test_build_context_with_article(self, context_service):
        """조문번호가 포함된 컨텍스트 구성 테스트"""
        results = [
            {
                "content": "제50조 법인의 권리능력",
                "chunk_id": "chunk_1", 
                "search_type": "article_metadata",
                "article_number": "제50조"
            }
        ]
        
        context = context_service.build_context(results)
        
        assert "제50조 법인의 권리능력" in context
        assert "[조문 제50조 - 메타데이터 매칭: chunk_1]" in context
    
    def test_build_context_with_requirement(self, context_service):
        """요구사항 ID가 포함된 컨텍스트 구성 테스트"""
        results = [
            {
                "content": "ECR-001: 사용자 인증 요구사항",
                "chunk_id": "chunk_1",
                "search_type": "requirement_id", 
                "requirement_id": "ECR-001"
            }
        ]
        
        context = context_service.build_context(results)
        
        assert "ECR-001: 사용자 인증 요구사항" in context
        assert "[요구사항 ECR-001: chunk_1]" in context
    
    def test_build_context_length_limit(self, context_service):
        """컨텍스트 길이 제한 테스트"""
        long_content = "가" * 500  # 긴 내용
        results = [
            {
                "content": long_content,
                "chunk_id": f"chunk_{i}",
                "search_type": "similarity"
            } for i in range(10)  # 10개의 긴 청크
        ]
        
        context = context_service.build_context(results)
        
        # 길이 제한을 넘지 않아야 함
        assert len(context) <= context_service.max_context_length + 200  # 헤더 여유분
    
    def test_prepare_source_documents(self, context_service):
        """소스 문서 정리 테스트"""
        results = [
            {
                "filename": "test.pdf",
                "chunk_id": "chunk_1",
                "content": "테스트 내용",
                "metadata": {"page": 1},
                "similarity_score": 0.9,
                "search_type": "article_metadata",
                "article_number": "제50조",
                "match_source": "metadata_article"
            }
        ]
        
        docs = context_service.prepare_source_documents(results)
        
        assert len(docs) == 1
        assert docs[0]["filename"] == "test.pdf"
        assert docs[0]["search_description"] == "조문 제50조 (메타데이터 매칭)"
        assert docs[0]["similarity_score"] == 0.9
    
    def test_prepare_source_documents_with_image(self, context_service):
        """이미지 청크가 포함된 소스 문서 정리 테스트"""
        results = [
            {
                "filename": "test.pdf",
                "chunk_id": "chunk_1", 
                "content": "이미지 설명",
                "metadata": {
                    "chunk_type": "image",
                    "base64_data": "base64_encoded_data",
                    "image_type": "png"
                },
                "similarity_score": 0.8,
                "search_type": "similarity"
            }
        ]
        
        docs = context_service.prepare_source_documents(results)
        
        assert len(docs) == 1
        assert docs[0]["base64_data"] == "base64_encoded_data"
        assert docs[0]["image_type"] == "png"
    
    def test_truncate_content(self, context_service):
        """내용 자르기 테스트"""
        long_content = "가" * 500
        truncated = context_service._truncate_content(long_content, 100)
        
        assert len(truncated) <= 103  # "..." 포함
        assert truncated.endswith("...")
    
    def test_truncate_content_short(self, context_service):
        """짧은 내용 자르기 테스트"""
        short_content = "짧은 내용"
        result = context_service._truncate_content(short_content, 100)
        
        assert result == short_content
        assert not result.endswith("...")
    
    def test_normalize_article_number(self, context_service):
        """조문번호 정규화 테스트"""
        assert context_service._normalize_article_number("제 50 조") == "제50조"
        assert context_service._normalize_article_number("제50조") == "제50조"
        assert context_service._normalize_article_number("제  1  조") == "제1조"
    
    def test_clean_legal_content(self, context_service):
        """법령 내용 정리 테스트"""
        dirty_content = """제50조 법인의 권리능력
        
        https://example.com/link
        광고 내용
        국가법령정보센터 
        제50조는 중요한 조문이다."""
        
        cleaned = context_service._clean_legal_content(dirty_content)
        
        assert "제50조 법인의 권리능력" in cleaned
        assert "제50조는 중요한 조문이다." in cleaned
        assert "https://example.com/link" not in cleaned
        assert "광고 내용" not in cleaned
        assert "국가법령정보센터" not in cleaned
    
    def test_structure_legal_article(self, context_service):
        """법령 조문 구조화 테스트"""
        text = """법인은 법률의 목적 범위 내에서 권리를 가진다.
        목적을 벗어난 행위는 무효이다.
        다만 상대방이 선의인 경우에는 그러하지 아니하다."""
        
        structure = context_service._structure_legal_article(text)
        
        assert "목적" in structure["principle"]
        assert "무효" in structure["limitation"] 
        assert "다만" in structure["exception"]
    
    def test_detect_target_article_and_law(self, context_service):
        """목표 조문번호 및 법률명 감지 테스트"""
        question = "민법 제50조에 대해 설명해주세요"
        results = [
            {
                "article_number": "제50조",
                "metadata": {"law_name": "민법"}
            }
        ]
        
        article, law = context_service._detect_target_article_and_law(question, results)
        
        assert article == "제50조"
        assert law == "민법"
    
    def test_select_relevant_chunks(self, context_service):
        """관련 청크 선택 테스트"""
        results = [
            {
                "article_number": "제50조",
                "metadata": {"law_name": "민법"},
                "content": "제50조 법인의 권리능력"
            },
            {
                "article_number": "제51조", 
                "metadata": {"law_name": "민법"},
                "content": "제51조 법인의 행위능력"
            },
            {
                "article_number": "제50조",
                "metadata": {"law_name": "상법"},  # 다른 법률
                "content": "제50조 상법 내용"
            }
        ]
        
        selected = context_service._select_relevant_chunks(results, "제50조", "민법")
        
        assert len(selected) == 1
        assert selected[0]["content"] == "제50조 법인의 권리능력"
    
    def test_build_curated_context_success(self, context_service):
        """특화 컨텍스트 구성 성공 테스트"""
        question = "민법 제50조에 대해 설명해주세요"
        results = [
            {
                "article_number": "제50조",
                "metadata": {"law_name": "민법"},
                "content": "제50조 법인은 법률의 목적 범위 내에서 권리를 가진다."
            }
        ]
        
        context = context_service.build_curated_context(question, results)
        
        assert context != ""
        assert "민법 제50조" in context
        assert "[법령 정보]" in context
    
    def test_build_curated_context_no_article(self, context_service):
        """조문번호가 없는 경우 특화 컨텍스트 구성 테스트"""
        question = "일반적인 질문입니다"
        results = []
        
        context = context_service.build_curated_context(question, results)
        
        assert context == ""  # 조문번호가 없으면 빈 문자열 반환

if __name__ == "__main__":
    pytest.main([__file__])
import pytest
import asyncio
from pathlib import Path
from unittest.mock import Mock, patch, mock_open
import json

from backend.services.search_service import SearchService

class TestSearchService:
    """SearchService 테스트"""
    
    @pytest.fixture
    def search_service(self):
        vector_index_dir = Path("./test_vector_index")
        ollama_base_url = "http://localhost:11434"
        return SearchService(vector_index_dir, ollama_base_url)
    
    def test_extract_keywords_korean(self, search_service):
        """한글 키워드 추출 테스트"""
        text = "민법 제50조에 대해 알려주세요"
        keywords = search_service.extract_keywords(text)
        
        assert "민법" in keywords
        assert "제50조" in keywords
        assert len(keywords) > 0
    
    def test_extract_keywords_english(self, search_service):
        """영문 키워드 추출 테스트"""
        text = "Article 50 of Civil Code"
        keywords = search_service.extract_keywords(text)
        
        assert "Article" in keywords
        assert "Civil" in keywords
        assert "Code" in keywords
    
    def test_combine_and_deduplicate_results(self, search_service):
        """결과 결합 및 중복 제거 테스트"""
        results1 = [
            {"chunk_id": "chunk_1", "search_type": "article_metadata", "similarity_score": 1.0},
            {"chunk_id": "chunk_2", "search_type": "keyword", "similarity_score": 0.8}
        ]
        results2 = [
            {"chunk_id": "chunk_1", "search_type": "similarity", "similarity_score": 0.9},  # 중복
            {"chunk_id": "chunk_3", "search_type": "requirement_id", "similarity_score": 0.9}
        ]
        
        combined = search_service.combine_and_deduplicate_results(results1, results2)
        
        assert len(combined) == 3  # 중복 제거됨
        assert combined[0]["chunk_id"] == "chunk_1"  # 높은 우선순위
        assert combined[0]["search_type"] == "article_metadata"
    
    @pytest.mark.asyncio
    async def test_search_by_article_number_success(self, search_service):
        """조문번호 검색 성공 테스트"""
        question = "민법 제50조는 무엇인가요?"
        
        # Mock 메타데이터 파일
        mock_metadata = {
            "filename": "civil_code.pdf",
            "chunks": [{
                "chunk_id": "chunk_1",
                "content": "제50조 법인의 권리능력",
                "metadata": {"article_number": "제50조", "law_name": "민법"}
            }]
        }
        
        with patch.object(search_service, '_get_metadata_files') as mock_files:
            mock_files.return_value = [Path("test_metadata.json")]
            
            with patch("builtins.open", mock_open(read_data=json.dumps(mock_metadata))):
                results = await search_service.search_by_article_number(question)
        
        assert len(results) > 0
        assert results[0]["search_type"] == "article_metadata"
        assert results[0]["article_number"] == "제50조"
    
    @pytest.mark.asyncio
    async def test_search_by_requirement_id_success(self, search_service):
        """요구사항 ID 검색 성공 테스트"""
        question = "ECR-001 요구사항에 대해 알려주세요"
        
        mock_metadata = {
            "filename": "requirements.pdf",
            "chunks": [{
                "chunk_id": "chunk_1",
                "content": "ECR-001: 시스템은 사용자 인증을 지원해야 한다.",
                "metadata": {"requirement_id": "ECR-001"}
            }]
        }
        
        with patch.object(search_service.vector_index_dir, 'glob') as mock_glob:
            mock_glob.return_value = [Path("test_metadata.json")]
            
            with patch("builtins.open", mock_open(read_data=json.dumps(mock_metadata))):
                results = await search_service.search_by_requirement_id(question)
        
        assert len(results) > 0
        assert results[0]["search_type"] == "requirement_id"
        assert results[0]["requirement_id"] == "ECR-001"
    
    @pytest.mark.asyncio
    async def test_search_by_keywords_success(self, search_service):
        """키워드 검색 성공 테스트"""
        keywords = ["법인", "권리능력"]
        
        mock_metadata = {
            "filename": "civil_code.pdf",
            "chunks": [{
                "chunk_id": "chunk_1",
                "content": "법인의 권리능력에 대한 설명",
                "metadata": {}
            }]
        }
        
        with patch.object(search_service.vector_index_dir, 'glob') as mock_glob:
            mock_glob.return_value = [Path("test_metadata.json")]
            
            with patch("builtins.open", mock_open(read_data=json.dumps(mock_metadata))):
                results = await search_service.search_by_keywords(keywords)
        
        assert len(results) > 0
        assert results[0]["search_type"] == "keyword"
        assert results[0]["matched_keyword"] in keywords
    
    def test_get_metadata_files(self, search_service):
        """메타데이터 파일 목록 반환 테스트"""
        with patch.object(search_service.vector_index_dir, 'glob') as mock_glob:
            with patch.object(search_service.vector_index_dir, 'iterdir') as mock_iterdir:
                # Mock 설정
                mock_glob.return_value = [Path("root_metadata.json")]
                mock_category_dir = Mock()
                mock_category_dir.is_dir.return_value = True
                mock_category_dir.glob.return_value = [Path("category_metadata.json")]
                mock_category_dir.iterdir.return_value = []
                mock_iterdir.return_value = [mock_category_dir]
                
                files = search_service._get_metadata_files()
        
        assert len(files) >= 1
        assert any("root_metadata.json" in str(f) for f in files)
    
    def test_deduplicate_results(self, search_service):
        """결과 중복 제거 테스트"""
        results = [
            {"filename": "test.pdf", "chunk_id": "chunk_1", "similarity_score": 1.0, "match_source": "metadata_article"},
            {"filename": "test.pdf", "chunk_id": "chunk_1", "similarity_score": 0.9, "match_source": "content"},  # 중복
            {"filename": "test.pdf", "chunk_id": "chunk_2", "similarity_score": 0.8, "match_source": "metadata_article"}
        ]
        
        unique_results = search_service._deduplicate_results(results)
        
        assert len(unique_results) == 2  # 중복 제거됨
        assert unique_results[0]["match_source"] == "metadata_article"  # 높은 우선순위
    
    @pytest.mark.asyncio
    async def test_search_with_empty_question(self, search_service):
        """빈 질문으로 검색 테스트"""
        question = ""
        
        results = await search_service.search_by_article_number(question)
        assert len(results) == 0
        
        results = await search_service.search_by_requirement_id(question)
        assert len(results) == 0
    
    def test_extract_keywords_empty_text(self, search_service):
        """빈 텍스트 키워드 추출 테스트"""
        keywords = search_service.extract_keywords("")
        assert len(keywords) == 0
    
    @pytest.mark.asyncio 
    @patch('requests.post')
    async def test_get_query_embedding_success(self, mock_post, search_service):
        """쿼리 임베딩 생성 성공 테스트"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embedding": [0.1, 0.2, 0.3]}
        mock_post.return_value = mock_response
        
        embedding = await search_service._get_query_embedding("test question")
        
        assert embedding is not None
        assert embedding.shape == (1, 3)
        mock_post.assert_called_once()
    
    @pytest.mark.asyncio
    @patch('requests.post')
    async def test_get_query_embedding_failure(self, mock_post, search_service):
        """쿼리 임베딩 생성 실패 테스트"""
        mock_post.side_effect = Exception("API Error")
        
        embedding = await search_service._get_query_embedding("test question")
        
        assert embedding is None

if __name__ == "__main__":
    pytest.main([__file__])
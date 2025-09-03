import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch
import json

# 테스트용으로 main.py import
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from backend.main import app

class TestAPIEndpoints:
    """API 엔드포인트 테스트"""
    
    @pytest.fixture
    def client(self):
        return TestClient(app)
    
    def test_root_endpoint(self, client):
        """루트 엔드포인트 테스트"""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert data["message"] == "PDF QA System API"
        assert data["version"] == "1.0.0"
        assert data["status"] == "running"
    
    def test_document_types_endpoint(self, client):
        """문서 유형 목록 조회 엔드포인트 테스트"""
        with patch('backend.main.file_upload_service.get_document_types') as mock_get_types:
            mock_get_types.return_value = ["general", "legal", "technical"]
            
            response = client.get("/api/document-types")
            
            assert response.status_code == 200
            data = response.json()
            assert "document_types" in data
            assert len(data["document_types"]) == 3
            assert "legal" in data["document_types"]
    
    def test_llm_models_endpoint(self, client):
        """LLM 모델 목록 조회 엔드포인트 테스트"""
        response = client.get("/api/llm-models")
        
        assert response.status_code == 200
        data = response.json()
        assert "llm_models" in data
        assert len(data["llm_models"]) > 0
        
        # 기본 모델들 확인
        model_ids = [model["id"] for model in data["llm_models"]]
        assert "local_ollama" in model_ids
        assert "external_gemini" in model_ids
    
    def test_embedding_models_endpoint(self, client):
        """임베딩 모델 목록 조회 엔드포인트 테스트"""
        response = client.get("/api/embedding-models")
        
        assert response.status_code == 200
        data = response.json()
        assert "embedding_models" in data
        assert len(data["embedding_models"]) > 0
        
        # 기본 모델 확인
        model_ids = [model["id"] for model in data["embedding_models"]]
        assert "ollama" in model_ids
    
    @patch('backend.main.qa_service.process_question')
    def test_qa_get_endpoint_success(self, mock_process, client):
        """질의응답 GET 엔드포인트 성공 테스트"""
        mock_process.return_value = {
            "answer": "테스트 답변",
            "source_documents": [],
            "chunk_ids": ["chunk_1"],
            "context_length": 100,
            "total_results": 1,
            "model_used": "local_ollama"
        }
        
        response = client.get("/api/qa?question=테스트 질문")
        
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "테스트 답변"
        assert len(data["chunk_ids"]) == 1
        mock_process.assert_called_once()
    
    def test_qa_get_endpoint_missing_question(self, client):
        """질의응답 GET 엔드포인트 질문 누락 테스트"""
        response = client.get("/api/qa")
        
        assert response.status_code == 422  # Validation error
    
    @patch('backend.main.qa_service.process_question')
    def test_qa_post_endpoint_success(self, mock_process, client):
        """질의응답 POST 엔드포인트 성공 테스트"""
        mock_process.return_value = {
            "answer": "테스트 답변",
            "source_documents": [],
            "chunk_ids": ["chunk_1"],
            "context_length": 100,
            "total_results": 1,
            "model_used": "local_ollama"
        }
        
        response = client.post(
            "/api/qa",
            json={
                "question": "테스트 질문",
                "model_id": "local_ollama"
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["answer"] == "테스트 답변"
        assert data["model_used"] == "local_ollama"
    
    @patch('backend.main.qa_service.process_question')
    def test_qa_post_endpoint_error(self, mock_process, client):
        """질의응답 POST 엔드포인트 오류 테스트"""
        mock_process.side_effect = Exception("테스트 오류")
        
        response = client.post(
            "/api/qa", 
            json={"question": "테스트 질문"}
        )
        
        assert response.status_code == 500
    
    @patch('backend.main.qa_service.search_by_category')
    @patch('backend.main.qa_service._build_context')
    @patch('backend.main.qa_service._query_llm')
    @patch('backend.main.qa_service._prepare_source_documents')
    def test_qa_category_endpoint_success(self, mock_prepare, mock_query, mock_build, mock_search, client):
        """카테고리별 질의응답 엔드포인트 성공 테스트"""
        mock_search.return_value = [{"chunk_id": "chunk_1", "content": "test"}]
        mock_build.return_value = "test context"
        mock_query.return_value = "test answer"
        mock_prepare.return_value = [{"filename": "test.pdf"}]
        
        response = client.post(
            "/api/qa/category",
            json={
                "question": "테스트 질문",
                "category": "legal",
                "legal_subtype": "civil_code"
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "test answer"
        assert data["category"] == "legal"
        assert data["legal_subtype"] == "civil_code"
    
    def test_files_endpoint_empty(self, client):
        """파일 목록 조회 엔드포인트 (빈 목록) 테스트"""
        with patch('pathlib.Path.glob') as mock_glob:
            mock_glob.return_value = []  # 빈 파일 목록
            
            response = client.get("/api/files")
            
            assert response.status_code == 200
            data = response.json()
            assert "files" in data
            assert len(data["files"]) == 0
    
    @patch('backend.main.monitoring_service.get_system_status')
    def test_monitoring_endpoint_success(self, mock_status, client):
        """모니터링 엔드포인트 성공 테스트"""
        mock_status.return_value = {
            "cpu_usage": 25.5,
            "memory_usage": 60.0,
            "disk_usage": 45.0,
            "llm_server_status": "online"
        }
        
        response = client.get("/api/monitoring")
        
        assert response.status_code == 200
        data = response.json()
        assert data["cpu_usage"] == 25.5
        assert data["llm_server_status"] == "online"
    
    @patch('backend.main.monitoring_service.get_system_status')
    def test_monitoring_endpoint_error(self, mock_status, client):
        """모니터링 엔드포인트 오류 테스트"""
        mock_status.side_effect = Exception("모니터링 오류")
        
        response = client.get("/api/monitoring")
        
        assert response.status_code == 500
    
    def test_multi_agent_status_endpoint(self, client):
        """멀티 에이전트 상태 조회 엔드포인트 테스트"""
        response = client.get("/api/multi-agent/status")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "active"
        assert data["total_agents"] == 6
        assert "agent_types" in data
        assert "workflow" in data
    
    @patch('backend.main.get_multi_agent_status')
    @patch('backend.main.get_document_agents_status')
    def test_agent_architecture_endpoint(self, mock_doc_status, mock_multi_status, client):
        """에이전트 구성도 조회 엔드포인트 테스트"""
        mock_multi_status.return_value = {"total_agents": 6}
        mock_doc_status.return_value = {"total_types": 5}
        
        response = client.get("/api/agents/architecture")
        
        assert response.status_code == 200
        data = response.json()
        assert "timestamp" in data
        assert "multi_agent_system" in data
        assert "document_agent_system" in data
        assert "system_integration" in data
    
    def test_reset_vector_db_endpoint(self, client):
        """벡터 DB 초기화 엔드포인트 테스트"""
        with patch('shutil.rmtree') as mock_rmtree:
            with patch('pathlib.Path.exists') as mock_exists:
                with patch('pathlib.Path.mkdir') as mock_mkdir:
                    mock_exists.return_value = True
                    
                    response = client.post("/api/reset-vector-db")
                    
                    assert response.status_code == 200
                    data = response.json()
                    assert "벡터 DB가 초기화되었습니다" in data["message"]
    
    def test_delete_all_files_endpoint(self, client):
        """모든 파일 삭제 엔드포인트 테스트"""
        with patch('shutil.rmtree') as mock_rmtree:
            with patch('pathlib.Path.exists') as mock_exists:
                with patch('pathlib.Path.mkdir') as mock_mkdir:
                    mock_exists.return_value = True
                    
                    response = client.post("/api/delete-all-files")
                    
                    assert response.status_code == 200
                    data = response.json()
                    assert "모든 파일이 삭제되었습니다" in data["message"]
    
    def test_file_chunks_endpoint_not_found(self, client):
        """존재하지 않는 파일의 청크 조회 테스트"""
        with patch('pathlib.Path.rglob') as mock_rglob:
            mock_rglob.return_value = []  # 메타데이터 파일 없음
            
            response = client.get("/api/file-chunks?filename=nonexistent.pdf")
            
            assert response.status_code == 404
    
    @patch('backend.main.image_processing_service.get_all_images')
    def test_images_endpoint_success(self, mock_get_images, client):
        """모든 이미지 조회 엔드포인트 성공 테스트"""
        mock_get_images.return_value = [
            {
                "image_id": "img_1",
                "filename": "test.pdf",
                "page_number": 1,
                "image_type": "png"
            }
        ]
        
        response = client.get("/api/images")
        
        assert response.status_code == 200
        data = response.json()
        assert "images" in data
        assert len(data["images"]) == 1
        assert data["images"][0]["image_id"] == "img_1"
    
    @patch('backend.main.image_processing_service.get_all_images')
    def test_images_endpoint_error(self, mock_get_images, client):
        """이미지 조회 엔드포인트 오류 테스트"""
        mock_get_images.side_effect = Exception("이미지 조회 오류")
        
        response = client.get("/api/images")
        
        assert response.status_code == 500

class TestAPIValidation:
    """API 입력 검증 테스트"""
    
    @pytest.fixture
    def client(self):
        return TestClient(app)
    
    def test_qa_post_invalid_json(self, client):
        """잘못된 JSON 형식 테스트"""
        response = client.post(
            "/api/qa",
            data="invalid json",
            headers={"Content-Type": "application/json"}
        )
        
        assert response.status_code == 422
    
    def test_qa_post_missing_question(self, client):
        """질문 누락 테스트"""
        response = client.post("/api/qa", json={})
        
        assert response.status_code == 422
    
    def test_qa_category_post_invalid_data(self, client):
        """카테고리별 질의응답 잘못된 데이터 테스트"""
        response = client.post(
            "/api/qa/category",
            json={"invalid_field": "value"}
        )
        
        assert response.status_code == 422

if __name__ == "__main__":
    pytest.main([__file__])
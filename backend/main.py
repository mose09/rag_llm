from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import os
import json
import shutil
import uvicorn
from pathlib import Path
import time
import logging
from datetime import datetime
import numpy as np

# 서비스 모듈 임포트
from services.file_upload_service import FileUploadService
from services.qa_service import QAService
from services.monitoring_service import MonitoringService
from services.image_processing_service import ImageProcessingService
from config.settings import settings

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI 앱 초기화
app = FastAPI(title="PDF QA System", version="1.0.0")

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,  # React 개발 서버
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API 라우터 생성
from fastapi import APIRouter
api_router = APIRouter(prefix="/api")

# 디렉토리 확인 및 생성
UPLOAD_DIR = settings.upload_dir
VECTOR_INDEX_DIR = settings.vector_index_dir
UPLOAD_DIR.mkdir(exist_ok=True)
VECTOR_INDEX_DIR.mkdir(exist_ok=True)

# 서비스 인스턴스 초기화
file_upload_service = FileUploadService()
qa_service = QAService()  # 지연 초기화로 수정됨
monitoring_service = MonitoringService()
image_processing_service = ImageProcessingService()

# 요청 모델 정의
class QARequest(BaseModel):
    question: str
    model_id: Optional[str] = "local_ollama"

class CategorySearchRequest(BaseModel):
    question: str
    category: Optional[str] = None
    legal_subtype: Optional[str] = None
    
class FileChunksRequest(BaseModel):
    filename: str

# 응답 모델 정의
class QAResponse(BaseModel):
    answer: str
    source_documents: List[Dict[str, Any]]
    chunk_ids: List[str]

class FileInfo(BaseModel):
    filename: str
    size: int
    upload_date: str
    chunks_count: int

class ChunkInfo(BaseModel):
    chunk_id: str
    content: str
    metadata: Dict[str, Any]
    
class SystemMonitoring(BaseModel):
    cpu_usage: float
    memory_usage: float
    disk_usage: float
    llm_server_status: str
    file_count: int
    vector_count: int
    
class ImageInfo(BaseModel):
    image_id: str
    filename: str
    page_number: int
    image_type: str
    caption: str
    ocr_text: str
    base64_data: str

# 루트 엔드포인트
@app.get("/")
async def root():
    """루트 엔드포인트"""
    return {"message": "PDF QA System API", "version": "1.0.0", "status": "running"}

# 파일 업로드 엔드포인트
@api_router.post("/upload")
async def upload_file(
    file: UploadFile = File(...), 
    document_type: str = Form("general"),
    embedding_provider: str = Form("ollama"),
    embedding_model: str = Form(None)
):
    """PDF 파일 업로드 및 임베딩 (임베딩 제공자 선택 가능)"""
    try:
        # 파일명 확인
        if not file.filename:
            raise HTTPException(status_code=400, detail="파일명이 필요합니다.")
            
        # 파일 확장자 확인
        if not file.filename.endswith('.pdf'):
            raise HTTPException(status_code=400, detail="PDF 파일만 업로드 가능합니다.")
        
        # 파일 크기 확인 (10MB 제한)
        file_content = await file.read()
        if len(file_content) > 10 * 1024 * 1024:  # 10MB
            raise HTTPException(status_code=400, detail="파일 크기는 10MB를 초과할 수 없습니다.")
        
        # 임베딩 제공자 검증
        valid_providers = ["ollama", "azure_openai"]
        if embedding_provider not in valid_providers:
            raise HTTPException(status_code=400, detail=f"지원하지 않는 임베딩 제공자입니다. 지원: {valid_providers}")
        
        # 파일 저장
        file_path = UPLOAD_DIR / file.filename
        with open(file_path, "wb") as buffer:
            buffer.write(file_content)
        
        # 파일 처리 및 임베딩 (임베딩 제공자 포함)
        result = await file_upload_service.process_file(
            file_path, 
            document_type, 
            embedding_provider, 
            embedding_model
        )
        
        return {
            "message": "파일 업로드 및 임베딩 완료",
            "filename": file.filename,
            "document_type": document_type,
            "embedding_provider": embedding_provider,
            "embedding_model": embedding_model,
            "chunks_count": result["chunks_count"],
            "processing_time": result["processing_time"],
            "legal_subtype": result.get("legal_subtype"),
            "law_name": result.get("law_name")
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"파일 업로드 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 문서 유형 목록 조회 엔드포인트
@api_router.get("/document-types")
async def get_document_types():
    """사용 가능한 문서 유형 목록 반환"""
    try:
        document_types = file_upload_service.get_document_types()
        return {"document_types": document_types}
    except Exception as e:
        logger.error(f"문서 유형 조회 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# LLM 모델 목록 조회 엔드포인트
@api_router.get("/llm-models")
async def get_llm_models():
    """사용 가능한 LLM 모델 목록 반환"""
    try:
        models = [
            {
                "id": "local_ollama",
                "name": "로컬 Ollama",
                "model": settings.llm_model,
                "type": "local",
                "provider": "ollama",
                "description": "내부망 로컬 Ollama 서버",
                "base_url": settings.ollama_base_url
            },
            {
                "id": "external_gemini",
                "name": "Google Gemini",
                "model": settings.external_llm_model,
                "type": "external",
                "provider": "gemini",
                "description": "외부 Google Gemini API",
                "api_url": settings.external_llm_api_url
            }
        ]
        
        # Azure OpenAI 모델 추가 (사용 가능한 경우)
        if settings.aoai_endpoint and settings.aoai_api_key:
            azure_models = [
                {
                    "id": "azure_gpt4o",
                    "name": "Azure OpenAI GPT-4o",
                    "model": settings.aoai_deploy_gpt4o,
                    "type": "cloud",
                    "provider": "azure_openai",
                    "description": "Azure OpenAI GPT-4o 모델 (설정됨)",
                    "available": file_upload_service.azure_openai_service.is_available()
                },
                {
                    "id": "azure_gpt4o_mini",
                    "name": "Azure OpenAI GPT-4o Mini",
                    "model": settings.aoai_deploy_gpt4o_mini,
                    "type": "cloud",
                    "provider": "azure_openai",
                    "description": "Azure OpenAI GPT-4o Mini 모델 (설정됨)",
                    "available": file_upload_service.azure_openai_service.is_available()
                }
            ]
            models.extend(azure_models)
        else:
            # 설정이 없어도 모델 목록에 표시 (사용 불가 상태)
            azure_models = [
                {
                    "id": "azure_gpt4o",
                    "name": "Azure OpenAI GPT-4o",
                    "model": "gpt-4o",
                    "type": "cloud",
                    "provider": "azure_openai",
                    "description": "Azure OpenAI GPT-4o 모델 (설정 필요)",
                    "available": False
                },
                {
                    "id": "azure_gpt4o_mini",
                    "name": "Azure OpenAI GPT-4o Mini",
                    "model": "gpt-4o-mini",
                    "type": "cloud",
                    "provider": "azure_openai",
                    "description": "Azure OpenAI GPT-4o Mini 모델 (설정 필요)",
                    "available": False
                }
            ]
            models.extend(azure_models)
        
        return {"llm_models": models}
    except Exception as e:
        logger.error(f"LLM 모델 목록 조회 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 임베딩 모델 목록 조회 엔드포인트
@api_router.get("/embedding-models")
async def get_embedding_models():
    """사용 가능한 임베딩 모델 목록 반환"""
    try:
        models = [
            {
                "id": "ollama",
                "name": "로컬 Ollama",
                "model": settings.embedding_model,
                "type": "local",
                "provider": "ollama",
                "description": "내부망 로컬 Ollama 서버",
                "base_url": settings.ollama_base_url
            }
        ]
        
        # Azure OpenAI 모델 추가 (설정이 있으면 포함)
        if settings.aoai_endpoint and settings.aoai_api_key:
            azure_models = [
                {
                    "id": "azure_embed_3_large",
                    "name": "Azure OpenAI Embedding 3 Large",
                    "model": settings.aoai_deploy_embed_3_large,
                    "type": "cloud",
                    "provider": "azure_openai",
                    "description": "Azure OpenAI Embedding 3 Large 모델 (설정됨)",
                    "dimensions": 3072,
                    "available": file_upload_service.azure_openai_service.is_available()
                },
                {
                    "id": "azure_embed_3_small",
                    "name": "Azure OpenAI Embedding 3 Small",
                    "model": settings.aoai_deploy_embed_3_small,
                    "type": "cloud",
                    "provider": "azure_openai",
                    "description": "Azure OpenAI Embedding 3 Small 모델 (설정됨)",
                    "dimensions": 1536,
                    "available": file_upload_service.azure_openai_service.is_available()
                },
                {
                    "id": "azure_embed_ada",
                    "name": "Azure OpenAI Ada Embedding",
                    "model": settings.aoai_deploy_embed_ada,
                    "type": "cloud",
                    "provider": "azure_openai",
                    "description": "Azure OpenAI Ada Embedding 모델 (설정됨)",
                    "dimensions": 1536,
                    "available": file_upload_service.azure_openai_service.is_available()
                }
            ]
            models.extend(azure_models)
        else:
            # 설정이 없어도 모델 목록에 표시 (사용 불가 상태)
            azure_models = [
                {
                    "id": "azure_embed_3_large",
                    "name": "Azure OpenAI Embedding 3 Large",
                    "model": "text-embedding-3-large",
                    "type": "cloud",
                    "provider": "azure_openai",
                    "description": "Azure OpenAI Embedding 3 Large 모델 (설정 필요)",
                    "dimensions": 3072,
                    "available": False
                },
                {
                    "id": "azure_embed_3_small",
                    "name": "Azure OpenAI Embedding 3 Small",
                    "model": "text-embedding-3-small",
                    "type": "cloud",
                    "provider": "azure_openai",
                    "description": "Azure OpenAI Embedding 3 Small 모델 (설정 필요)",
                    "dimensions": 1536,
                    "available": False
                },
                {
                    "id": "azure_embed_ada",
                    "name": "Azure OpenAI Ada Embedding",
                    "model": "text-embedding-ada-002",
                    "type": "cloud",
                    "provider": "azure_openai",
                    "description": "Azure OpenAI Ada Embedding 모델 (설정 필요)",
                    "dimensions": 1536,
                    "available": False
                }
            ]
            models.extend(azure_models)
        
        return {"embedding_models": models}
    except Exception as e:
        logger.error(f"임베딩 모델 목록 조회 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Azure OpenAI 연결 테스트 엔드포인트
@api_router.get("/azure-openai/test")
async def test_azure_openai_connection():
    """Azure OpenAI 연결 테스트"""
    try:
        is_available = file_upload_service.azure_openai_service.is_available()
        test_result = file_upload_service.azure_openai_service.test_connection()
        
        return {
            "is_available": is_available,
            "test_result": test_result,
            "endpoint": settings.aoai_endpoint,
            "api_key_set": bool(settings.aoai_api_key),
            "api_version": settings.aoai_api_version
        }
    except Exception as e:
        logger.error(f"Azure OpenAI 연결 테스트 오류: {str(e)}")
        return {
            "is_available": False,
            "test_result": False,
            "error": str(e),
            "endpoint": settings.aoai_endpoint,
            "api_key_set": bool(settings.aoai_api_key),
            "api_version": settings.aoai_api_version
        }

# 임베딩 전략 조회 엔드포인트
@api_router.get("/embedding-strategies/{document_type}")
async def get_embedding_strategy(document_type: str):
    """특정 문서 유형의 임베딩 전략 정보 반환"""
    try:
        strategy = file_upload_service.get_embedding_strategy(document_type)
        return {"embedding_strategy": strategy}
    except Exception as e:
        logger.error(f"임베딩 전략 조회 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 모든 임베딩 전략 조회 엔드포인트
@api_router.get("/embedding-strategies")
async def get_all_embedding_strategies():
    """모든 문서 유형의 임베딩 전략 정보 반환"""
    try:
        strategies = file_upload_service.get_all_embedding_strategies()
        return {"embedding_strategies": strategies}
    except Exception as e:
        logger.error(f"모든 임베딩 전략 조회 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 임베딩 전략 저장 엔드포인트
@api_router.put("/embedding-strategies/{document_type}")
async def update_embedding_strategy(document_type: str, strategy: Dict[str, Any]):
    """특정 문서 유형의 임베딩 전략 업데이트"""
    try:
        updated_strategy = file_upload_service.update_embedding_strategy(document_type, strategy)
        return {"message": "임베딩 전략이 업데이트되었습니다.", "strategy": updated_strategy}
    except Exception as e:
        logger.error(f"임베딩 전략 업데이트 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 커스텀 임베딩 전략으로 파일 업로드 엔드포인트
@api_router.post("/upload-with-custom-strategy")
async def upload_file_with_custom_strategy(
    file: UploadFile = File(...), 
    document_type: str = Form("general"),
    chunk_size: int = Form(1000),
    chunk_overlap: int = Form(200),
    separators: str = Form("\\n\\n,\\n, ,"),
    splitting_method: str = Form("general"),
    description: str = Form("")
):
    """커스텀 임베딩 전략으로 PDF 파일 업로드 및 임베딩"""
    try:
        # 파일명 확인
        if not file.filename:
            raise HTTPException(status_code=400, detail="파일명이 필요합니다.")
            
        # 파일 확장자 확인
        if not file.filename.endswith('.pdf'):
            raise HTTPException(status_code=400, detail="PDF 파일만 업로드 가능합니다.")
        
        # 파일 크기 확인 (10MB 제한)
        file_content = await file.read()
        if len(file_content) > 10 * 1024 * 1024:  # 10MB
            raise HTTPException(status_code=400, detail="파일 크기는 10MB를 초과할 수 없습니다.")
        
        # 파일 저장
        file_path = UPLOAD_DIR / file.filename
        with open(file_path, "wb") as buffer:
            buffer.write(file_content)
        
        # 커스텀 임베딩 전략 구성
        custom_strategy = {
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "separators": separators.split(",") if separators else ["\n\n", "\n", " ", ""],
            "splitting_method": splitting_method,
            "description": description if description else f"커스텀 전략 ({chunk_size}/{chunk_overlap})"
        }
        
        # 파일 처리 및 임베딩 (커스텀 전략 포함)
        result = await file_upload_service.process_file_with_custom_strategy(
            file_path, document_type, custom_strategy
        )
        
        return {
            "message": "커스텀 전략으로 파일 업로드 및 임베딩 완료",
            "filename": file.filename,
            "document_type": document_type,
            "custom_strategy": custom_strategy,
            "chunks_count": result["chunks_count"],
            "processing_time": result["processing_time"]
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"커스텀 전략 파일 업로드 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 질의응답 엔드포인트 (GET)
@api_router.get("/qa")
async def qa_get(question: str = Query(...)):
    """질의응답 처리 (GET 방식)"""
    try:
        result = await qa_service.process_question(question)
        return result
    except Exception as e:
        logger.error(f"질의응답 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 질의응답 엔드포인트 (POST)
@api_router.post("/qa")
async def qa_post(request: QARequest):
    """질의응답 처리 (POST 방식, 모델 선택 가능)"""
    try:
        model_id = request.model_id or "local_ollama"
        result = await qa_service.process_question(request.question, model_id)
        return {
            "success": True,
            "answer": result["answer"],
            "source_documents": result["source_documents"],
            "chunk_ids": result["chunk_ids"],
            "context_length": result["context_length"],
            "total_results": result["total_results"],
            "model_used": result["model_used"]
        }
    except Exception as e:
        logger.error(f"질의응답 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/qa/category")
async def qa_category_post(request: CategorySearchRequest):
    """카테고리별 질의응답 처리"""
    try:
        logger.info(f"카테고리별 질의응답 처리 시작: {request.question[:50]}... (카테고리: {request.category}, 법률유형: {request.legal_subtype})")
        
        # 카테고리별 검색
        search_results = await qa_service.search_by_category(
            request.question, 
            request.category, 
            request.legal_subtype
        )
        
        # 컨텍스트 구성
        context = qa_service._build_context(search_results)
        
        # LLM 응답 생성 (기본 모델 사용)
        answer = await qa_service._query_llm(request.question, context, "local_ollama")
        
        result = {
            "answer": answer,
            "source_documents": qa_service._prepare_source_documents(search_results),
            "search_results": search_results,
            "category": request.category,
            "legal_subtype": request.legal_subtype
        }
        
        logger.info(f"카테고리별 질의응답 처리 완료: {len(search_results)}개 결과")
        return result
        
    except Exception as e:
        logger.error(f"카테고리별 질의응답 처리 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=f"카테고리별 질의응답 처리 중 오류가 발생했습니다: {str(e)}")

# 멀티 에이전트 질의응답 엔드포인트 (POST)
# 문서별 에이전트 질의응답 엔드포인트 (POST)
@api_router.post("/qa/document-agent")
async def qa_document_agent_post(request: QARequest):
    """문서별 에이전트 질의응답 처리 (POST 방식)"""
    try:
        result = await qa_service.process_question_document_agent(request.question)
        return result
    except Exception as e:
        logger.error(f"문서별 에이전트 질의응답 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 특정 문서 에이전트 질의응답 엔드포인트 (POST)
@api_router.post("/qa/document-agent/{document_name}")
async def qa_specific_document_agent_post(document_name: str, request: QARequest):
    """특정 문서 에이전트 질의응답 처리 (POST 방식)"""
    try:
        result = await qa_service.process_question_document_agent(request.question, document_name)
        return result
    except Exception as e:
        logger.error(f"특정 문서 에이전트 질의응답 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 문서별 에이전트 상태 조회 엔드포인트
@api_router.get("/document-agents/status")
async def get_document_agents_status():
    """문서별 에이전트 상태 조회"""
    try:
        result = await qa_service.get_document_agent_status()
        return result
    except Exception as e:
        logger.error(f"문서별 에이전트 상태 조회 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 유형별 에이전트 질의응답 엔드포인트 (POST)
@api_router.post("/qa/type-agent")
async def qa_type_agent_post(request: QARequest):
    """유형별 에이전트 질의응답 처리 (POST 방식)"""
    try:
        result = await qa_service.process_question_document_agent(request.question)
        return result
    except Exception as e:
        logger.error(f"유형별 에이전트 질의응답 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 특정 유형 에이전트 질의응답 엔드포인트 (POST)
@api_router.post("/qa/type-agent/{document_type}")
async def qa_specific_type_agent_post(document_type: str, request: QARequest):
    """특정 유형 에이전트 질의응답 처리 (POST 방식)"""
    try:
        result = await qa_service.process_question_type_agent(request.question, document_type)
        return result
    except Exception as e:
        logger.error(f"특정 유형 에이전트 질의응답 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/qa/multi-agent")
async def qa_multi_agent_post(request: QARequest):
    """멀티 에이전트 질의응답 처리 (POST 방식)"""
    try:
        result = await qa_service.process_question_multi_agent(request.question)
        return result
    except Exception as e:
        logger.error(f"멀티 에이전트 질의응답 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 하이브리드 모드 질의응답 엔드포인트 (POST)
@api_router.post("/qa/hybrid")
async def qa_hybrid_post(request: QARequest):
    """하이브리드 모드 질의응답 처리 (POST 방식) - 문서별 에이전트 + 멀티에이전트 결합"""
    try:
        result = await qa_service.process_question_hybrid(request.question)
        return result
    except Exception as e:
        logger.error(f"하이브리드 모드 질의응답 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 특정 문서 하이브리드 모드 질의응답 엔드포인트 (POST)
@api_router.post("/qa/hybrid/{document_name}")
async def qa_hybrid_specific_document_post(document_name: str, request: QARequest):
    """특정 문서 하이브리드 모드 질의응답 처리 (POST 방식)"""
    try:
        result = await qa_service.process_question_hybrid(request.question, document_name)
        return result
    except Exception as e:
        logger.error(f"특정 문서 하이브리드 모드 질의응답 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 모니터링 엔드포인트
@api_router.get("/monitoring")
async def get_monitoring():
    """시스템 모니터링 데이터 조회"""
    try:
        result = await monitoring_service.get_system_status()
        return result
    except Exception as e:
        logger.error(f"모니터링 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 파일 목록 조회 엔드포인트
@api_router.get("/files")
async def get_files():
    """업로드된 파일 목록 조회"""
    try:
        files = []
        for file_path in UPLOAD_DIR.glob("*.pdf"):
            stat = file_path.stat()
            
            # 카테고리 하위 폴더까지 재귀적으로 메타데이터 파일 검색
            metadata_matches = list(VECTOR_INDEX_DIR.rglob(f"{file_path.stem}_metadata.json"))
            chunks_count = 0
            document_type = "general"  # 기본값
            
            if metadata_matches:
                metadata_file = metadata_matches[0]
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                    chunks_count = len(metadata.get('chunks', []))
                    document_type = metadata.get('document_type', 'general')
            
            files.append({
                "filename": file_path.name,
                "size": stat.st_size,
                "upload_date": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                "chunks_count": chunks_count,
                "document_type": document_type
            })
        
        return {"files": files}
    
    except Exception as e:
        logger.error(f"파일 목록 조회 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 파일 청크 목록 조회 엔드포인트
@api_router.get("/file-chunks")
async def get_file_chunks(filename: str = Query(...)):
    """특정 파일의 청크 리스트 반환 (메타데이터 포함)"""
    try:
        file_stem = Path(filename).stem
        # 카테고리 하위 폴더까지 재귀적으로 메타데이터 파일 검색
        metadata_matches = list(VECTOR_INDEX_DIR.rglob(f"{file_stem}_metadata.json"))
        if not metadata_matches:
            raise HTTPException(status_code=404, detail="파일 메타데이터를 찾을 수 없습니다.")
        metadata_file = metadata_matches[0]
        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        chunks = metadata.get('chunks', [])
        
        # 청크 정보를 더 상세히 구성
        detailed_chunks = []
        for i, chunk in enumerate(chunks):
            chunk_metadata = chunk.get('metadata', {})
            
            # 메타데이터에서 주요 정보 추출
            detailed_chunk = {
                "chunk_id": chunk.get("chunk_id", f"chunk_{i}"),
                "content": chunk.get("content", ""),
                "chunk_type": chunk.get("chunk_type", "text"),
                "metadata": chunk_metadata,
                # 주요 메타데이터 필드들을 별도로 추출
                "article_number": chunk_metadata.get("article_number", ""),
                "article_title": chunk_metadata.get("article_title", ""),
                "paragraph_symbol": chunk_metadata.get("paragraph_symbol", ""),
                "requirement_id": chunk_metadata.get("requirement_id", ""),
                "page_number": chunk_metadata.get("page_number", ""),
                "chunk_index": chunk_metadata.get("chunk_index", i),
                "keywords": chunk_metadata.get("keywords", []),
                "legal_patterns": chunk_metadata.get("legal_patterns", []),
                "content_type": chunk_metadata.get("content_type", ""),
                "special_patterns": chunk_metadata.get("special_patterns", []),
                "image_id": chunk_metadata.get("image_id", ""),
                "image_type": chunk_metadata.get("image_type", ""),
                "base64_data": chunk_metadata.get("base64_data", ""),
                "document_type": chunk_metadata.get("document_type", ""),
                "processing_info": {
                    "chunk_size": len(chunk.get("content", "")),
                    "has_metadata": bool(chunk_metadata),
                    "metadata_keys": list(chunk_metadata.keys()) if chunk_metadata else []
                }
            }
            detailed_chunks.append(detailed_chunk)
        
        return {
            "filename": filename,
            "chunks_count": len(chunks),
            "document_type": metadata.get("document_type", "general"),
            "embedding_strategy": metadata.get("embedding_strategy", {}),
            "processing_date": metadata.get("processing_date", ""),
            "images_count": metadata.get("images_count", 0),
            "chunks": detailed_chunks
        }
    
    except Exception as e:
        logger.error(f"파일 청크 조회 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 벡터 DB 초기화 엔드포인트
@api_router.post("/reset-vector-db")
async def reset_vector_db():
    """벡터 DB 초기화"""
    try:
        # 벡터 인덱스 디렉토리 내용 삭제
        if VECTOR_INDEX_DIR.exists():
            shutil.rmtree(VECTOR_INDEX_DIR)
        VECTOR_INDEX_DIR.mkdir(exist_ok=True)
        
        # 서비스 인스턴스 재초기화
        global file_upload_service, qa_service
        file_upload_service = FileUploadService()
        qa_service = QAService()
        
        return {"message": "벡터 DB가 초기화되었습니다."}
    
    except Exception as e:
        logger.error(f"벡터 DB 초기화 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 모든 파일 삭제 엔드포인트
@api_router.post("/delete-all-files")
async def delete_all_files():
    """업로드된 파일 전체 삭제"""
    try:
        # 업로드 디렉토리 내용 삭제
        if UPLOAD_DIR.exists():
            shutil.rmtree(UPLOAD_DIR)
        UPLOAD_DIR.mkdir(exist_ok=True)
        
        # 벡터 인덱스 디렉토리 내용 삭제
        if VECTOR_INDEX_DIR.exists():
            shutil.rmtree(VECTOR_INDEX_DIR)
        VECTOR_INDEX_DIR.mkdir(exist_ok=True)
        
        # 서비스 인스턴스 재초기화
        global file_upload_service, qa_service
        file_upload_service = FileUploadService()
        qa_service = QAService()
        
        return {"message": "모든 파일이 삭제되었습니다."}
    
    except Exception as e:
        logger.error(f"파일 삭제 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 파일별 이미지 정보 조회 엔드포인트
@api_router.get("/images/{filename}")
async def get_file_images(filename: str):
    """파일의 모든 이미지 정보 조회"""
    try:
        images = await image_processing_service.get_file_images(filename)
        return {"filename": filename, "images": images}
    
    except Exception as e:
        logger.error(f"이미지 정보 조회 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 모든 이미지 정보 조회 엔드포인트
@api_router.get("/images")
async def get_all_images():
    """모든 파일의 이미지 정보 조회"""
    try:
        all_images = await image_processing_service.get_all_images()
        return {"images": all_images}
    
    except Exception as e:
        logger.error(f"전체 이미지 정보 조회 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 이미지 미리보기 엔드포인트
@api_router.get("/image-preview/{filename}")
async def get_image_preview(filename: str):
    """이미지 미리보기 URL 생성"""
    try:
        preview_url = await image_processing_service.generate_image_preview(filename)
        return {"preview_url": preview_url}
    
    except Exception as e:
        logger.error(f"이미지 미리보기 생성 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 멀티 에이전트 시스템 상태 조회 엔드포인트
@api_router.get("/multi-agent/status")
async def get_multi_agent_status():
    """멀티 에이전트 시스템 상태 조회"""
    try:
        multi_agent_status = {
            "status": "active",
            "total_agents": 6,
            "agent_types": {
                "document_analyst": {
                    "name": "문서 분석 에이전트",
                    "status": "active",
                    "description": "문서 구조 분석 및 핵심 정보 추출",
                    "capabilities": ["문서 구조 분석", "핵심 정보 추출", "컨텍스트 파악"],
                    "model": "orieg/gemma3-tools:27b"
                },
                "search_agent": {
                    "name": "검색 에이전트",
                    "status": "active",
                    "description": "벡터 DB 검색 및 관련 정보 수집",
                    "capabilities": ["벡터 검색", "관련 정보 수집", "컨텍스트 확장"],
                    "model": "orieg/gemma3-tools:27b"
                },
                "reasoning_agent": {
                    "name": "추론 에이전트",
                    "status": "active",
                    "description": "논리적 추론 및 정보 분석",
                    "capabilities": ["논리적 추론", "정보 분석", "결론 도출"],
                    "model": "orieg/gemma3-tools:27b"
                },
                "answer_generator": {
                    "name": "답변 생성 에이전트",
                    "status": "active",
                    "description": "최종 답변 생성 및 포맷팅",
                    "capabilities": ["답변 생성", "포맷팅", "구조화"],
                    "model": "orieg/gemma3-tools:27b"
                },
                "validator": {
                    "name": "검증 에이전트",
                    "status": "active",
                    "description": "답변 품질 검증 및 정확성 확인",
                    "capabilities": ["품질 검증", "정확성 확인", "개선 제안"],
                    "model": "orieg/gemma3-tools:27b"
                },
                "coordinator": {
                    "name": "조정 에이전트",
                    "status": "active",
                    "description": "워크플로 조정 및 최종 결과 통합",
                    "capabilities": ["워크플로 조정", "결과 통합", "품질 관리"],
                    "model": "orieg/gemma3-tools:27b"
                }
            },
            "workflow": {
                "stages": [
                    {"name": "문서 분석", "agent": "document_analyst", "order": 1},
                    {"name": "검색", "agent": "search_agent", "order": 2},
                    {"name": "추론", "agent": "reasoning_agent", "order": 3},
                    {"name": "답변 생성", "agent": "answer_generator", "order": 4},
                    {"name": "검증", "agent": "validator", "order": 5},
                    {"name": "조정", "agent": "coordinator", "order": 6}
                ]
            }
        }
        
        return multi_agent_status
    
    except Exception as e:
        logger.error(f"멀티 에이전트 상태 조회 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 전체 에이전트 구성도 조회 엔드포인트
@api_router.get("/agents/architecture")
async def get_agent_architecture():
    """전체 에이전트 시스템 구성도 조회"""
    try:
        # 멀티 에이전트 상태 조회
        multi_agent_response = await get_multi_agent_status()
        
        # 문서 에이전트 상태 조회
        document_agent_response = await get_document_agents_status()
        
        architecture = {
            "timestamp": datetime.now().isoformat(),
            "multi_agent_system": multi_agent_response,
            "document_agent_system": document_agent_response,
            "system_integration": {
                "total_agents": multi_agent_response["total_agents"] + document_agent_response["total_types"],
                "processing_modes": [
                    {"name": "Basic QA", "description": "단순 검색 + LLM 처리"},
                    {"name": "Multi-Agent", "description": "6단계 멀티 에이전트 워크플로"},
                    {"name": "Document-Specific", "description": "문서별 특화 에이전트"},
                    {"name": "Type-Based", "description": "문서 유형별 에이전트"},
                    {"name": "Hybrid", "description": "문서 에이전트 + 멀티 에이전트 통합"}
                ],
                "data_flow": {
                    "input": "사용자 질문",
                    "processing": "에이전트 시스템",
                    "output": "구조화된 답변"
                }
            }
        }
        
        return architecture
    
    except Exception as e:
        logger.error(f"에이전트 구성도 조회 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# API 라우터를 메인 앱에 포함
app.include_router(api_router)


@app.on_event("startup")
async def startup_event():
    """애플리케이션 시작 시 설정 정보 출력"""
    logger.info("PDF QA System 시작 중...")
    if settings.is_development():
        settings.print_config()
    logger.info("설정 로드 완료")


# 애플리케이션 시작
if __name__ == "__main__":
    uvicorn.run(app, host=settings.backend_host, port=settings.backend_port, log_level=settings.log_level.lower()) 
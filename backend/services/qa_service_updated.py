import re
import json
import requests
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import logging
from datetime import datetime

from .file_upload_service import FileUploadService
from .multi_agent_service import MultiAgentQAService
from .document_agent_manager import DocumentAgentManager
from config.settings import settings

logger = logging.getLogger(__name__)

class QAService:
    def __init__(self):
        self.file_upload_service = FileUploadService()
        self.multi_agent_service = MultiAgentQAService()
        self.document_agent_manager = DocumentAgentManager()
        self.vector_index_dir = settings.vector_index_dir
        
        # 설정에서 Ollama 관련 값 가져오기
        self.ollama_base_url = settings.ollama_base_url
        self.llm_model = settings.llm_model
        
        # 설정에서 성능 관련 값 가져오기
        self.max_retries = settings.max_retries
        self.retry_delay = settings.retry_delay
        self.health_check_timeout = settings.health_check_timeout
        self.max_context_length = settings.max_context_length
        
        # 요구사항 패턴
        self.requirement_patterns = [
            r'[A-Z]{3}-\d{3}',  # ECR-001, SFR-051, DAR-010 등
            r'[A-Z]{2,4}-\d{2,4}',  # 다양한 요구사항 형식
        ]
        
        # 한글/영문 단어 추출 패턴
        self.korean_pattern = r'[가-힣]+'
        self.english_pattern = r'[a-zA-Z]+'
        
        # 문서별 에이전트 초기화 (지연 초기화)
        self._document_agents_initialized = False
        
        # 설정 정보 로깅
        logger.info(f"QAService 초기화 완료 - 환경: {settings.environment}")
        logger.debug(f"Ollama URL: {self.ollama_base_url}")
        logger.debug(f"최대 재시도: {self.max_retries}")
        
    async def _check_ollama_health(self) -> bool:
        """Ollama 서버 헬스체크"""
        try:
            response = requests.get(
                f"{self.ollama_base_url}/api/tags",
                timeout=self.health_check_timeout
            )
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"Ollama 헬스체크 실패: {str(e)}")
            return False
        
    async def _initialize_document_agents(self):
        """문서별 에이전트 초기화"""
        if not self._document_agents_initialized:
            try:
                await self.document_agent_manager.initialize()
                self._document_agents_initialized = True
                logger.info("📋 문서별 에이전트 초기화 완료")
            except Exception as e:
                logger.error(f"❌ 문서별 에이전트 초기화 오류: {str(e)}")
        
    async def process_question(self, question: str) -> Dict[str, Any]:
        """질의응답 처리"""
        try:
            logger.info(f"질의응답 처리 시작: {question[:50]}...")
            
            # 1. 요구사항 ID 직접 검색
            requirement_results = await self._search_by_requirement_id(question)
            
            # 2. 키워드 기반 필터링
            keywords = self._extract_keywords(question)
            keyword_results = await self._search_by_keywords(keywords) if keywords else []
            
            # 3. 유사도 기반 검색
            similarity_results = await self.file_upload_service.search_similar_chunks(question, top_k=10)
            
            # 4. 결과 결합 및 중복 제거
            all_results = self._combine_and_deduplicate_results(
                requirement_results, keyword_results, similarity_results
            )
            
            # 5. 컨텍스트 구성
            context = self._build_context(all_results)
            
            # 6. LLM 질의응답
            answer = await self._query_llm(question, context)
            
            # 7. 소스 문서 정리
            source_documents = self._prepare_source_documents(all_results)
            
            return {
                "answer": answer,
                "source_documents": source_documents,
                "total_chunks_found": len(all_results),
                "context_length": len(context),
                "status": "success"
            }
            
        except Exception as e:
            logger.error(f"질의응답 처리 오류: {str(e)}")
            return {
                "answer": f"죄송합니다. 질의응답 처리 중 오류가 발생했습니다: {str(e)}",
                "source_documents": [],
                "total_chunks_found": 0,
                "context_length": 0,
                "status": "error",
                "error_message": str(e)
            }

    async def process_question_multi_agent(self, question: str) -> Dict[str, Any]:
        """멀티 에이전트 질의응답 처리"""
        try:
            logger.info(f"🤖 멀티 에이전트 질의응답 처리 시작: {question[:50]}...")
            return await self.multi_agent_service.process_question(question)
        except Exception as e:
            logger.error(f"멀티 에이전트 질의응답 오류: {str(e)}")
            return {
                "answer": f"죄송합니다. 멀티 에이전트 질의응답 처리 중 오류가 발생했습니다: {str(e)}",
                "source_documents": [],
                "total_chunks_found": 0,
                "multiAgentInfo": {},
                "status": "error",
                "error_message": str(e)
            }

    async def process_question_document_agent(
        self, 
        question: str, 
        target_document: Optional[str] = None,
        target_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """문서별 에이전트 질의응답 처리"""
        try:
            await self._initialize_document_agents()
            logger.info(f"📋 문서별 에이전트 질의응답 처리 시작: {question[:50]}...")
            
            return await self.document_agent_manager.route_question(
                question, target_document, target_type
            )
        except Exception as e:
            logger.error(f"문서별 에이전트 질의응답 오류: {str(e)}")
            return {
                "answer": f"죄송합니다. 문서별 에이전트 질의응답 처리 중 오류가 발생했습니다: {str(e)}",
                "source_documents": [],
                "total_chunks_found": 0,
                "documentAgentInfo": {},
                "status": "error",
                "error_message": str(e)
            }

    async def _query_llm(self, question: str, context: str) -> str:
        """설정을 활용한 LLM 질의응답"""
        prompt = f"""다음 문서들을 참고하여 질문에 답변해주세요.

관련 문서 내용:
{context}

질문: {question}

답변 시 다음 사항을 지켜주세요:
1. 문서의 내용만을 바탕으로 정확하게 답변해주세요.
2. 요구사항 ID(예: SFR-051, ECR-001 등)가 있다면 반드시 포함해주세요.
3. 구체적인 수치나 기준이 있다면 정확히 명시해주세요.
4. 문서에서 찾을 수 없는 내용은 "문서에서 관련 정보를 찾을 수 없습니다"라고 해주세요.
5. 답변은 한국어로 해주세요.

답변:"""
        
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    f"{self.ollama_base_url}/api/generate",
                    json={
                        "model": self.llm_model,
                        "prompt": prompt,
                        "stream": False
                    },
                    timeout=settings.llm_request_timeout
                )
                
                if response.status_code == 200:
                    result = response.json()
                    return result.get('response', '응답을 생성할 수 없습니다.')
                else:
                    logger.warning(f"LLM 응답 오류: {response.status_code}")
                    
            except requests.exceptions.Timeout:
                logger.warning(f"LLM 요청 타임아웃 (시도 {attempt + 1}/{self.max_retries})")
            except requests.exceptions.ConnectionError:
                logger.warning(f"LLM 서버 연결 오류 (시도 {attempt + 1}/{self.max_retries})")
            except Exception as e:
                logger.warning(f"LLM 호출 오류 (시도 {attempt + 1}/{self.max_retries}): {str(e)}")
            
            if attempt < self.max_retries - 1:
                await asyncio.sleep(self.retry_delay)
        
        return "죄송합니다. LLM 서버에 연결할 수 없습니다. 잠시 후 다시 시도해주세요."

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

logger = logging.getLogger(__name__)

class QAService:
    def __init__(self):
        self.file_upload_service = FileUploadService()
        self.multi_agent_service = MultiAgentQAService()
        self.document_agent_manager = DocumentAgentManager()
        self.vector_index_dir = Path("vector_index")
        
        # Ollama 설정
        self.ollama_base_url = "http://10.250.141.23:11434"
        self.llm_model = "orieg/gemma3-tools:27b"
        
        # 재시도 설정
        self.max_retries = 3
        self.retry_delay = 1.0
        
        # 컨텍스트 길이 제한
        self.max_context_length = 8000
        
        # 요구사항 패턴
        self.requirement_patterns = [
            r'[A-Z]{3}-\d{3}',  # ECR-001, SFR-051, DAR-010 등
            r'[A-Z]{2,4}-\d{2,4}',  # 다양한 요구사항 형식
        ]
        
        # 한글/영문 단어 추출 패턴
        self.korean_pattern = r'[가-힣]+'
        self.english_pattern = r'[a-zA-Z]+'
        
        # 문서별 에이전트 초기화
        asyncio.create_task(self._initialize_document_agents())
        
    async def _initialize_document_agents(self):
        """문서별 에이전트 초기화"""
        try:
            await self.document_agent_manager.initialize()
            logger.info("✅ 문서별 에이전트 초기화 완료")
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
            
            # 8. 청크 ID 추출
            chunk_ids = [result.get("chunk_id", "") for result in all_results[:5]]
            
            result = {
                "answer": answer,
                "source_documents": source_documents,
                "chunk_ids": chunk_ids,
                "context_length": len(context),
                "total_results": len(all_results)
            }
            
            logger.info(f"질의응답 처리 완료: {len(all_results)}개 결과")
            return result
            
        except Exception as e:
            logger.error(f"질의응답 처리 오류: {str(e)}")
            return {
                "answer": f"죄송합니다. 질의응답 처리 중 오류가 발생했습니다: {str(e)}",
                "source_documents": [],
                "chunk_ids": [],
                "context_length": 0,
                "total_results": 0
            }
    
    async def process_question_multi_agent(self, question: str) -> Dict[str, Any]:
        """멀티 에이전트 질의응답 처리"""
        try:
            logger.info(f"🤖 멀티 에이전트 질의응답 처리 시작: {question[:50]}...")
            
            # 멀티 에이전트 시스템 호출
            result = await self.multi_agent_service.process_question(question)
            
            # 결과 형식 통일 (기존 API와 호환)
            formatted_result = {
                "answer": result.get("answer", ""),
                "source_documents": result.get("context_documents", []),
                "chunk_ids": [],  # 멀티 에이전트 결과에서 추출 필요
                "context_length": len(result.get("context_documents", [])),
                "total_results": len(result.get("context_documents", [])),
                
                # 멀티 에이전트 전용 정보
                "multi_agent_info": {
                    "confidence_score": result.get("confidence_score", 0.0),
                    "processing_time": result.get("processing_time", 0.0),
                    "agent_results": result.get("agent_results", {}),
                    "validation_results": result.get("validation_results", {}),
                    "improvement_suggestions": result.get("improvement_suggestions", []),
                    "metadata": result.get("metadata", {})
                }
            }
            
            logger.info(f"🤖 멀티 에이전트 질의응답 처리 완료 (신뢰도: {result.get('confidence_score', 0.0):.2f})")
            return formatted_result
            
        except Exception as e:
            logger.error(f"❌ 멀티 에이전트 질의응답 처리 오류: {str(e)}")
            return {
                "answer": f"죄송합니다. 멀티 에이전트 질의응답 처리 중 오류가 발생했습니다: {str(e)}",
                "source_documents": [],
                "chunk_ids": [],
                "context_length": 0,
                "total_results": 0,
                "multi_agent_info": {
                    "confidence_score": 0.0,
                    "processing_time": 0.0,
                    "agent_results": {},
                    "validation_results": {},
                    "improvement_suggestions": [],
                    "metadata": {}
                }
            }
    
    async def process_question_document_agent(self, question: str, target_document: Optional[str] = None) -> Dict[str, Any]:
        """문서별 에이전트 질의응답 처리"""
        try:
            logger.info(f"📋 문서별 에이전트 질의응답 처리 시작: {question[:50]}...")
            
            # 문서별 에이전트 호출
            result = await self.document_agent_manager.route_question(question, target_document)
            
            # 결과 형식 통일 (기존 API와 호환)
            formatted_result = {
                "answer": result.get("answer", ""),
                "source_documents": result.get("context_documents", []),
                "chunk_ids": [],  # 문서별 에이전트 결과에서 추출 필요
                "context_length": len(result.get("context_documents", [])),
                "total_results": len(result.get("context_documents", [])),
                
                # 문서별 에이전트 전용 정보
                "document_agent_info": {
                    "document_type": result.get("document_type", ""),
                    "document_info": result.get("document_info", {}),
                    "validation_result": result.get("validation_result", {}),
                    "specialized_config": result.get("specialized_config", {}),
                    "agent_metadata": result.get("agent_metadata", {})
                }
            }
            
            logger.info(f"📋 문서별 에이전트 질의응답 처리 완료")
            return formatted_result
            
        except Exception as e:
            logger.error(f"❌ 문서별 에이전트 질의응답 처리 오류: {str(e)}")
            return {
                "answer": f"죄송합니다. 문서별 에이전트 질의응답 처리 중 오류가 발생했습니다: {str(e)}",
                "source_documents": [],
                "chunk_ids": [],
                "context_length": 0,
                "total_results": 0,
                "document_agent_info": {
                    "document_type": "",
                    "document_info": {},
                    "validation_result": {},
                    "specialized_config": {},
                    "agent_metadata": {}
                }
            }
    
    def get_document_agent_status(self) -> Dict[str, Any]:
        """문서별 에이전트 상태 조회"""
        return self.document_agent_manager.get_agent_status()

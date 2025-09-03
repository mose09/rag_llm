import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime

from .file_upload_service import FileUploadService
from .multi_agent_service import MultiAgentQAService
from .document_agent_manager import DocumentAgentManager
from .external_llm_service import ExternalLLMService
from .azure_openai_service import AzureOpenAIService
from .search_service import SearchService
from .context_service import ContextService
from .llm_service import LLMService
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils.cache_manager import get_cache_manager, cache_result

logger = logging.getLogger(__name__)

class QAService:
    def __init__(self):
        # 지연 초기화를 위해 None으로 시작
        self._file_upload_service = None
        self._multi_agent_service = None
        self._document_agent_manager = None
        self._external_llm_service = None
        self._azure_openai_service = None
        self._search_service = None
        self._context_service = None
        self._llm_service = None
        
        self.vector_index_dir = Path(__file__).parent.parent / "vector_index"
        
        # Ollama 설정
        self.ollama_base_url = "http://10.250.141.23:11434"
        self.llm_model = "orieg/gemma3-tools:27b"
        
        # 컨텍스트 길이 제한
        self.max_context_length = 8000
        
        # 문서별 에이전트 초기화 (지연 초기화)
        self._document_agents_initialized = False
        
        # 캐시 매니저
        self.cache_manager = get_cache_manager()
        
        # 카테고리별 검색 지원
        self.legal_document_types = {
            "civil_code": "민법",
            "commercial_code": "상법", 
            "criminal_code": "형법",
            "civil_procedure": "민사소송법",
            "criminal_procedure": "형사소송법",
            "administrative": "행정법",
            "labor": "노동법",
            "tax": "세법",
            "constitution": "헌법",
            "other": "기타 법률"
        }
    
    @property
    def file_upload_service(self):
        """지연 초기화된 FileUploadService"""
        if self._file_upload_service is None:
            self._file_upload_service = FileUploadService()
        return self._file_upload_service
    
    @property
    def multi_agent_service(self):
        """지연 초기화된 MultiAgentQAService"""
        if self._multi_agent_service is None:
            self._multi_agent_service = MultiAgentQAService()
        return self._multi_agent_service
    
    @property
    def document_agent_manager(self):
        """지연 초기화된 DocumentAgentManager"""
        if self._document_agent_manager is None:
            self._document_agent_manager = DocumentAgentManager()
        return self._document_agent_manager
    
    @property
    def external_llm_service(self):
        """지연 초기화된 ExternalLLMService"""
        if self._external_llm_service is None:
            self._external_llm_service = ExternalLLMService()
        return self._external_llm_service
    
    @property
    def azure_openai_service(self):
        """지연 초기화된 AzureOpenAIService"""
        if self._azure_openai_service is None:
            self._azure_openai_service = AzureOpenAIService()
        return self._azure_openai_service
    
    @property
    def search_service(self):
        """지연 초기화된 SearchService"""
        if self._search_service is None:
            self._search_service = SearchService(self.vector_index_dir, self.ollama_base_url)
        return self._search_service
    
    @property
    def context_service(self):
        """지연 초기화된 ContextService"""
        if self._context_service is None:
            self._context_service = ContextService(self.max_context_length)
        return self._context_service
    
    @property
    def llm_service(self):
        """지연 초기화된 LLMService"""
        if self._llm_service is None:
            self._llm_service = LLMService(
                self.ollama_base_url,
                self.llm_model,
                self.external_llm_service,
                self.azure_openai_service
            )
        return self._llm_service
        
    async def _initialize_document_agents(self):
        """문서별 에이전트 초기화"""
        if not self._document_agents_initialized:
            try:
                await self.document_agent_manager.initialize()
                self._document_agents_initialized = True
                logger.info("📋 문서별 에이전트 초기화 완료")
            except Exception as e:
                logger.error(f"❌ 문서별 에이전트 초기화 오류: {str(e)}")
                self._document_agents_initialized = True
        
    async def search_by_category(self, question: str, category: str = None, legal_subtype: str = None) -> List[Dict[str, Any]]:
        """카테고리별 검색 (위임)"""
        return await self.search_service.search_by_category(question, category, legal_subtype)
    
    async def process_question(self, question: str, model_id: str = "local_ollama") -> Dict[str, Any]:
        """질의응답 처리 (모델 선택 가능)"""
        try:
            logger.info(f"질의응답 처리 시작: {question[:50]}... (모델: {model_id})")
            
            # 1. 조문번호 검색 (메타데이터 우선) - 법령 문서용
            article_results = await self.search_service.search_by_article_number(question)
            
            # 2. 요구사항 ID 직접 검색
            requirement_results = await self.search_service.search_by_requirement_id(question)
            
            # 3. 키워드 기반 필터링
            keywords = self.search_service.extract_keywords(question)
            keyword_results = await self.search_service.search_by_keywords(keywords) if keywords else []
            
            # 4. 유사도 기반 검색
            similarity_results = await self.file_upload_service.search_similar_chunks(question, top_k=10)
            
            # 5. 결과 결합 및 중복 제거 (조문번호 검색 결과 우선)
            all_results = self.search_service.combine_and_deduplicate_results(
                article_results, requirement_results, keyword_results, similarity_results
            )
            
            # 6. 컨텍스트 구성 (법령 질문의 경우 특화 컨텍스트 적용)
            context = self.context_service.build_curated_context(question, all_results)
            if not context:
                context = self.context_service.build_context(all_results)
            
            # 7. LLM 질의응답 (선택된 모델 사용)
            answer = await self.llm_service.generate_response(question, context, model_id)
            
            # 8. 소스 문서 정리
            source_documents = self.context_service.prepare_source_documents(all_results)
            
            # 9. 청크 ID 추출
            chunk_ids = [result.get("chunk_id", "") for result in all_results[:5]]
            
            result = {
                "answer": answer,
                "source_documents": source_documents,
                "chunk_ids": chunk_ids,
                "context_length": len(context),
                "total_results": len(all_results),
                "model_used": model_id
            }
            
            logger.info(f"질의응답 처리 완료: {len(all_results)}개 결과 (모델: {model_id})")
            return result
            
        except Exception as e:
            logger.error(f"질의응답 처리 오류: {str(e)}")
            return {
                "answer": f"죄송합니다. 질의응답 처리 중 오류가 발생했습니다: {str(e)}",
                "source_documents": [],
                "chunk_ids": [],
                "context_length": 0,
                "total_results": 0,
                "model_used": model_id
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
            
            # 문서별 에이전트 초기화 (지연 초기화)
            await self._initialize_document_agents()
            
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
    
    async def process_question_type_agent(self, question: str, document_type: str) -> Dict[str, Any]:
        """유형별 에이전트 질의응답 처리"""
        try:
            logger.info(f"📋 유형별 에이전트 질의응답 처리 시작: {question[:50]}..., 유형: {document_type}")
            
            # 문서별 에이전트 초기화 (지연 초기화)
            await self._initialize_document_agents()
            
            # 유형별 에이전트 호출
            result = await self.document_agent_manager.route_question(question, target_type=document_type)
            
            # 결과 형식 통일 (기존 API와 호환)
            formatted_result = {
                "answer": result.get("answer", ""),
                "source_documents": result.get("context_documents", []),
                "chunk_ids": [],
                "context_length": len(result.get("context_documents", [])),
                "total_results": len(result.get("context_documents", [])),
                
                # 유형별 에이전트 전용 정보
                "document_agent_info": {
                    "document_type": result.get("document_type", ""),
                    "agent_type": result.get("agent_type", ""),
                    "available_documents": result.get("available_documents", []),
                    "validation_result": result.get("validation_result", {}),
                    "specialized_config": result.get("specialized_config", {}),
                    "agent_metadata": result.get("agent_metadata", {})
                }
            }
            
            logger.info(f"📋 유형별 에이전트 질의응답 처리 완료")
            return formatted_result
            
        except Exception as e:
            logger.error(f"❌ 유형별 에이전트 질의응답 처리 오류: {str(e)}")
            return {
                "answer": f"죄송합니다. 유형별 에이전트 질의응답 처리 중 오류가 발생했습니다: {str(e)}",
                "source_documents": [],
                "chunk_ids": [],
                "context_length": 0,
                "total_results": 0,
                "document_agent_info": {
                    "document_type": document_type,
                    "agent_type": "type_based",
                    "available_documents": [],
                    "validation_result": {},
                    "specialized_config": {},
                    "agent_metadata": {}
                }
            }
    
    async def get_document_agent_status(self) -> Dict[str, Any]:
        """문서별 에이전트 상태 조회"""
        try:
            # 문서 에이전트 초기화 (지연 초기화)
            await self._initialize_document_agents()
            return self.document_agent_manager.get_agent_status()
        except Exception as e:
            logger.error(f"❌ 문서별 에이전트 상태 조회 오류: {str(e)}")
            return {
                "status": "error",
                "error": str(e),
                "documents": [],
                "active_agents": []
            }
    
    async def process_question_hybrid(self, question: str, target_document: Optional[str] = None) -> Dict[str, Any]:
        """하이브리드 모드: 문서별 에이전트 + 멀티에이전트 시스템 결합"""
        try:
            logger.info(f"🔄 하이브리드 모드 질의응답 처리 시작: {question[:50]}...")
            
            # 문서별 에이전트 초기화 (지연 초기화)
            await self._initialize_document_agents()
            
            # 1단계: 문서별 에이전트로 문서 유형 분류 및 전문화된 컨텍스트 준비
            document_context = await self._prepare_document_context(question, target_document)
            
            # 2단계: 멀티에이전트 시스템에 문서별 컨텍스트 전달하여 고도화된 처리
            multi_agent_result = await self._process_with_multi_agent_enhanced(question, document_context)
            
            # 3단계: 결과 통합 및 문서별 특화 후처리
            final_result = await self._integrate_hybrid_results(multi_agent_result, document_context)
            
            logger.info(f"🔄 하이브리드 모드 질의응답 처리 완료")
            return final_result
            
        except Exception as e:
            logger.error(f"❌ 하이브리드 모드 질의응답 처리 오류: {str(e)}")
            return {
                "answer": f"죄송합니다. 하이브리드 모드 질의응답 처리 중 오류가 발생했습니다: {str(e)}",
                "source_documents": [],
                "chunk_ids": [],
                "context_length": 0,
                "total_results": 0,
                "document_agent_info": {},
                "multi_agent_info": {},
                "hybrid_metadata": {
                    "mode": "hybrid",
                    "error": str(e)
                }
            }
    
    async def _prepare_document_context(self, question: str, target_document: Optional[str] = None) -> Dict[str, Any]:
        """문서별 에이전트로 전문화된 컨텍스트 준비"""
        try:
            # 문서별 에이전트 결과 획득
            doc_agent_result = await self.document_agent_manager.route_question(question, target_document)
            
            # 문서 유형별 특화 정보 추출
            document_context = {
                "document_type": doc_agent_result.get("document_type", "general"),
                "document_info": doc_agent_result.get("document_info", {}),
                "specialized_keywords": doc_agent_result.get("specialized_keywords", []),
                "context_documents": doc_agent_result.get("context_documents", []),
                "validation_criteria": doc_agent_result.get("validation_criteria", []),
                "answer_style": doc_agent_result.get("answer_style", "general"),
                "metadata": doc_agent_result.get("metadata", {})
            }
            
            return document_context
            
        except Exception as e:
            logger.error(f"❌ 문서 컨텍스트 준비 오류: {str(e)}")
            return {
                "document_type": "general",
                "document_info": {},
                "specialized_keywords": [],
                "context_documents": [],
                "validation_criteria": [],
                "answer_style": "general", 
                "metadata": {"error": str(e)}
            }
    
    async def _process_with_multi_agent_enhanced(self, question: str, document_context: Dict[str, Any]) -> Dict[str, Any]:
        """문서별 컨텍스트를 활용한 멀티에이전트 처리"""
        try:
            # 멀티에이전트 시스템에 문서별 컨텍스트 정보 전달
            enhanced_question = self._enhance_question_with_context(question, document_context)
            
            # 멀티에이전트 시스템 실행
            multi_agent_result = await self.multi_agent_service.process_question(enhanced_question)
            
            # 문서별 컨텍스트 정보를 멀티에이전트 결과에 추가
            multi_agent_result["document_context"] = document_context
            
            return multi_agent_result
            
        except Exception as e:
            logger.error(f"❌ 멀티에이전트 강화 처리 오류: {str(e)}")
            # 폴백: 기본 멀티에이전트 처리
            return await self.multi_agent_service.process_question(question)
    
    def _enhance_question_with_context(self, question: str, document_context: Dict[str, Any]) -> str:
        """문서별 컨텍스트를 활용한 질문 강화"""
        try:
            document_type = document_context.get("document_type", "general")
            specialized_keywords = document_context.get("specialized_keywords", [])
            
            # 문서 유형별 질문 강화
            context_info = f"[문서유형: {document_type}]"
            if specialized_keywords:
                context_info += f" [특화키워드: {', '.join(specialized_keywords[:3])}]"
            
            enhanced_question = f"{context_info} {question}"
            
            return enhanced_question
            
        except Exception as e:
            logger.error(f"❌ 질문 강화 오류: {str(e)}")
            return question
    
    async def _integrate_hybrid_results(self, multi_agent_result: Dict[str, Any], document_context: Dict[str, Any]) -> Dict[str, Any]:
        """하이브리드 결과 통합"""
        try:
            # 기본 결과 구조
            integrated_result = {
                "answer": multi_agent_result.get("answer", ""),
                "source_documents": multi_agent_result.get("context_documents", []),
                "chunk_ids": [],
                "context_length": len(multi_agent_result.get("context_documents", [])),
                "total_results": len(multi_agent_result.get("context_documents", [])),
                
                # 문서별 에이전트 정보
                "document_agent_info": {
                    "document_type": document_context.get("document_type", ""),
                    "document_info": document_context.get("document_info", {}),
                    "specialized_keywords": document_context.get("specialized_keywords", []),
                    "answer_style": document_context.get("answer_style", ""),
                    "validation_criteria": document_context.get("validation_criteria", [])
                },
                
                # 멀티에이전트 정보
                "multi_agent_info": {
                    "confidence_score": multi_agent_result.get("confidence_score", 0.0),
                    "processing_time": multi_agent_result.get("processing_time", 0.0),
                    "agent_results": multi_agent_result.get("agent_results", {}),
                    "validation_results": multi_agent_result.get("validation_results", {}),
                    "improvement_suggestions": multi_agent_result.get("improvement_suggestions", [])
                },
                
                # 하이브리드 메타데이터
                "hybrid_metadata": {
                    "mode": "hybrid",
                    "document_type": document_context.get("document_type", ""),
                    "processing_stages": ["document_classification", "multi_agent_processing", "result_integration"],
                    "combined_confidence": self._calculate_combined_confidence(multi_agent_result, document_context),
                    "enhanced_features": ["document_specialization", "multi_agent_validation", "hybrid_integration"]
                }
            }
            
            return integrated_result
            
        except Exception as e:
            logger.error(f"❌ 하이브리드 결과 통합 오류: {str(e)}")
            return multi_agent_result
    
    def _calculate_combined_confidence(self, multi_agent_result: Dict[str, Any], document_context: Dict[str, Any]) -> float:
        """하이브리드 모드 통합 신뢰도 계산"""
        try:
            # 멀티에이전트 신뢰도
            agent_confidence = multi_agent_result.get("confidence_score", 0.0)
            
            # 문서별 에이전트 신뢰도 (문서 유형 매칭도 기반)
            document_type = document_context.get("document_type", "general")
            doc_confidence = 0.8 if document_type != "general" else 0.5
            
            # 키워드 매칭 보너스
            specialized_keywords = document_context.get("specialized_keywords", [])
            keyword_bonus = min(len(specialized_keywords) * 0.1, 0.2)
            
            # 가중 평균 (멀티에이전트 70%, 문서별 30%) + 키워드 보너스
            combined_confidence = (agent_confidence * 0.7) + (doc_confidence * 0.3) + keyword_bonus
            
            return min(round(combined_confidence, 3), 1.0)
            
        except Exception as e:
            logger.error(f"❌ 통합 신뢰도 계산 오류: {str(e)}")
            return 0.0

    def get_qa_statistics(self) -> Dict[str, Any]:
        """질의응답 통계 조회"""
        try:
            # 실제 구현에서는 DB나 로그에서 통계를 가져올 수 있음
            stats = {
                "total_questions": 0,
                "successful_answers": 0,
                "average_response_time": 0,
                "most_common_keywords": [],
                "llm_server_status": "unknown"
            }
            
            # LLM 서버 상태 확인
            try:
                import requests
                response = requests.get(f"{self.ollama_base_url}/api/tags", timeout=5)
                if response.status_code == 200:
                    stats["llm_server_status"] = "online"
                else:
                    stats["llm_server_status"] = "offline"
            except:
                stats["llm_server_status"] = "offline"
            
            return stats
            
        except Exception as e:
            logger.error(f"질의응답 통계 조회 오류: {str(e)}")
            return {
                "total_questions": 0,
                "successful_answers": 0,
                "average_response_time": 0,
                "most_common_keywords": [],
                "llm_server_status": "unknown"
            } 
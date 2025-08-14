import re
import json
import requests
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, TypedDict
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough

from .file_upload_service import FileUploadService
from .image_processing_service import ImageProcessingService
from .external_llm_service import ExternalLLMService
from .azure_openai_service import AzureOpenAIService
from config.settings import settings

logger = logging.getLogger(__name__)

class AgentState(TypedDict):
    """에이전트 상태를 관리하는 TypedDict"""
    question: str
    original_question: str
    context_documents: List[Document]
    search_results: List[Dict[str, Any]]
    reasoning_results: Dict[str, Any]
    draft_answer: str
    validation_results: Dict[str, Any]
    final_answer: str
    metadata: Dict[str, Any]
    current_step: str
    confidence_score: float
    processing_time: float
    agent_results: Dict[str, Any]
    improvement_suggestions: List[str]

class MultiAgentQAService:
    def __init__(self):
        self.file_upload_service = FileUploadService()
        self.image_processing_service = ImageProcessingService()
        self._external_llm_service = None
        self._azure_openai_service = None
        self.vector_index_dir = settings.vector_index_dir
        
        # Ollama 설정
        self.ollama_base_url = settings.ollama_base_url
        self.llm_model = settings.llm_model
        
        # 재시도 설정
        self.max_retries = settings.max_retries
        self.retry_delay = settings.retry_delay
        
        # 컨텍스트 길이 제한
        self.max_context_length = settings.max_context_length
        
        # 성능 최적화 설정
        self.enable_parallel_processing = True
        self.enable_caching = True
        self.max_concurrent_llm_calls = 3
        self.cache_timeout = 300  # 5분
        
        # 요구사항 패턴
        self.requirement_patterns = [
            r'[A-Z]{3}-\d{3}',  # ECR-001, SFR-051, DAR-010 등
            r'[A-Z]{2,4}-\d{2,4}',  # 다양한 요구사항 형식
        ]
        
        # 한글/영문 단어 추출 패턴
        self.korean_pattern = r'[가-힣]+'
        self.english_pattern = r'[a-zA-Z]+'
        
        # 에이전트 실행 순서 정의 (병렬 처리 가능한 그룹으로 분리)
        self.agent_pipeline = [
            self._document_analysis_agent,
            self._search_agent,
            self._reasoning_agent,
            self._answer_generation_agent,
            self._validation_agent,
            self._coordinator_agent
        ]
        
        # 병렬 처리 가능한 에이전트 그룹
        self.parallel_agent_groups = [
            [self._document_analysis_agent],  # 순차 처리 (의존성)
            [self._search_agent],  # 순차 처리 (의존성)
            [self._reasoning_agent, self._answer_generation_agent],  # 병렬 처리 가능
            [self._validation_agent],  # 순차 처리 (의존성)
            [self._coordinator_agent]  # 순차 처리 (의존성)
        ]
        
        # 캐시 저장소
        self._cache = {}
        self._cache_timestamps = {}
    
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
    
    def _get_cache_key(self, key: str) -> str:
        """캐시 키 생성"""
        return f"multi_agent_{key}"
    
    def _get_from_cache(self, key: str) -> Optional[Any]:
        """캐시에서 데이터 조회"""
        if not self.enable_caching:
            return None
        
        cache_key = self._get_cache_key(key)
        if cache_key in self._cache:
            timestamp = self._cache_timestamps.get(cache_key, 0)
            if datetime.now().timestamp() - timestamp < self.cache_timeout:
                logger.info(f"캐시 히트: {key}")
                return self._cache[cache_key]
            else:
                # 캐시 만료
                del self._cache[cache_key]
                del self._cache_timestamps[cache_key]
        return None
    
    def _set_cache(self, key: str, value: Any):
        """캐시에 데이터 저장"""
        if not self.enable_caching:
            return
        
        cache_key = self._get_cache_key(key)
        self._cache[cache_key] = value
        self._cache_timestamps[cache_key] = datetime.now().timestamp()
        logger.info(f"캐시 저장: {key}")
    
    async def process_question(self, question: str, model_id: str = "local_ollama") -> Dict[str, Any]:
        """멀티 에이전트 질의응답 처리 (최적화 버전)"""
        try:
            logger.info(f"🤖 멀티 에이전트 질의응답 처리 시작: {question[:50]}... (모델: {model_id})")
            
            # 캐시 확인
            cache_key = f"question_{hash(question)}_{model_id}"
            cached_result = self._get_from_cache(cache_key)
            if cached_result:
                logger.info("캐시된 결과 사용")
                return cached_result
            
            # 초기 상태 설정
            initial_state = AgentState(
                question=question,
                original_question=question,
                context_documents=[],
                search_results=[],
                reasoning_results={},
                draft_answer="",
                validation_results={},
                final_answer="",
                metadata={"start_time": datetime.now().isoformat(), "model_id": model_id},
                current_step="document_analysis",
                confidence_score=0.0,
                processing_time=0.0,
                agent_results={},
                improvement_suggestions=[]
            )
            
            # 에이전트 파이프라인 실행 (병렬 처리 적용)
            start_time = datetime.now()
            current_state = initial_state
            
            if self.enable_parallel_processing:
                # 병렬 처리 가능한 그룹별로 실행
                for group in self.parallel_agent_groups:
                    if len(group) == 1:
                        # 단일 에이전트는 순차 처리
                        current_state = await group[0](current_state)
                    else:
                        # 여러 에이전트는 병렬 처리
                        tasks = [agent(current_state) for agent in group]
                        results = await asyncio.gather(*tasks, return_exceptions=True)
                        
                        # 결과 병합
                        for result in results:
                            if isinstance(result, dict) and not isinstance(result, Exception):
                                current_state.update(result)
            else:
                # 기존 순차 처리
                for agent in self.agent_pipeline:
                    current_state = await agent(current_state)
            
            processing_time = (datetime.now() - start_time).total_seconds()
            result = current_state
            
            # 결과 정리
            final_result = {
                "answer": result["final_answer"],
                "confidence_score": result["confidence_score"],
                "processing_time": processing_time,
                "agent_results": result["agent_results"],
                "validation_results": result["validation_results"],
                "context_documents": [
                    {
                        "filename": doc.metadata.get("filename", "Unknown"),
                        "chunk_id": doc.metadata.get("chunk_id", ""),
                        "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                        "metadata": doc.metadata,
                        "similarity_score": doc.metadata.get("similarity_score", 0),
                        "search_type": doc.metadata.get("search_type", "similarity")
                    } for doc in result["context_documents"]
                ],
                "improvement_suggestions": result["improvement_suggestions"],
                "metadata": result["metadata"]
            }
            
            # 결과 캐시 저장
            self._set_cache(cache_key, final_result)
            
            logger.info(f"✅ 멀티 에이전트 질의응답 처리 완료 (소요시간: {processing_time:.2f}초)")
            return final_result
            
        except Exception as e:
            logger.error(f"❌ 멀티 에이전트 질의응답 처리 중 오류: {str(e)}")
            return {
                "answer": "질의응답 처리 중 오류가 발생했습니다.",
                "error": str(e),
                "confidence_score": 0.0,
                "processing_time": 0.0,
                "agent_results": {},
                "validation_results": {},
                "context_documents": [],
                "improvement_suggestions": [],
                "metadata": {}
            }
    
    async def _document_analysis_agent(self, state: AgentState) -> AgentState:
        """문서 분석 에이전트"""
        try:
            logger.info("📄 문서 분석 에이전트 실행 중...")
            state["current_step"] = "document_analysis"
            
            question = state["question"]
            analysis_result = {}
            
            # 요구사항 ID 추출
            requirement_ids = self._extract_requirement_ids(question)
            analysis_result["requirement_ids"] = requirement_ids
            
            # 키워드 추출
            keywords = self._extract_keywords(question)
            analysis_result["keywords"] = keywords
            
            # 질문 분류
            question_type = self._classify_question(question)
            analysis_result["question_type"] = question_type
            
            # 우선순위 설정
            priority_score = self._calculate_priority(question, requirement_ids, keywords)
            analysis_result["priority_score"] = priority_score
            
            state["agent_results"]["document_analysis"] = analysis_result
            state["metadata"]["document_analysis_time"] = datetime.now().isoformat()
            
            logger.info(f"📄 문서 분석 완료: {len(requirement_ids)}개 요구사항, {len(keywords)}개 키워드")
            
        except Exception as e:
            logger.error(f"❌ 문서 분석 에이전트 오류: {str(e)}")
            state["agent_results"]["document_analysis"] = {"error": str(e)}
        
        return state
    
    async def _search_agent(self, state: AgentState) -> AgentState:
        """검색 에이전트"""
        try:
            logger.info("🔍 검색 에이전트 실행 중...")
            state["current_step"] = "search"
            
            analysis_result = state["agent_results"].get("document_analysis", {})
            requirement_ids = analysis_result.get("requirement_ids", [])
            keywords = analysis_result.get("keywords", [])
            
            all_results = []
            
            # 1. 요구사항 ID 기반 검색
            if requirement_ids:
                req_results = await self._search_by_requirement_id(state["question"])
                all_results.extend(req_results)
            
            # 2. 키워드 기반 검색
            if keywords:
                keyword_results = await self._search_by_keywords(keywords)
                all_results.extend(keyword_results)
            
            # 3. 벡터 유사도 검색
            vector_results = await self._search_by_vector_similarity(state["question"])
            all_results.extend(vector_results)
            
            # 중복 제거 및 정렬
            unique_results = self._remove_duplicates(all_results)
            sorted_results = self._sort_results_by_relevance(unique_results, state["question"])
            
            # 상위 결과 선택
            top_results = sorted_results[:10]
            
            state["search_results"] = top_results
            state["context_documents"] = [Document(page_content=result["content"], metadata=result) for result in top_results]
            
            search_summary = {
                "total_results": len(all_results),
                "unique_results": len(unique_results),
                "top_results": len(top_results),
                "search_strategies": ["requirement_id", "keywords", "vector_similarity"]
            }
            
            state["agent_results"]["search"] = search_summary
            state["metadata"]["search_time"] = datetime.now().isoformat()
            
            logger.info(f"🔍 검색 완료: {len(top_results)}개 결과 선택")
            
        except Exception as e:
            logger.error(f"❌ 검색 에이전트 오류: {str(e)}")
            state["agent_results"]["search"] = {"error": str(e)}
        
        return state
    
    async def _reasoning_agent(self, state: AgentState) -> AgentState:
        """추론 에이전트"""
        try:
            logger.info("🧠 추론 에이전트 실행 중...")
            state["current_step"] = "reasoning"
            
            question = state["question"]
            context_docs = state["context_documents"]
            
            model_id = state["metadata"].get("model_id", "local_ollama")
            
            # 논리적 추론
            logical_reasoning = await self._perform_logical_reasoning(question, context_docs, model_id)
            
            # 인과관계 분석
            causal_analysis = await self._perform_causal_analysis(question, context_docs, model_id)
            
            # 패턴 인식
            pattern_recognition = await self._perform_pattern_recognition(question, context_docs, model_id)
            
            reasoning_results = {
                "logical_reasoning": logical_reasoning,
                "causal_analysis": causal_analysis,
                "pattern_recognition": pattern_recognition,
                "context_relevance": self._calculate_context_relevance(question, context_docs)
            }
            
            state["reasoning_results"] = reasoning_results
            state["agent_results"]["reasoning"] = reasoning_results
            state["metadata"]["reasoning_time"] = datetime.now().isoformat()
            
            logger.info("🧠 추론 분석 완료")
            
        except Exception as e:
            logger.error(f"❌ 추론 에이전트 오류: {str(e)}")
            state["reasoning_results"] = {"error": str(e)}
            state["agent_results"]["reasoning"] = {"error": str(e)}
        
        return state
    
    async def _answer_generation_agent(self, state: AgentState) -> AgentState:
        """답변 생성 에이전트"""
        try:
            logger.info("✍️ 답변 생성 에이전트 실행 중...")
            state["current_step"] = "answer_generation"
            
            question = state["question"]
            context_docs = state["context_documents"]
            reasoning_results = state["reasoning_results"]
            
            # 질문 유형별 답변 생성
            analysis_result = state["agent_results"].get("document_analysis", {})
            question_type = analysis_result.get("question_type", "general")
            model_id = state["metadata"].get("model_id", "local_ollama")
            
            if question_type == "requirement_specific":
                answer = await self._generate_requirement_answer(question, context_docs, reasoning_results, model_id)
            elif question_type == "technical":
                answer = await self._generate_technical_answer(question, context_docs, reasoning_results, model_id)
            elif question_type == "comparison":
                answer = await self._generate_comparison_answer(question, context_docs, reasoning_results, model_id)
            else:
                answer = await self._generate_general_answer(question, context_docs, reasoning_results, model_id)
            
            state["draft_answer"] = answer
            
            generation_summary = {
                "question_type": question_type,
                "answer_length": len(answer),
                "context_used": len(context_docs),
                "reasoning_applied": len(reasoning_results)
            }
            
            state["agent_results"]["answer_generation"] = generation_summary
            state["metadata"]["answer_generation_time"] = datetime.now().isoformat()
            
            logger.info(f"✍️ 답변 생성 완료: {len(answer)}자")
            
        except Exception as e:
            logger.error(f"❌ 답변 생성 에이전트 오류: {str(e)}")
            state["draft_answer"] = "답변 생성 중 오류가 발생했습니다."
            state["agent_results"]["answer_generation"] = {"error": str(e)}
        
        return state
    
    async def _validation_agent(self, state: AgentState) -> AgentState:
        """검증 에이전트"""
        try:
            logger.info("🔍 검증 에이전트 실행 중...")
            state["current_step"] = "validation"
            
            question = state["question"]
            draft_answer = state["draft_answer"]
            context_docs = state["context_documents"]
            
            # 사실 검증
            fact_check = await self._perform_fact_check(draft_answer, context_docs)
            
            # 완성도 검증
            completeness_check = await self._perform_completeness_check(question, draft_answer)
            
            # 일관성 검증
            consistency_check = await self._perform_consistency_check(draft_answer, context_docs)
            
            # 관련성 검증
            relevance_check = await self._perform_relevance_check(question, draft_answer)
            
            validation_results = {
                "fact_check": fact_check,
                "completeness_check": completeness_check,
                "consistency_check": consistency_check,
                "relevance_check": relevance_check,
                "overall_score": (fact_check + completeness_check + consistency_check + relevance_check) / 4
            }
            
            state["validation_results"] = validation_results
            state["agent_results"]["validation"] = validation_results
            state["metadata"]["validation_time"] = datetime.now().isoformat()
            
            logger.info(f"🔍 검증 완료: 전체 점수 {validation_results['overall_score']:.2f}")
            
        except Exception as e:
            logger.error(f"❌ 검증 에이전트 오류: {str(e)}")
            state["validation_results"] = {"error": str(e), "overall_score": 0.0}
            state["agent_results"]["validation"] = {"error": str(e)}
        
        return state
    
    async def _coordinator_agent(self, state: AgentState) -> AgentState:
        """조정 에이전트"""
        try:
            logger.info("🎯 조정 에이전트 실행 중...")
            state["current_step"] = "coordinator"
            
            draft_answer = state["draft_answer"]
            validation_results = state["validation_results"]
            
            # 최종 답변 결정
            if validation_results.get("overall_score", 0) >= 0.7:
                final_answer = draft_answer
                confidence_score = validation_results.get("overall_score", 0)
            else:
                # 답변 개선
                final_answer = await self._improve_answer(draft_answer, validation_results, state)
                confidence_score = min(validation_results.get("overall_score", 0) + 0.1, 1.0)
            
            # 개선 제안 생성
            improvement_suggestions = await self._generate_improvement_suggestions(state)
            
            # 최종 메타데이터 업데이트
            state["final_answer"] = final_answer
            state["confidence_score"] = confidence_score
            state["improvement_suggestions"] = improvement_suggestions
            state["metadata"]["end_time"] = datetime.now().isoformat()
            state["metadata"]["total_agents"] = len(state["agent_results"])
            
            coordinator_summary = {
                "final_confidence": confidence_score,
                "improvement_applied": validation_results.get("overall_score", 0) < 0.7,
                "suggestions_count": len(improvement_suggestions)
            }
            
            state["agent_results"]["coordinator"] = coordinator_summary
            state["metadata"]["coordinator_time"] = datetime.now().isoformat()
            
            logger.info(f"🎯 조정 완료: 최종 신뢰도 {confidence_score:.2f}")
            
        except Exception as e:
            logger.error(f"❌ 조정 에이전트 오류: {str(e)}")
            state["final_answer"] = state.get("draft_answer", "답변 생성 중 오류가 발생했습니다.")
            state["confidence_score"] = 0.0
            state["improvement_suggestions"] = []
            state["agent_results"]["coordinator"] = {"error": str(e)}
        
        return state
    
    def _extract_requirement_ids(self, text: str) -> List[str]:
        """요구사항 ID 추출"""
        requirement_ids = []
        for pattern in self.requirement_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            requirement_ids.extend(matches)
        return list(set(requirement_ids))
    
    def _extract_keywords(self, text: str) -> List[str]:
        """키워드 추출"""
        keywords = []
        
        # 한글 키워드 추출
        korean_words = re.findall(self.korean_pattern, text)
        keywords.extend([word for word in korean_words if len(word) > 1])
        
        # 영문 키워드 추출
        english_words = re.findall(self.english_pattern, text)
        keywords.extend([word for word in english_words if len(word) > 2])
        
        return list(set(keywords))
    
    def _classify_question(self, question: str) -> str:
        """질문 분류"""
        if any(pattern in question.upper() for pattern in ['ECR-', 'SFR-', 'DAR-']):
            return "requirement_specific"
        elif any(word in question.lower() for word in ['어떻게', '방법', '절차', '구현']):
            return "technical"
        elif any(word in question.lower() for word in ['차이', '비교', '다른', '구별']):
            return "comparison"
        else:
            return "general"
    
    def _calculate_priority(self, question: str, requirement_ids: List[str], keywords: List[str]) -> float:
        """우선순위 계산"""
        base_score = 0.5
        
        # 요구사항 ID가 있으면 높은 우선순위
        if requirement_ids:
            base_score += 0.3
        
        # 키워드가 많으면 우선순위 증가
        if len(keywords) > 3:
            base_score += 0.2
        
        # 질문 길이에 따른 조정
        if len(question) > 50:
            base_score += 0.1
        
        return min(base_score, 1.0)
    
    async def _search_by_requirement_id(self, question: str) -> List[Dict[str, Any]]:
        """요구사항 ID로 검색"""
        try:
            requirement_ids = self._extract_requirement_ids(question)
            if not requirement_ids:
                return []
            
            results = []
            for req_id in requirement_ids:
                # FileUploadService를 통한 검색
                chunk_results = await self.file_upload_service.search_similar_chunks(req_id, top_k=5)
                for result in chunk_results:
                    formatted_result = {
                        "content": result.get("content", ""),
                        "filename": result.get("filename", "Unknown"),
                        "chunk_id": result.get("chunk_id", ""),
                        "metadata": result.get("metadata", {}),
                        "similarity_score": result.get("similarity_score", 0.0),
                        "search_type": "requirement_id"
                    }
                    results.append(formatted_result)
            
            return results
            
        except Exception as e:
            logger.error(f"요구사항 ID 검색 오류: {str(e)}")
            return []
    
    async def _search_by_keywords(self, keywords: List[str]) -> List[Dict[str, Any]]:
        """키워드로 검색"""
        try:
            results = []
            for keyword in keywords:
                # FileUploadService를 통한 키워드 검색
                chunk_results = await self.file_upload_service.search_similar_chunks(keyword, top_k=5)
                for result in chunk_results:
                    formatted_result = {
                        "content": result.get("content", ""),
                        "filename": result.get("filename", "Unknown"),
                        "chunk_id": result.get("chunk_id", ""),
                        "metadata": result.get("metadata", {}),
                        "similarity_score": result.get("similarity_score", 0.0),
                        "search_type": "keyword"
                    }
                    results.append(formatted_result)
            
            return results
            
        except Exception as e:
            logger.error(f"키워드 검색 오류: {str(e)}")
            return []
    
    async def _search_by_vector_similarity(self, question: str) -> List[Dict[str, Any]]:
        """벡터 유사도로 검색"""
        try:
            # FileUploadService를 통한 벡터 유사도 검색
            chunk_results = await self.file_upload_service.search_similar_chunks(question, top_k=10)
            
            results = []
            for result in chunk_results:
                formatted_result = {
                    "content": result.get("content", ""),
                    "filename": result.get("filename", "Unknown"),
                    "chunk_id": result.get("chunk_id", ""),
                    "metadata": result.get("metadata", {}),
                    "similarity_score": result.get("similarity_score", 0.0),
                    "search_type": "vector_similarity"
                }
                results.append(formatted_result)
            
            return results
            
        except Exception as e:
            logger.error(f"벡터 유사도 검색 오류: {str(e)}")
            return []
    
    def _remove_duplicates(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """중복 제거"""
        seen = set()
        unique_results = []
        
        for result in results:
            # 내용 기반 중복 제거
            content_hash = hash(result.get("content", ""))
            if content_hash not in seen:
                seen.add(content_hash)
                unique_results.append(result)
        
        return unique_results
    
    def _sort_results_by_relevance(self, results: List[Dict[str, Any]], question: str) -> List[Dict[str, Any]]:
        """관련성 순으로 정렬"""
        # 간단한 관련성 점수 계산
        for result in results:
            score = self._calculate_relevance_score(result, question)
            result["relevance_score"] = score
        
        return sorted(results, key=lambda x: x.get("relevance_score", 0), reverse=True)
    
    def _calculate_relevance_score(self, result: Dict[str, Any], question: str) -> float:
        """관련성 점수 계산"""
        score = 0.0
        content = result.get("content", "").lower()
        question_lower = question.lower()
        
        # 키워드 매칭
        question_keywords = self._extract_keywords(question)
        for keyword in question_keywords:
            if keyword.lower() in content:
                score += 0.1
        
        # 요구사항 ID 매칭
        requirement_ids = self._extract_requirement_ids(question)
        for req_id in requirement_ids:
            if req_id.lower() in content:
                score += 0.5
        
        return score
    
    async def _perform_logical_reasoning(self, question: str, context_docs: List[Document], model_id: str = "local_ollama") -> Dict[str, Any]:
        """논리적 추론 수행"""
        try:
            # 논리적 추론 로직
            reasoning_prompt = f"""
            질문: {question}
            
            컨텍스트를 바탕으로 논리적 추론을 수행하세요.
            - 전제 조건 분석
            - 논리적 연결 관계
            - 결론 도출
            """
            
            response = await self._call_llm(reasoning_prompt, model_id)
            return {"reasoning": response, "confidence": 0.8}
            
        except Exception as e:
            logger.error(f"논리적 추론 오류: {str(e)}")
            return {"reasoning": "", "confidence": 0.0}
    
    async def _perform_causal_analysis(self, question: str, context_docs: List[Document], model_id: str = "local_ollama") -> Dict[str, Any]:
        """인과관계 분석 수행"""
        try:
            # 인과관계 분석 로직
            causal_prompt = f"""
            질문: {question}
            
            컨텍스트를 바탕으로 인과관계를 분석하세요.
            - 원인 요소 식별
            - 결과 요소 식별
            - 인과관계 연결
            """
            
            response = await self._call_llm(causal_prompt, model_id)
            return {"analysis": response, "confidence": 0.7}
            
        except Exception as e:
            logger.error(f"인과관계 분석 오류: {str(e)}")
            return {"analysis": "", "confidence": 0.0}
    
    async def _perform_pattern_recognition(self, question: str, context_docs: List[Document], model_id: str = "local_ollama") -> Dict[str, Any]:
        """패턴 인식 수행"""
        try:
            # 패턴 인식 로직
            pattern_prompt = f"""
            질문: {question}
            
            컨텍스트에서 패턴을 인식하세요.
            - 반복되는 구조
            - 공통 특징
            - 규칙성 발견
            """
            
            response = await self._call_llm(pattern_prompt, model_id)
            return {"patterns": response, "confidence": 0.6}
            
        except Exception as e:
            logger.error(f"패턴 인식 오류: {str(e)}")
            return {"patterns": "", "confidence": 0.0}
    
    def _calculate_context_relevance(self, question: str, context_docs: List[Document]) -> float:
        """컨텍스트 관련성 계산"""
        if not context_docs:
            return 0.0
        
        total_relevance = 0.0
        for doc in context_docs:
            relevance = self._calculate_relevance_score({"content": doc.page_content}, question)
            total_relevance += relevance
        
        return total_relevance / len(context_docs)
    
    async def _generate_requirement_answer(self, question: str, context_docs: List[Document], reasoning_results: Dict[str, Any], model_id: str = "local_ollama") -> str:
        """요구사항 특화 답변 생성"""
        try:
            context_text = "\n".join([doc.page_content for doc in context_docs])
            
            prompt = f"""
            질문: {question}
            
            컨텍스트: {context_text}
            
            요구사항 관련 질문에 대한 답변을 생성하세요.
            - 요구사항 번호와 제목
            - 상세 내용
            - 관련 제출물
            - 형식은 마크다운으로 작성
            """
            
            return await self._call_llm(prompt, model_id)
            
        except Exception as e:
            logger.error(f"요구사항 답변 생성 오류: {str(e)}")
            return "요구사항 답변 생성 중 오류가 발생했습니다."
    
    async def _generate_technical_answer(self, question: str, context_docs: List[Document], reasoning_results: Dict[str, Any], model_id: str = "local_ollama") -> str:
        """기술적 답변 생성"""
        try:
            context_text = "\n".join([doc.page_content for doc in context_docs])
            
            prompt = f"""
            질문: {question}
            
            컨텍스트: {context_text}
            
            기술적 질문에 대한 답변을 생성하세요.
            - 기술적 설명
            - 구현 방법
            - 예시 코드 (있다면)
            - 형식은 마크다운으로 작성
            """
            
            return await self._call_llm(prompt, model_id)
            
        except Exception as e:
            logger.error(f"기술적 답변 생성 오류: {str(e)}")
            return "기술적 답변 생성 중 오류가 발생했습니다."
    
    async def _generate_comparison_answer(self, question: str, context_docs: List[Document], reasoning_results: Dict[str, Any], model_id: str = "local_ollama") -> str:
        """비교 답변 생성"""
        try:
            context_text = "\n".join([doc.page_content for doc in context_docs])
            
            prompt = f"""
            질문: {question}
            
            컨텍스트: {context_text}
            
            비교 질문에 대한 답변을 생성하세요.
            - 비교 항목들
            - 차이점과 공통점
            - 표 형태로 정리
            - 형식은 마크다운으로 작성
            """
            
            return await self._call_llm(prompt, model_id)
            
        except Exception as e:
            logger.error(f"비교 답변 생성 오류: {str(e)}")
            return "비교 답변 생성 중 오류가 발생했습니다."
    
    async def _generate_general_answer(self, question: str, context_docs: List[Document], reasoning_results: Dict[str, Any], model_id: str = "local_ollama") -> str:
        """일반적 답변 생성"""
        try:
            context_text = "\n".join([doc.page_content for doc in context_docs])
            
            prompt = f"""
            질문: {question}
            
            컨텍스트: {context_text}
            
            질문에 대한 답변을 생성하세요.
            - 명확하고 구체적인 답변
            - 관련 정보 제공
            - 형식은 마크다운으로 작성
            """
            
            return await self._call_llm(prompt, model_id)
            
        except Exception as e:
            logger.error(f"일반적 답변 생성 오류: {str(e)}")
            return "답변 생성 중 오류가 발생했습니다."
    
    async def _perform_fact_check(self, answer: str, context_docs: List[Document]) -> float:
        """사실 검증"""
        try:
            # 간단한 사실 검증 로직
            context_text = "\n".join([doc.page_content for doc in context_docs])
            
            # 답변에서 주요 사실들 추출
            facts = self._extract_facts(answer)
            verified_facts = 0
            
            for fact in facts:
                if fact.lower() in context_text.lower():
                    verified_facts += 1
            
            return verified_facts / len(facts) if facts else 0.8
            
        except Exception as e:
            logger.error(f"사실 검증 오류: {str(e)}")
            return 0.5
    
    async def _perform_completeness_check(self, question: str, answer: str) -> float:
        """완성도 검증"""
        try:
            # 완성도 검증 로직
            question_keywords = self._extract_keywords(question)
            answer_keywords = self._extract_keywords(answer)
            
            covered_keywords = len(set(question_keywords) & set(answer_keywords))
            total_keywords = len(question_keywords)
            
            return covered_keywords / total_keywords if total_keywords > 0 else 0.8
            
        except Exception as e:
            logger.error(f"완성도 검증 오류: {str(e)}")
            return 0.5
    
    async def _perform_consistency_check(self, answer: str, context_docs: List[Document]) -> float:
        """일관성 검증"""
        try:
            # 일관성 검증 로직
            # 답변 내용이 컨텍스트와 일치하는지 확인
            context_text = "\n".join([doc.page_content for doc in context_docs])
            
            # 간단한 일관성 점수 계산
            answer_keywords = self._extract_keywords(answer)
            context_keywords = self._extract_keywords(context_text)
            
            consistent_keywords = len(set(answer_keywords) & set(context_keywords))
            total_answer_keywords = len(answer_keywords)
            
            return consistent_keywords / total_answer_keywords if total_answer_keywords > 0 else 0.8
            
        except Exception as e:
            logger.error(f"일관성 검증 오류: {str(e)}")
            return 0.5
    
    async def _perform_relevance_check(self, question: str, answer: str) -> float:
        """관련성 검증"""
        try:
            # 관련성 검증 로직
            question_keywords = self._extract_keywords(question)
            answer_keywords = self._extract_keywords(answer)
            
            relevant_keywords = len(set(question_keywords) & set(answer_keywords))
            total_question_keywords = len(question_keywords)
            
            return relevant_keywords / total_question_keywords if total_question_keywords > 0 else 0.8
            
        except Exception as e:
            logger.error(f"관련성 검증 오류: {str(e)}")
            return 0.5
    
    def _extract_facts(self, text: str) -> List[str]:
        """텍스트에서 사실 추출"""
        # 간단한 사실 추출 로직
        sentences = text.split('.')
        facts = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 10:  # 너무 짧은 문장 제외
                facts.append(sentence)
        
        return facts
    
    async def _improve_answer(self, draft_answer: str, validation_results: Dict[str, Any], state: AgentState) -> str:
        """답변 개선"""
        try:
            improvement_prompt = f"""
            원본 답변: {draft_answer}
            
            검증 결과: {validation_results}
            
            검증 결과를 바탕으로 답변을 개선하세요.
            - 사실 확인 보완
            - 완성도 향상
            - 일관성 개선
            - 관련성 강화
            """
            
            improved_answer = await self._call_llm(improvement_prompt)
            return improved_answer
            
        except Exception as e:
            logger.error(f"답변 개선 오류: {str(e)}")
            return draft_answer
    
    async def _generate_improvement_suggestions(self, state: AgentState) -> List[str]:
        """개선 제안 생성"""
        try:
            suggestions = []
            
            validation_results = state.get("validation_results", {})
            
            if validation_results.get("fact_check", 0) < 0.8:
                suggestions.append("사실 확인을 위해 더 많은 문서를 검토하세요.")
            
            if validation_results.get("completeness_check", 0) < 0.8:
                suggestions.append("질문의 모든 부분에 대한 답변을 포함하세요.")
            
            if validation_results.get("consistency_check", 0) < 0.8:
                suggestions.append("답변의 일관성을 개선하세요.")
            
            if validation_results.get("relevance_check", 0) < 0.8:
                suggestions.append("질문과 더 관련성 높은 내용을 포함하세요.")
            
            if len(state.get("context_documents", [])) < 3:
                suggestions.append("더 많은 관련 문서를 검색하여 답변을 보완하세요.")
            
            return suggestions
            
        except Exception as e:
            logger.error(f"개선 제안 생성 오류: {str(e)}")
            return []
    
    async def _call_llm(self, prompt: str, model_id: str = "local_ollama") -> str:
        """LLM 호출 (최적화 버전 - 모델 선택 가능)"""
        # 캐시 확인
        cache_key = f"llm_{hash(prompt)}_{model_id}"
        cached_result = self._get_from_cache(cache_key)
        if cached_result:
            return cached_result
        
        # Azure OpenAI 모델 선택
        if model_id.startswith("azure_"):
            if self.azure_openai_service.is_available():
                logger.info(f"Azure OpenAI LLM 사용: {model_id}")
                try:
                    # 모델 ID에 따라 실제 모델명 결정
                    if model_id == "azure_gpt4o":
                        model_name = settings.aoai_deploy_gpt4o
                    elif model_id == "azure_gpt4o_mini":
                        model_name = settings.aoai_deploy_gpt4o_mini
                    else:
                        model_name = settings.aoai_deploy_gpt4o  # 기본값
                    
                    result = self.azure_openai_service.create_completion(prompt, model_name)
                    self._set_cache(cache_key, result)
                    return result
                except Exception as e:
                    logger.error(f"Azure OpenAI LLM 오류: {str(e)}")
                    logger.warning("Azure OpenAI를 사용할 수 없어 로컬 Ollama로 폴백")
                    model_id = "local_ollama"
            else:
                logger.warning("Azure OpenAI 서비스를 사용할 수 없어 로컬 Ollama로 폴백")
                model_id = "local_ollama"
        
        # 외부 LLM 모델 선택
        elif model_id == "external_gemini":
            if self.external_llm_service.is_available():
                logger.info("외부 Gemini LLM 사용")
                result = await self.external_llm_service.generate_response(prompt)
                self._set_cache(cache_key, result)
                return result
            else:
                logger.warning("외부 LLM 서비스를 사용할 수 없어 로컬 Ollama로 폴백")
                model_id = "local_ollama"
        
        # 로컬 Ollama 모델 사용
        if model_id == "local_ollama":
            max_retries = 2  # 재시도 횟수 줄임
            retry_delay = 1.0  # 재시도 간격 줄임
            
            for attempt in range(max_retries):
                try:
                    response = requests.post(
                        f"{self.ollama_base_url}/api/generate",
                        json={
                            "model": self.llm_model,
                            "prompt": prompt,
                            "stream": False,
                            "options": {
                                "temperature": 0.7,
                                "top_p": 0.9,
                                "max_tokens": 800  # 토큰 수 제한으로 속도 향상
                            }
                        },
                        timeout=60  # 타임아웃 줄임
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        answer = result.get("response", "").strip()
                        if answer:
                            logger.info(f"로컬 LLM 호출 성공 (시도 {attempt + 1})")
                            self._set_cache(cache_key, answer)
                            return answer
                    else:
                        logger.warning(f"로컬 LLM 호출 실패 (시도 {attempt + 1}): {response.status_code}")
                        
                except requests.exceptions.Timeout:
                    logger.warning(f"로컬 LLM 호출 타임아웃 (시도 {attempt + 1})")
                    if attempt < max_retries - 1:
                        await asyncio.sleep(retry_delay)
                        
                except requests.exceptions.ConnectionError:
                    logger.warning(f"로컬 LLM 서버 연결 실패 (시도 {attempt + 1})")
                    if attempt < max_retries - 1:
                        await asyncio.sleep(retry_delay)
                        
                except Exception as e:
                    logger.error(f"로컬 LLM 호출 오류 (시도 {attempt + 1}): {str(e)}")
                    if attempt < max_retries - 1:
                        await asyncio.sleep(retry_delay)
                        
            logger.error(f"로컬 LLM 호출 최대 재시도 횟수 초과 ({max_retries}회)")
        
        return ""
    
    async def _search_chunks_by_requirement(self, req_id: str) -> List[Dict[str, Any]]:
        """요구사항 ID로 청크 검색"""
        try:
            # 요구사항 ID를 검색어로 사용하여 유사도 검색 수행
            results = await self.file_upload_service.search_similar_chunks(req_id, top_k=10)
            # 요구사항 ID가 포함된 결과만 필터링
            filtered_results = [result for result in results if req_id.upper() in result.get('content', '').upper()]
            return filtered_results
        except Exception as e:
            logger.error(f"요구사항 ID 검색 오류: {str(e)}")
            return []
    
    async def _search_chunks_by_keyword(self, keyword: str) -> List[Dict[str, Any]]:
        """키워드로 청크 검색"""
        try:
            # 키워드를 검색어로 사용하여 유사도 검색 수행
            results = await self.file_upload_service.search_similar_chunks(keyword, top_k=10)
            # 키워드가 포함된 결과만 필터링
            filtered_results = [result for result in results if keyword.lower() in result.get('content', '').lower()]
            return filtered_results
        except Exception as e:
            logger.error(f"키워드 검색 오류: {str(e)}")
            return []
    
    async def _perform_vector_search(self, question: str) -> List[Dict[str, Any]]:
        """벡터 검색 수행"""
        try:
            # 파일 업로드 서비스의 유사도 검색 기능 사용
            results = await self.file_upload_service.search_similar_chunks(question, top_k=10)
            return results
        except Exception as e:
            logger.error(f"벡터 검색 오류: {str(e)}")
            return [] 
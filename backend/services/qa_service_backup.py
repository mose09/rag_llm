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

logger = logging.getLogger(__name__)

class QAService:
    def __init__(self):
        self.file_upload_service = FileUploadService()
        self.multi_agent_service = MultiAgentQAService()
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
    
    async def _search_by_requirement_id(self, question: str) -> List[Dict[str, Any]]:
        """요구사항 ID 직접 검색"""
        results = []
        
        try:
            # 질문에서 요구사항 ID 추출
            requirement_ids = []
            for pattern in self.requirement_patterns:
                matches = re.findall(pattern, question)
                requirement_ids.extend(matches)
            
            if not requirement_ids:
                return results
            
            # 각 요구사항 ID에 대해 검색
            for req_id in requirement_ids:
                # 메타데이터 파일들에서 검색
                for metadata_file in self.vector_index_dir.glob("*_metadata.json"):
                    try:
                        with open(metadata_file, 'r', encoding='utf-8') as f:
                            metadata = json.load(f)
                        
                        for chunk in metadata.get("chunks", []):
                            if chunk.get("metadata", {}).get("requirement_id") == req_id:
                                results.append({
                                    "filename": metadata["filename"],
                                    "chunk_id": chunk["chunk_id"],
                                    "content": chunk["content"],
                                    "metadata": chunk["metadata"],
                                    "search_type": "requirement_id",
                                    "requirement_id": req_id,
                                    "similarity_score": 1.0  # 완전 일치
                                })
                    
                    except Exception as e:
                        logger.error(f"요구사항 ID 검색 오류 {metadata_file}: {str(e)}")
                        continue
            
            logger.info(f"요구사항 ID 검색 완료: {len(results)}개 결과")
            return results
            
        except Exception as e:
            logger.error(f"요구사항 ID 검색 오류: {str(e)}")
            return []
    
    def _extract_keywords(self, text: str) -> List[str]:
        """키워드 추출 (한글, 영문 단어)"""
        keywords = []
        
        try:
            # 한글 단어 추출
            korean_words = re.findall(self.korean_pattern, text)
            korean_keywords = [word for word in korean_words if len(word) > 1]
            
            # 영문 단어 추출
            english_words = re.findall(self.english_pattern, text)
            english_keywords = [word for word in english_words if len(word) > 2]
            
            # 키워드 결합
            keywords = korean_keywords + english_keywords
            
            # 중복 제거 및 정렬
            keywords = list(set(keywords))
            keywords.sort(key=len, reverse=True)  # 긴 키워드 우선
            
            logger.info(f"키워드 추출: {keywords[:5]}...")
            return keywords[:10]  # 상위 10개 키워드만 사용
            
        except Exception as e:
            logger.error(f"키워드 추출 오류: {str(e)}")
            return []
    
    async def _search_by_keywords(self, keywords: List[str]) -> List[Dict[str, Any]]:
        """키워드 기반 검색"""
        results = []
        
        try:
            # 각 키워드에 대해 검색
            for keyword in keywords:
                # 메타데이터 파일들에서 검색
                for metadata_file in self.vector_index_dir.glob("*_metadata.json"):
                    try:
                        with open(metadata_file, 'r', encoding='utf-8') as f:
                            metadata = json.load(f)
                        
                        for chunk in metadata.get("chunks", []):
                            content = chunk.get("content", "").lower()
                            if keyword.lower() in content:
                                # 키워드 등장 횟수 계산
                                keyword_count = content.count(keyword.lower())
                                
                                results.append({
                                    "filename": metadata["filename"],
                                    "chunk_id": chunk["chunk_id"],
                                    "content": chunk["content"],
                                    "metadata": chunk["metadata"],
                                    "search_type": "keyword",
                                    "matched_keyword": keyword,
                                    "keyword_count": keyword_count,
                                    "similarity_score": min(0.8, 0.1 * keyword_count)  # 키워드 빈도 기반 점수
                                })
                    
                    except Exception as e:
                        logger.error(f"키워드 검색 오류 {metadata_file}: {str(e)}")
                        continue
            
            # 점수 기준으로 정렬
            results.sort(key=lambda x: x["similarity_score"], reverse=True)
            
            logger.info(f"키워드 검색 완료: {len(results)}개 결과")
            return results[:20]  # 상위 20개 결과만 반환
            
        except Exception as e:
            logger.error(f"키워드 검색 오류: {str(e)}")
            return []
    
    def _combine_and_deduplicate_results(self, *result_lists: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """결과 결합 및 중복 제거"""
        all_results = []
        seen_chunks = set()
        
        try:
            # 모든 결과를 결합
            for result_list in result_lists:
                for result in result_list:
                    chunk_id = result.get("chunk_id", "")
                    if chunk_id and chunk_id not in seen_chunks:
                        all_results.append(result)
                        seen_chunks.add(chunk_id)
            
            # 유사도 점수 기준으로 정렬
            all_results.sort(key=lambda x: x.get("similarity_score", 0), reverse=True)
            
            logger.info(f"결과 결합 완료: {len(all_results)}개 고유 결과")
            return all_results[:15]  # 상위 15개 결과만 사용
            
        except Exception as e:
            logger.error(f"결과 결합 오류: {str(e)}")
            return []
    
    def _build_context(self, results: List[Dict[str, Any]]) -> str:
        """컨텍스트 구성"""
        context_parts = []
        current_length = 0
        
        try:
            for i, result in enumerate(results):
                content = result.get("content", "")
                chunk_id = result.get("chunk_id", f"chunk_{i}")
                
                # 청크 헤더 추가
                chunk_header = f"\n[청크 {i+1}: {chunk_id}]\n"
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
    
    async def _query_llm(self, question: str, context: str) -> str:
        """LLM 질의응답"""
        prompt = f"""다음 문서들을 참고하여 질문에 답변해주세요.

문서 내용:
{context}

질문: {question}

답변 지침:
1. 제공된 문서를 바탕으로 정확하고 구체적인 답변을 제공하세요.
2. 문서에서 직접 인용할 수 있는 내용이 있다면 인용하세요.
3. 문서에 없는 내용은 추측하지 마세요.
4. 한국어로 답변하세요.
5. 답변에 사용한 청크 번호를 명시하세요.
6. **답변을 마크다운(Markdown) 형식으로 작성하세요.**

마크다운 형식 지침:
- 제목은 # (H1), ## (H2), ### (H3) 사용
- 강조할 내용은 **굵게** 표시
- 목록은 - 또는 1. 사용
- 인용구는 > 사용
- 코드나 기술용어는 `코드` 형식 사용
- 표가 필요한 경우 | 테이블 | 형식 | 사용 |
- 줄바꿈은 2개 공백 + 엔터 또는 빈 줄로 구분

답변:"""

        for attempt in range(self.max_retries):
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
                            "max_tokens": 1000
                        }
                    },
                    timeout=120  # 2분 타임아웃
                )
                
                if response.status_code == 200:
                    result = response.json()
                    answer = result.get("response", "").strip()
                    
                    if answer:
                        logger.info(f"LLM 응답 성공 (시도 {attempt + 1})")
                        return answer
                    else:
                        logger.warning(f"LLM 응답이 비어있음 (시도 {attempt + 1})")
                
                else:
                    logger.error(f"LLM API 오류 (시도 {attempt + 1}): {response.status_code}")
                
            except requests.exceptions.Timeout:
                logger.error(f"LLM API 타임아웃 (시도 {attempt + 1})")
            except Exception as e:
                logger.error(f"LLM 질의 오류 (시도 {attempt + 1}): {str(e)}")
            
            # 재시도 전 대기
            if attempt < self.max_retries - 1:
                await asyncio.sleep(self.retry_delay * (attempt + 1))
        
        # 모든 시도 실패
        return "죄송합니다. 현재 AI 모델에 연결할 수 없습니다. 나중에 다시 시도해주세요."
    
    def _prepare_source_documents(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """소스 문서 정리"""
        source_documents = []
        
        try:
            for result in results[:5]:  # 상위 5개 결과만 포함
                doc = {
                    "filename": result.get("filename", ""),
                    "chunk_id": result.get("chunk_id", ""),
                    "content": result.get("content", "")[:300] + "..." if len(result.get("content", "")) > 300 else result.get("content", ""),
                    "metadata": result.get("metadata", {}),
                    "similarity_score": result.get("similarity_score", 0),
                    "search_type": result.get("search_type", "similarity")
                }
                
                # 이미지 청크인 경우 base64 데이터 포함
                if result.get("metadata", {}).get("chunk_type") == "image":
                    doc["base64_data"] = result.get("metadata", {}).get("base64_data", "")
                    doc["image_type"] = result.get("metadata", {}).get("image_type", "")
                
                source_documents.append(doc)
            
            return source_documents
            
        except Exception as e:
            logger.error(f"소스 문서 정리 오류: {str(e)}")
            return []
    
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
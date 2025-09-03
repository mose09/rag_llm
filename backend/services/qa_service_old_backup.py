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
        
        self.vector_index_dir = Path("vector_index")
        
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
                # 초기화 실패 시에도 마킹하여 무한 재시도 방지
                self._document_agents_initialized = True
        
    async def search_by_category(self, question: str, category: str = None, legal_subtype: str = None) -> List[Dict[str, Any]]:
        """카테고리별 검색"""
        try:
            results = []
            
            # 카테고리별 폴더 검색
            if category and legal_subtype:
                # 법률 문서 세부 분류 검색
                search_dir = self.vector_index_dir / "legal" / legal_subtype
                logger.info(f"법률 문서 세부 분류 검색: {legal_subtype}")
            elif category:
                # 일반 문서 유형별 검색
                search_dir = self.vector_index_dir / category
                logger.info(f"문서 유형별 검색: {category}")
            else:
                # 전체 검색
                search_dir = self.vector_index_dir
                logger.info("전체 문서 검색")
            
            if not search_dir.exists():
                logger.warning(f"검색 디렉토리가 존재하지 않습니다: {search_dir}")
                return []
            
            # 해당 폴더의 모든 인덱스 파일 검색
            index_files = list(search_dir.glob("*_index.faiss"))
            logger.info(f"검색할 인덱스 파일 수: {len(index_files)}")
            
            for index_file in index_files:
                file_stem = index_file.stem.replace("_index", "")
                chunks_file = search_dir / f"{file_stem}_chunks.json"
                
                if not chunks_file.exists():
                    continue
                
                try:
                    # FAISS 인덱스 로드
                    index = faiss.read_index(str(index_file))
                    
                    # 청크 데이터 로드
                    with open(chunks_file, 'r', encoding='utf-8') as f:
                        chunks_data = json.load(f)
                    
                    # 쿼리 임베딩 생성
                    response = requests.post(
                        f"{self.ollama_base_url}/api/embeddings",
                        json={
                            "model": "nomic-embed-text",
                            "prompt": question
                        },
                        timeout=120
                    )
                    
                    if response.status_code == 200:
                        query_embedding = np.array([response.json()["embedding"]], dtype=np.float32)
                        
                        # 유사도 검색
                        distances, indices = index.search(query_embedding, min(5, len(chunks_data)))
                        
                        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                            if idx < len(chunks_data):
                                chunk = chunks_data[idx]
                                results.append({
                                    "filename": f"{file_stem}.pdf",
                                    "chunk_id": chunk["metadata"].get("chunk_id", f"chunk_{idx}"),
                                    "content": chunk["content"],
                                    "metadata": chunk["metadata"],
                                    "similarity_score": float(1 / (1 + distance)),
                                    "search_type": "category_similarity",
                                    "category": category,
                                    "legal_subtype": legal_subtype,
                                    "law_name": chunk["metadata"].get("law_name", "")  # 법률명 추가
                                })
                
                except Exception as e:
                    logger.error(f"인덱스 파일 {index_file} 검색 오류: {str(e)}")
                    continue
            
            # 유사도 기준으로 정렬
            results.sort(key=lambda x: x["similarity_score"], reverse=True)
            
            logger.info(f"카테고리별 검색 완료: {len(results)}개 결과")
            return results[:10]
            
        except Exception as e:
            logger.error(f"카테고리별 검색 오류: {str(e)}")
            return []
    
    async def process_question(self, question: str, model_id: str = "local_ollama") -> Dict[str, Any]:
        """질의응답 처리 (모델 선택 가능)"""
        try:
            logger.info(f"질의응답 처리 시작: {question[:50]}... (모델: {model_id})")
            
            # 1. 조문번호 검색 (메타데이터 우선) - 법령 문서용
            article_results = await self._search_by_article_number(question)
            
            # 2. 요구사항 ID 직접 검색
            requirement_results = await self._search_by_requirement_id(question)
            
            # 3. 키워드 기반 필터링
            keywords = self._extract_keywords(question)
            keyword_results = await self._search_by_keywords(keywords) if keywords else []
            
            # 4. 유사도 기반 검색
            similarity_results = await self.file_upload_service.search_similar_chunks(question, top_k=10)
            
            # 5. 결과 결합 및 중복 제거 (조문번호 검색 결과 우선)
            all_results = self._combine_and_deduplicate_results(
                article_results, requirement_results, keyword_results, similarity_results
            )
            
            # 5. 컨텍스트 구성 (법령 질문의 경우 '선택→구조화→시퀀싱→표현' 적용)
            context = self._build_context_curated(question, all_results)
            if not context:
                context = self._build_context(all_results)
            
            # 6. LLM 질의응답 (선택된 모델 사용)
            answer = await self._query_llm(question, context, model_id)
            
            # 7. 소스 문서 정리
            source_documents = self._prepare_source_documents(all_results)
            
            # 8. 청크 ID 추출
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

    def _build_context_curated(self, question: str, results: List[Dict[str, Any]]) -> str:
        """컨텍스트 엔지니어링(선택-구조화-시퀀싱-표현) 적용 컨텍스트 생성
        - 법령 질문(조문번호 포함)일 때만 적용, 그 외는 빈 문자열 반환하여 기본 컨텍스트로 폴백
        """
        try:
            # 1) 대상 조문 및 법률명 식별
            target_article, target_law = self._detect_target_article_and_law(question, results)
            if not target_article:
                return ""

            # 2) 선택(Selection): 대상 조문만 남기고 노이즈 제거
            selected_chunks = self._select_relevant_chunks(results, target_article, target_law)
            if not selected_chunks:
                return ""

            cleaned_texts = []
            for chunk in selected_chunks:
                cleaned_texts.append(self._clean_legal_content(chunk.get("content", "")))
            merged_text = "\n".join([t for t in cleaned_texts if t.strip()])
            if not merged_text.strip():
                return ""

            # 3) 구조화(Structuring): 원칙/제한/예외 추출
            structure = self._structure_legal_article(merged_text)

            # 4) 시퀀싱(Sequencing) + 표현 조정(Reframing)
            curated = self._compose_curated_context(target_article, target_law, structure, merged_text)
            return curated
        except Exception as e:
            logger.error(f"커스텀 컨텍스트 구성 오류: {str(e)}")
            return ""

    def _detect_target_article_and_law(self, question: str, results: List[Dict[str, Any]]) -> Tuple[Optional[str], Optional[str]]:
        """질문/결과에서 목표 조문번호와 법률명을 추출 (예: 제50조, 민법)"""
        try:
            # 질문에서 조문 추출
            article_candidates = []
            for pattern in self.article_patterns:
                for m in re.finditer(pattern, question):
                    article_candidates.append(m.group(0))
            # 정규화: "제 50 조" -> "제50조"
            normalized = [self._normalize_article_number(x) for x in article_candidates]

            # 질문에서 법률명 추출
            law_name = None
            for pattern in [r'([가-힣]+법)(?=\(법률\))', r'([가-힣]+법)']:
                mm = re.search(pattern, question)
                if mm:
                    law_name = mm.group(1)
                    break

            # 결과에서 보강 (조문/법률명 없을 때)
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

    def _select_relevant_chunks(self, results: List[Dict[str, Any]], article_number: str, law_name: Optional[str]) -> List[Dict[str, Any]]:
        """대상 조문/법률에 해당하는 청크만 선택하고, 다른 조문 번호가 본문 헤더로 등장하는 청크는 제외"""
        selected = []
        article_num_digits = re.sub(r'[^0-9]', '', article_number)
        article_header_patterns = [
            rf'^\s*제\s*{re.escape(article_num_digits)}\s*조',
            rf'^\s*{re.escape(article_number)}\b'
        ]
        for r in results:
            meta = r.get("metadata", {})
            r_article = self._normalize_article_number(r.get("article_number", meta.get("article_number", meta.get("조문번호", ""))))
            r_law = meta.get("law_name") or r.get("law_name")
            content = r.get("content", "")

            if r_article and r_article != article_number:
                continue
            if law_name and r_law and (r_law != law_name):
                continue

            # 본문에 다른 조문 헤더가 선명히 시작되면 제외 (예: 제51조 ...)
            first_line = content.strip().split('\n', 1)[0] if content else ""
            if first_line:
                if re.search(r'^\s*제\s*(\d+)\s*조', first_line):
                    first_digits = re.sub(r'[^0-9]', '', first_line)
                    if first_digits and first_digits != article_num_digits:
                        continue

            selected.append(r)
        return selected

    def _clean_legal_content(self, text: str) -> str:
        """노이즈 제거: 광고/링크/기관표기/개정이력 등 불필요 라인 필터링"""
        if not text:
            return ""
        lines = []
        for line in text.split('\n'):
            s = line.strip()
            if not s:
                continue
            # URL, 광고/홍보, 기관 고정 문구 제거
            if re.search(r'https?://', s):
                continue
            if any(k in s for k in ["광고", "배너", "국가법령정보센터", "법제처", "판례", "개정이력", "[시행", "[법률"]):
                continue
            lines.append(s)
        return "\n".join(lines)

    def _structure_legal_article(self, text: str) -> Dict[str, str]:
        """법령 조문을 원칙/제한/예외로 구조화 (간단 규칙 기반)"""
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
        """최종 컨텍스트 포맷 생성 (맥락→원칙→제한→예외)"""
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

        # 쉬운 설명 블록
        easy_lines = []
        easy_lines.append(f"{law_label}{article_number}는 법인이 할 수 있는 일의 범위를 정한 조항이다.")
        if structure.get("principle"):
            easy_lines.append("- 법인은 법률 또는 정관의 목적 범위 내에서만 권리와 의무의 주체가 된다.")
        if structure.get("limitation"):
            easy_lines.append("- 목적을 벗어난 행위는 효력이 없다(무효).")
        if structure.get("exception"):
            easy_lines.append("- 다만 상대방이 선의(몰랐던 경우)라면 그 행위는 유효하다.")
        parts.append("\n[설명]\n" + "\n".join(easy_lines))

        # 원문 요약 발췌 (정리본)
        parts.append("\n[원문 발췌(정리본)]\n" + raw_text)

        return "\n\n".join(parts)
    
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

    def _normalize_article_number(self, value: str) -> str:
        # 조문번호 정규화 - 공백 제거 및 기본 형태로 변환
        value = str(value).strip()
        # "제 1 조" -> "제1조" 형태로 정규화
        value = re.sub(r'제\s+(\d+)\s+조', r'제\1조', value)
        return value
        
    async def _search_by_article_number(self, question: str) -> List[Dict[str, Any]]:
        try:
            results = []
            # 질문에서 조문번호 추출
            extracted_articles = []
            logger.info(f"질문에서 조문번호 추출 시작: '{question}'")
            
            # 전체 매치를 찾아서 원본 형태로 추출
            for pattern in self.article_patterns:
                matches = re.finditer(pattern, question, re.IGNORECASE)
                for match in matches:
                    # 전체 매치된 문자열을 사용 (예: "제1조")
                    full_match = match.group(0)
                    extracted_articles.append(full_match)
                    logger.info(f"추출된 조문번호: {full_match}")

            if not extracted_articles:
                logger.info("조문번호가 질문에서 발견되지 않음")
                return []

            logger.info(f"최종 추출된 조문번호: {extracted_articles}")

            # 질문에서 법률명 추출
            law_name_patterns = [
                r'([가-힣]+법)(?=\(법률\))',  # 민법(법률), 상법(법률) 등
                r'([가-힣]+법)',  # 민법, 상법, 형법 등
            ]
            
            extracted_law_name = None
            for pattern in law_name_patterns:
                match = re.search(pattern, question)
                if match:
                    extracted_law_name = match.group(1)
                    logger.info(f"질문에서 법률명 추출: {extracted_law_name}")
                    break

            # 메타데이터 파일들에서 조문번호 검색 (카테고리별 폴더 포함)
            metadata_files = []
            # 루트 폴더 검색
            metadata_files.extend(list(self.vector_index_dir.glob("*_metadata.json")))
            # 카테고리별 폴더 검색
            for category_dir in self.vector_index_dir.iterdir():
                if category_dir.is_dir():
                    metadata_files.extend(list(category_dir.glob("*_metadata.json")))
                    # 하위 폴더도 검색 (legal/civil_code 등)
                    for sub_dir in category_dir.iterdir():
                        if sub_dir.is_dir():
                            metadata_files.extend(list(sub_dir.glob("*_metadata.json")))
            
            logger.info(f"검색할 메타데이터 파일 수: {len(metadata_files)}")
            
            for metadata_file in metadata_files:
                try:
                    with open(metadata_file, 'r', encoding='utf-8') as f:
                        metadata = json.load(f)

                    for chunk in metadata.get("chunks", []):
                        meta = chunk.get("metadata", {})
                        chunk_law_name = meta.get("law_name", "")
                        
                        # 법률명 필터링 (법률명이 지정된 경우)
                        if extracted_law_name and chunk_law_name:
                            if extracted_law_name != chunk_law_name:
                                logger.info(f"법률명 불일치: 질문={extracted_law_name}, 청크={chunk_law_name}")
                                continue
                        
                        # 모든 조문번호 후보 key를 한꺼번에 체크
                        for article_num in extracted_articles:
                            matched = False
                            # 후보 key 리스트
                            for k in ["article_number", "조문번호"]:
                                meta_val = meta.get(k, "")
                                # 정확한 문자열 매칭
                                if article_num == meta_val:
                                    logger.info(f"조문번호 정확 매칭 성공: {article_num} -> {meta_val} (파일: {metadata['filename']}, 청크: {chunk['chunk_id']}, 법률명: {chunk_law_name})")
                                    results.append({
                                        "filename": metadata["filename"],
                                        "chunk_id": chunk["chunk_id"],
                                        "content": chunk["content"],
                                        "metadata": chunk["metadata"],
                                        "search_type": "article_metadata",
                                        "article_number": article_num,
                                        "similarity_score": 1.0,
                                        "match_source": f"metadata_{k}",
                                        "law_name": chunk_law_name
                                    })
                                    matched = True
                                    break  # 한 번만 넣기
                            if matched:
                                break  # 한 chunk에서 여러 번 안넣음

                        # 내용에서 검색 (fallback)
                        if not matched:
                            chunk_content = chunk.get("content", "")
                            for article_num in extracted_articles:
                                # 정확한 조문번호 매칭을 위해 단어 경계 사용
                                article_patterns_in_content = [
                                    rf'\b{re.escape(article_num)}\b',
                                    rf'\b제\s*{re.escape(article_num.replace("제", "").replace("조", ""))}\s*조\b',
                                ]
                                for content_pattern in article_patterns_in_content:
                                    if re.search(content_pattern, chunk_content, re.IGNORECASE):
                                        logger.info(f"조문번호 내용 매칭 성공: {article_num} -> {chunk_content[:50]}... (파일: {metadata['filename']}, 청크: {chunk['chunk_id']})")
                                        results.append({
                                            "filename": metadata["filename"],
                                            "chunk_id": chunk["chunk_id"],
                                            "content": chunk["content"],
                                            "metadata": chunk["metadata"],
                                            "search_type": "article_content",
                                            "article_number": article_num,
                                            "similarity_score": 0.9,
                                            "match_source": "content",
                                            "law_name": meta.get("law_name", "")  # 법률명 추가
                                        })
                                        break
                                else:
                                    continue
                                break

                except Exception as e:
                    logger.warning(f"파일 {metadata_file} 조문번호 검색 중 오류: {str(e)}")
                    continue

            # 중복 제거 및 정렬
            unique_results = []
            seen_chunks = set()
            for result in results:
                chunk_key = f"{result['filename']}_{result['chunk_id']}"
                if chunk_key not in seen_chunks:
                    unique_results.append(result)
                    seen_chunks.add(chunk_key)

            # 메타데이터 매칭을 우선 정렬
            unique_results.sort(key=lambda x: (
                x.get("match_source", "").startswith("metadata"),
                x.get("similarity_score", 0)
            ), reverse=True)

            # 법률명 필터링으로 결과가 없으면 fallback으로 조문번호만 검색
            if not unique_results and extracted_law_name:
                logger.info(f"법률명 필터링으로 결과 없음, fallback으로 조문번호만 검색: {extracted_articles}")
                fallback_results = []
                
                for metadata_file in metadata_files:
                    try:
                        with open(metadata_file, 'r', encoding='utf-8') as f:
                            metadata = json.load(f)

                        for chunk in metadata.get("chunks", []):
                            meta = chunk.get("metadata", {})
                            
                            for article_num in extracted_articles:
                                for k in ["article_number", "조문번호"]:
                                    meta_val = meta.get(k, "")
                                    if article_num == meta_val:
                                        logger.info(f"Fallback 조문번호 매칭: {article_num} -> {meta_val} (파일: {metadata['filename']})")
                                        fallback_results.append({
                                            "filename": metadata["filename"],
                                            "chunk_id": chunk["chunk_id"],
                                            "content": chunk["content"],
                                            "metadata": chunk["metadata"],
                                            "search_type": "article_fallback",
                                            "article_number": article_num,
                                            "similarity_score": 0.8,
                                            "match_source": f"fallback_{k}",
                                            "law_name": meta.get("law_name", "")
                                        })
                                        break
                                else:
                                    continue
                                break
                    except Exception as e:
                        logger.warning(f"Fallback 검색 중 오류: {str(e)}")
                        continue
                
                # Fallback 결과 중복 제거
                seen_fallback = set()
                for result in fallback_results:
                    chunk_key = f"{result['filename']}_{result['chunk_id']}"
                    if chunk_key not in seen_fallback:
                        unique_results.append(result)
                        seen_fallback.add(chunk_key)

            logger.info(f"조문번호 검색 완료: {len(unique_results)}개 결과")
            return unique_results[:10]

        except Exception as e:
            logger.error(f"조문번호 검색 오류: {str(e)}")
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
        """결과 결합 및 중복 제거 (조문번호 검색 결과 우선)"""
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
            
            # 검색 우선순위에 따른 정렬
            def get_search_priority(result):
                search_type = result.get("search_type", "")
                match_source = result.get("match_source", "")
                
                # 우선순위: 조문번호 메타데이터 > 조문번호 내용 > 요구사항 ID > 키워드 > 유사도
                if search_type == "article_metadata" and match_source == "metadata":
                    return 5
                elif search_type == "article_content" and match_source == "content":
                    return 4
                elif search_type == "requirement_id":
                    return 3
                elif search_type == "keyword":
                    return 2
                else:  # similarity_search
                    return 1
            
            # 우선순위와 유사도 점수로 정렬
            all_results.sort(key=lambda x: (
                get_search_priority(x),
                x.get("similarity_score", 0)
            ), reverse=True)
            
            logger.info(f"결과 결합 완료: {len(all_results)}개 고유 결과 (조문번호 우선)")
            return all_results[:15]  # 상위 15개 결과만 사용
            
        except Exception as e:
            logger.error(f"결과 결합 오류: {str(e)}")
            return []
    
    def _build_context(self, results: List[Dict[str, Any]]) -> str:
        """컨텍스트 구성 (조문번호 검색 결과 강조)"""
        context_parts = []
        current_length = 0
        
        try:
            for i, result in enumerate(results):
                content = result.get("content", "")
                chunk_id = result.get("chunk_id", f"chunk_{i}")
                search_type = result.get("search_type", "")
                article_number = result.get("article_number", "")
                requirement_id = result.get("requirement_id", "")
                match_source = result.get("match_source", "")
                
                # 검색 타입에 따른 헤더 구성
                if search_type == "article_metadata":
                    chunk_header = f"\n[조문 {article_number} - 메타데이터 매칭: {chunk_id}]\n"
                elif search_type == "article_content":
                    chunk_header = f"\n[조문 {article_number} - 내용 매칭: {chunk_id}]\n"
                elif search_type == "requirement_id":
                    chunk_header = f"\n[요구사항 {requirement_id}: {chunk_id}]\n"
                elif search_type == "keyword":
                    matched_keyword = result.get("matched_keyword", "")
                    chunk_header = f"\n[키워드 '{matched_keyword}': {chunk_id}]\n"
                else:
                    chunk_header = f"\n[유사도 검색: {chunk_id}]\n"
                
                chunk_content = f"{content}\n"
                
                # 길이 확인
                additional_length = len(chunk_header) + len(chunk_content)
                if current_length + additional_length > self.max_context_length:
                    break
                
                context_parts.append(chunk_header)
                context_parts.append(chunk_content)
                current_length += additional_length
            
            context = "".join(context_parts)
            logger.info(f"컨텍스트 구성 완료: {len(context)}자 (조문번호 검색 결과 포함)")
            return context
            
        except Exception as e:
            logger.error(f"컨텍스트 구성 오류: {str(e)}")
            return ""
    
    async def _query_llm(self, question: str, context: str, model_id: str = "local_ollama") -> str:
        """LLM 질의응답 (모델 선택 가능)"""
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

        # Azure OpenAI 모델 선택
        if model_id.startswith("azure_"):
            if self.azure_openai_service.is_available():
                logger.info(f"Azure OpenAI LLM 사용: {model_id}")
                try:
                    # 모델 ID에 따라 실제 모델명 결정
                    if model_id == "azure_gpt4o":
                        model_name = "gpt-4o"
                    elif model_id == "azure_gpt4o_mini":
                        model_name = "gpt-4o-mini"
                    else:
                        model_name = "gpt-4o"  # 기본값
                    
                    response = self.azure_openai_service.create_completion(prompt, model_name)
                    return response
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
                return await self.external_llm_service.generate_response(prompt)
            else:
                logger.warning("외부 LLM 서비스를 사용할 수 없어 로컬 Ollama로 폴백")
                model_id = "local_ollama"
        
        # 로컬 Ollama 모델 사용
        if model_id == "local_ollama":
            # 서버 헬스체크
            if not await self._check_ollama_health():
                logger.error("Ollama 서버가 응답하지 않습니다.")
                return "죄송합니다. 현재 AI 서버가 응답하지 않습니다. 잠시 후 다시 시도해주세요."
                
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
                        timeout=180  # 3분 타임아웃
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        answer = result.get("response", "").strip()
                        
                        if answer:
                            logger.info(f"로컬 LLM 응답 성공 (시도 {attempt + 1})")
                            return answer
                        else:
                            logger.warning(f"로컬 LLM 응답이 비어있음 (시도 {attempt + 1})")
                    
                    else:
                        logger.error(f"로컬 LLM API 오류 (시도 {attempt + 1}): {response.status_code}")
                    
                except requests.exceptions.Timeout:
                    logger.error(f"로컬 LLM API 타임아웃 (시도 {attempt + 1})")
                except Exception as e:
                    logger.error(f"로컬 LLM 질의 오류 (시도 {attempt + 1}): {str(e)}")
                
                # 재시도 전 대기
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (attempt + 1))
        
        # 모든 시도 실패
        return "죄송합니다. 현재 AI 모델에 연결할 수 없습니다. 나중에 다시 시도해주세요."
    
    def _prepare_source_documents(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """소스 문서 정리 (조문번호 검색 결과 강조)"""
        source_documents = []
        
        try:
            for result in results[:5]:  # 상위 5개 결과만 포함
                search_type = result.get("search_type", "similarity")
                article_number = result.get("article_number", "")
                requirement_id = result.get("requirement_id", "")
                match_source = result.get("match_source", "")
                
                # 검색 타입에 따른 설명 추가
                search_description = ""
                if search_type == "article_metadata":
                    search_description = f"조문 {article_number} (메타데이터 매칭)"
                elif search_type == "article_content":
                    search_description = f"조문 {article_number} (내용 매칭)"
                elif search_type == "requirement_id":
                    search_description = f"요구사항 {requirement_id}"
                elif search_type == "keyword":
                    matched_keyword = result.get("matched_keyword", "")
                    search_description = f"키워드 '{matched_keyword}'"
                else:
                    search_description = "유사도 검색"
                
                doc = {
                    "filename": result.get("filename", ""),
                    "chunk_id": result.get("chunk_id", ""),
                    "content": result.get("content", "")[:300] + "..." if len(result.get("content", "")) > 300 else result.get("content", ""),
                    "metadata": result.get("metadata", {}),
                    "similarity_score": result.get("similarity_score", 0),
                    "search_type": search_type,
                    "search_description": search_description,
                    "article_number": article_number,
                    "requirement_id": requirement_id,
                    "match_source": match_source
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
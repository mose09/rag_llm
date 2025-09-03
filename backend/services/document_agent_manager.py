import re
import json
import requests
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import logging
from datetime import datetime
from enum import Enum

from langchain.schema import Document
from .file_upload_service import FileUploadService
from .multi_agent_service import MultiAgentQAService

logger = logging.getLogger(__name__)

class DocumentType(Enum):
    """문서 유형 분류"""
    RFP = "rfp"                    # 제안요청서 (Request for Proposal)
    LEGAL = "legal"                # 법령/규정 문서
    TECHNICAL = "technical"        # 기술 문서
    BUSINESS = "business"          # 비즈니스 요구사항
    MANUAL = "manual"              # 매뉴얼/가이드
    SPECIFICATION = "specification" # 명세서
    REPORT = "report"              # 보고서
    GENERAL = "general"            # 일반 문서

class DocumentAgent:
    """문서별 전문화된 에이전트"""
    
    def __init__(self, document_type: DocumentType, document_metadata: Dict[str, Any]):
        self.document_type = document_type
        self.document_metadata = document_metadata
        self.filename = document_metadata.get("filename", "")
        self.upload_date = document_metadata.get("upload_date", "")
        self.chunk_count = document_metadata.get("chunk_count", 0)
        
        # 문서 유형별 전문화된 설정
        self.specialized_config = self._get_specialized_config()
        
        # 기본 QA 서비스 (문서별로 제한)
        self.qa_service = MultiAgentQAService()
        
    def _get_specialized_config(self) -> Dict[str, Any]:
        """문서 유형별 전문화된 설정 반환"""
        configs = {
            DocumentType.RFP: {
                "search_weights": {"requirements": 0.4, "evaluation": 0.3, "submission": 0.3},
                "answer_style": "rfp_structured",
                "validation_criteria": ["completeness", "compliance", "clarity"],
                "specialized_keywords": ["제안요청서", "RFP", "과업", "제안", "평가기준", "제출기한", "업체", "입찰", "계약조건"],
                "required_sections": ["과업개요", "제안요구사항", "평가기준", "제출방법", "일정"]
            },
            DocumentType.LEGAL: {
                "search_weights": {"regulations": 0.4, "compliance": 0.3, "penalties": 0.3},
                "answer_style": "legal_precise",
                "validation_criteria": ["legal_accuracy", "completeness", "compliance"],
                "specialized_keywords": ["법령", "조항", "규정", "법률", "시행령", "시행규칙", "준수", "위반", "벌칙", "의무"],
                "required_sections": ["법령명", "조항", "적용범위", "의무사항", "벌칙"]
            },
            DocumentType.TECHNICAL: {
                "search_weights": {"technical_specs": 0.4, "implementation": 0.3, "architecture": 0.3},
                "answer_style": "technical_detailed",
                "validation_criteria": ["technical_accuracy", "completeness", "clarity"],
                "specialized_keywords": ["기술", "구현", "아키텍처", "API", "시스템", "개발", "설계"],
                "required_sections": ["기술개요", "구현방법", "아키텍처", "요구사항"]
            },
            DocumentType.GENERAL: {
                "search_weights": {"content": 0.6, "context": 0.4},
                "answer_style": "general_comprehensive",
                "validation_criteria": ["general_accuracy", "completeness", "relevance"],
                "specialized_keywords": [],
                "required_sections": []
            }
        }
        return configs.get(self.document_type, configs[DocumentType.GENERAL])
    
    async def process_question(self, question: str, target_document: Optional[str] = None) -> Dict[str, Any]:
        """문서별 특화된 질의응답 처리"""
        try:
            logger.info(f"📄 {self.document_type.value} 문서 에이전트 처리 시작: {self.filename}")
            
            # 문서 유형별 질문 전처리
            processed_question = await self._preprocess_question(question)
            
            # 문서별 컨텍스트 검색
            context_docs = await self._search_document_context(processed_question)
            
            # 문서 유형별 특화된 답변 생성
            answer = await self._generate_specialized_answer(processed_question, context_docs)
            
            # 문서별 검증
            validation_result = await self._validate_answer(answer, context_docs, processed_question)
            
            # 결과 구성
            result = {
                "answer": answer,
                "document_type": self.document_type.value,
                "document_info": {
                    "filename": self.filename,
                    "upload_date": self.upload_date,
                    "chunk_count": self.chunk_count
                },
                "context_documents": [
                    {
                        "filename": doc.metadata.get("filename", self.filename),
                        "chunk_id": doc.metadata.get("chunk_id", ""),
                        "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                        "metadata": doc.metadata,
                        "similarity_score": doc.metadata.get("similarity_score", 0),
                        "search_type": doc.metadata.get("search_type", "document_agent")
                    } for doc in context_docs
                ],
                "validation_result": validation_result,
                "specialized_config": self.specialized_config,
                "agent_metadata": {
                    "processing_time": 0.0,
                    "confidence_score": validation_result.get("confidence_score", 0.0)
                }
            }
            
            logger.info(f"✅ {self.document_type.value} 문서 에이전트 처리 완료")
            return result
            
        except Exception as e:
            logger.error(f"❌ {self.document_type.value} 문서 에이전트 처리 오류: {str(e)}")
            return {
                "answer": f"문서별 에이전트 처리 중 오류가 발생했습니다: {str(e)}",
                "document_type": self.document_type.value,
                "error": str(e)
            }
    
    async def _preprocess_question(self, question: str) -> str:
        """문서 유형별 질문 전처리"""
        specialized_keywords = self.specialized_config.get("specialized_keywords", [])
        
        # 문서 유형별 컨텍스트 추가
        if self.document_type == DocumentType.RFP:
            context_prefix = f"[제안요청서 {self.filename}] "
        elif self.document_type == DocumentType.LEGAL:
            context_prefix = f"[법령 {self.filename}] "
        else:
            context_prefix = f"[{self.document_type.value} {self.filename}] "
        
        # 특화된 키워드가 포함된 경우 컨텍스트 추가
        for keyword in specialized_keywords:
            if keyword in question:
                return context_prefix + question
        
        return context_prefix + question
    
    async def _search_document_context(self, question: str) -> List[Document]:
        """문서별 컨텍스트 검색"""
        try:
            file_upload_service = FileUploadService()
            
            # 해당 문서에서만 검색
            results = await file_upload_service.search_similar_chunks(
                question, 
                filename=self.filename,
                top_k=10
            )
            
            # Document 객체로 변환
            documents = []
            for result in results:
                doc = Document(
                    page_content=result.get("content", ""),
                    metadata={
                        "filename": result.get("filename", ""),
                        "chunk_id": result.get("chunk_id", ""),
                        "document_type": self.document_type.value,
                        "relevance_score": result.get("similarity_score", 0.0)
                    }
                )
                documents.append(doc)
            
            return documents
            
        except Exception as e:
            logger.error(f"문서별 컨텍스트 검색 오류: {str(e)}")
            return []
    
    async def _generate_specialized_answer(self, question: str, context_docs: List[Document]) -> str:
        """문서 유형별 특화된 답변 생성"""
        try:
            context_text = "\n".join([doc.page_content for doc in context_docs])
            answer_style = self.specialized_config.get("answer_style", "general_comprehensive")
            
            # 문서 유형별 프롬프트 생성
            prompt = self._create_specialized_prompt(question, context_text, answer_style)
            
            # LLM 호출
            response = await self._call_llm(prompt)
            return response
            
        except Exception as e:
            logger.error(f"특화된 답변 생성 오류: {str(e)}")
            return f"답변 생성 중 오류가 발생했습니다: {str(e)}"
    
    def _create_specialized_prompt(self, question: str, context: str, answer_style: str) -> str:
        """문서 유형별 특화된 프롬프트 생성"""
        base_prompt = f"""
문서 유형: {self.document_type.value}
문서명: {self.filename}

질문: {question}

컨텍스트: {context}

"""
        
        if answer_style == "rfp_structured":
            return base_prompt + """
제안요청서 전문가로서 답변하세요:
- 과업 내용과 요구사항을 명확히 설명하세요
- 제안 평가기준과 방법을 구체적으로 제시하세요
- 제출 방법과 기한을 정확히 안내하세요
- 계약 조건과 업무 범위를 명시하세요
- 입찰 참가 자격과 제한사항을 설명하세요

답변 형식:
## 📋 과업 개요
## 📝 제안 요구사항
## 📊 평가 기준
## 📅 제출 방법 및 일정
## �� 계약 조건
"""
        
        elif answer_style == "legal_precise":
            return base_prompt + """
법령 전문가로서 답변하세요:
- 관련 법령명과 조항을 정확히 인용하세요
- 법적 의무사항과 준수 요구사항을 명시하세요
- 위반 시 벌칙과 제재 조치를 설명하세요
- 적용 범위와 예외 사항을 구체적으로 안내하세요
- 관련 시행령이나 시행규칙도 함께 참조하세요

답변 형식:
## ⚖️ 관련 법령
## 📋 적용 범위
## 🔒 의무 사항
## ⚠️ 벌칙 및 제재
## 📌 참고 사항
"""
        
        elif answer_style == "technical_detailed":
            return base_prompt + """
기술 문서 전문가로서 답변하세요:
- 기술적 정확성을 최우선으로 하세요
- 구현 방법과 아키텍처를 상세히 설명하세요
- 코드 예시나 구성도를 포함하세요
- 기술적 제약사항과 고려사항을 명시하세요

답변 형식:
## 🔧 기술 개요
## 🏗️ 구현 방법
## 📐 아키텍처
## ⚙️ 기술 요구사항
"""
        
        else:  # general_comprehensive
            return base_prompt + """
전문가로서 포괄적으로 답변하세요:
- 명확하고 이해하기 쉽게 설명하세요
- 관련 정보를 체계적으로 정리하세요
- 마크다운 형식으로 구조화하세요
"""
    
    async def _validate_answer(self, answer: str, context_docs: List[Document], question: str) -> Dict[str, Any]:
        """문서별 검증 수행"""
        try:
            validation_criteria = self.specialized_config.get("validation_criteria", [])
            validation_results = {}
            
            for criterion in validation_criteria:
                score = await self._validate_criterion(answer, context_docs, question, criterion)
                validation_results[criterion] = score
            
            # 전체 신뢰도 점수 계산
            if validation_results:
                confidence_score = sum(validation_results.values()) / len(validation_results)
            else:
                confidence_score = 0.7
            
            return {
                "validation_results": validation_results,
                "confidence_score": confidence_score,
                "document_type": self.document_type.value
            }
            
        except Exception as e:
            logger.error(f"문서별 검증 오류: {str(e)}")
            return {
                "validation_results": {},
                "confidence_score": 0.5,
                "error": str(e)
            }
    
    async def _validate_criterion(self, answer: str, context_docs: List[Document], question: str, criterion: str) -> float:
        """특정 검증 기준에 대한 점수 계산"""
        if criterion == "completeness":
            return self._check_completeness(answer, question)
        elif criterion == "compliance":
            return self._check_compliance(answer, context_docs)
        elif criterion == "legal_accuracy":
            return self._check_legal_accuracy(answer, context_docs)
        elif criterion == "clarity":
            return self._check_clarity(answer)
        else:
            return 0.7
    
    def _check_completeness(self, answer: str, question: str) -> float:
        """완성도 검증"""
        required_sections = self.specialized_config.get("required_sections", [])
        
        if not required_sections:
            return 0.8 if len(answer) > 200 else 0.5
        
        # 필수 섹션 포함 확인
        found_sections = sum(1 for section in required_sections if section in answer)
        return min(found_sections / len(required_sections), 1.0)
    
    def _check_compliance(self, answer: str, context_docs: List[Document]) -> float:
        """준수 사항 검증"""
        specialized_keywords = self.specialized_config.get("specialized_keywords", [])
        context_text = "\n".join([doc.page_content for doc in context_docs])
        
        # 전문 키워드 매칭
        matches = sum(1 for keyword in specialized_keywords if keyword in answer and keyword in context_text)
        return min(matches / len(specialized_keywords), 1.0) if specialized_keywords else 0.8
    
    def _check_legal_accuracy(self, answer: str, context_docs: List[Document]) -> float:
        """법적 정확성 검증"""
        legal_keywords = ["법령", "조항", "규정", "의무", "벌칙"]
        context_text = "\n".join([doc.page_content for doc in context_docs])
        
        matches = sum(1 for keyword in legal_keywords if keyword in answer and keyword in context_text)
        return min(matches / len(legal_keywords), 1.0)
    
    def _check_clarity(self, answer: str) -> float:
        """명확성 검증"""
        # 답변 구조화 확인
        structure_indicators = ["##", "###", "**", "*", "1.", "2.", "3.", "-"]
        structure_score = min(sum(1 for indicator in structure_indicators if indicator in answer) / 3, 1.0)
        
        # 길이 적절성 확인
        length_score = 0.9 if 300 <= len(answer) <= 2000 else 0.6
        
        return (structure_score + length_score) / 2
    
    async def _call_llm(self, prompt: str) -> str:
        """LLM 호출 (재시도 로직 포함)"""
        max_retries = 3
        retry_delay = 2.0
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    "http://10.250.141.23:11434/api/generate",
                    json={
                        "model": "orieg/gemma3-tools:27b",
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.7,
                            "top_p": 0.9
                        }
                    },
                    timeout=180  # 3분 타임아웃
                )
                
                if response.status_code == 200:
                    result = response.json()
                    answer = result.get("response", "").strip()
                    if answer:
                        logger.info(f"LLM 호출 성공 (시도 {attempt + 1})")
                        return answer
                else:
                    logger.warning(f"LLM 호출 실패 (시도 {attempt + 1}): {response.status_code}")
                
            except requests.exceptions.Timeout:
                logger.warning(f"LLM 호출 타임아웃 (시도 {attempt + 1})")
                if attempt < max_retries - 1:
                    await asyncio.sleep(retry_delay)
                    retry_delay *= 2  # 지수 백오프
                
            except requests.exceptions.ConnectionError:
                logger.warning(f"LLM 서버 연결 실패 (시도 {attempt + 1})")
                if attempt < max_retries - 1:
                    await asyncio.sleep(retry_delay)
                    retry_delay *= 2
                
            except Exception as e:
                logger.error(f"LLM 호출 오류 (시도 {attempt + 1}): {str(e)}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(retry_delay)
                    retry_delay *= 2
        
        logger.error(f"LLM 호출 최대 재시도 횟수 초과 ({max_retries}회)")
        return f"LLM 호출 중 오류 발생: 최대 재시도 횟수 초과"


class DocumentAgentManager:
    """유형별 에이전트 관리자"""
    
    def __init__(self):
        self.file_upload_service = FileUploadService()
        self.type_agents: Dict[str, DocumentAgent] = {}
        self.document_files: Dict[str, str] = {}  # filename -> document_type 매핑
        
    async def initialize(self):
        """유형별 에이전트 초기화"""
        try:
            logger.info("📚 유형별 에이전트 초기화 시작")
            
            # 모든 문서 유형에 대해 에이전트 생성
            for doc_type in DocumentType:
                agent = DocumentAgent(doc_type, {
                    "type": doc_type.value,
                    "initialized_date": datetime.now().isoformat()
                })
                self.type_agents[doc_type.value] = agent
                logger.info(f"✅ {doc_type.value} 유형 에이전트 생성됨")
            
            # 업로드된 파일들의 문서 유형 매핑 구성
            await self._build_document_type_mapping()
            
            logger.info(f"📚 유형별 에이전트 초기화 완료 ({len(self.type_agents)}개 유형)")
            
        except Exception as e:
            logger.error(f"❌ 유형별 에이전트 초기화 오류: {str(e)}")
            raise e
    
    async def _build_document_type_mapping(self):
        """업로드된 파일들의 문서 유형 매핑 구성"""
        try:
            uploaded_files = await self._get_uploaded_files()
            
            for file_info in uploaded_files:
                filename = file_info["filename"]
                document_type = file_info.get("document_type", DocumentType.GENERAL.value)
                self.document_files[filename] = document_type
            
                logger.info(f"📄 파일 매핑: {filename} -> {document_type}")
            
        except Exception as e:
            logger.error(f"❌ 문서 유형 매핑 구성 오류: {str(e)}")
    
    async def _get_uploaded_files(self) -> List[Dict[str, Any]]:
        """업로드된 파일 목록 조회"""
        try:
            files = []
            vector_index_dir = Path("vector_index")
            
            if not vector_index_dir.exists():
                return files
            
            # vector_index 디렉토리에서 메타데이터 파일들을 재귀적으로 검색
            for metadata_file in vector_index_dir.rglob("*_metadata.json"):
                try:
                    with open(metadata_file, 'r', encoding='utf-8') as f:
                        metadata = json.load(f)
                    
                    # 파일명에서 원본 PDF 파일명 추출
                    filename = metadata.get("filename", metadata_file.stem.replace("_metadata", "") + ".pdf")
                    
                    # 파일 경로로부터 문서 타입 판단
                    document_type = self._determine_document_type_from_path(metadata_file, filename, metadata)
                    
                    # 업로드된 원본 파일 정보
                    upload_file = Path("uploads") / filename
                    if upload_file.exists():
                        stat = upload_file.stat()
                        upload_date = datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
                        size = stat.st_size
                    else:
                        upload_date = "Unknown"
                        size = 0
                    
                    file_info = {
                        "filename": filename,
                        "document_type": document_type,
                        "size": size,
                        "upload_date": upload_date,
                        "chunk_count": len(metadata.get("chunks", []))
                    }
                    files.append(file_info)
                    logger.info(f"📄 파일 발견: {filename} -> {document_type}")
                    
                except Exception as e:
                    logger.warning(f"메타데이터 파일 조회 오류 ({metadata_file}): {str(e)}")
                    continue
            
            return files
            
        except Exception as e:
            logger.error(f"파일 목록 조회 오류: {str(e)}")
            return []
    
    def _determine_document_type_from_path(self, metadata_file: Path, filename: str, metadata: dict) -> str:
        """파일 경로와 메타데이터로부터 문서 타입 판단"""
        try:
            # 파일 경로에서 문서 타입 판단
            path_str = str(metadata_file)
            
            if "/legal/civil_code/" in path_str or "민법" in filename:
                return DocumentType.LEGAL.value
            elif "/legal/commercial_code/" in path_str or "상법" in filename:
                return DocumentType.LEGAL.value
            elif "/legal/" in path_str:
                return DocumentType.LEGAL.value
            elif "/academic/" in path_str:
                return DocumentType.ACADEMIC.value
            elif "/business/" in path_str:
                return DocumentType.BUSINESS.value
            elif "/technical/" in path_str:
                return DocumentType.TECHNICAL.value
            else:
                return DocumentType.GENERAL.value
                
        except Exception as e:
            logger.warning(f"문서 타입 판단 오류: {str(e)}")
            return DocumentType.GENERAL.value
    
    async def route_question(self, question: str, target_document: Optional[str] = None, target_type: Optional[str] = None) -> Dict[str, Any]:
        """질문을 적절한 유형별 에이전트로 라우팅"""
        try:
            logger.info(f"🔍 질문 라우팅 시작: {question[:50]}...")
            
            # 1. 유형별 에이전트 선택
            if target_type:
                # 명시적으로 유형이 지정된 경우
                agent = self.type_agents.get(target_type)
                if not agent:
                    raise ValueError(f"지원하지 않는 문서 유형: {target_type}")
                document_type = target_type
            elif target_document:
                # 특정 문서가 지정된 경우 해당 문서의 유형 사용
                document_type = self.document_files.get(target_document, DocumentType.GENERAL.value)
                agent = self.type_agents.get(document_type)
            else:
                # 자동 선택: 가장 적합한 유형 찾기
                document_type, agent = await self._find_best_type_for_question(question)
            
            if not agent:
                raise ValueError(f"해당 유형의 에이전트를 찾을 수 없습니다: {document_type}")
            
            logger.info(f"🎯 선택된 에이전트: {document_type}")
            
            # 2. 유형별 에이전트로 질문 처리
            result = await agent.process_question(question, target_document)
            
            # 3. 결과에 유형 정보 추가
            result["document_type"] = document_type
            result["agent_type"] = "type_based"
            result["available_documents"] = [f for f, t in self.document_files.items() if t == document_type]
            
            return result
                
        except Exception as e:
            logger.error(f"질문 라우팅 오류: {str(e)}")
            return {
                "answer": f"질문 라우팅 중 오류가 발생했습니다: {str(e)}",
                "document_type": DocumentType.GENERAL.value,
                "agent_type": "type_based",
                "error": str(e)
            }
    
    async def _find_best_type_for_question(self, question: str) -> Tuple[str, Optional[DocumentAgent]]:
        """질문에 가장 적합한 문서 유형 찾기"""
        try:
            # 키워드 기반 유형 추론
            question_lower = question.lower()
            
            # 유형별 키워드 매칭
            type_keywords = {
                DocumentType.RFP.value: ["제안", "입찰", "rfp", "제안서", "요청서", "사업자", "제안요청"],
                DocumentType.LEGAL.value: ["법률", "법령", "규정", "조례", "정책", "규칙", "법적", "준수"],
                DocumentType.TECHNICAL.value: ["기술", "시스템", "아키텍처", "구조", "개발", "설계", "api", "서버"],
                DocumentType.BUSINESS.value: ["사업", "비즈니스", "요구사항", "기능", "업무", "프로세스", "절차"],
                DocumentType.MANUAL.value: ["매뉴얼", "가이드", "사용법", "절차", "방법", "운영", "사용자"],
                DocumentType.SPECIFICATION.value: ["명세", "스펙", "specification", "요구사항", "기능명세", "설계"],
                DocumentType.REPORT.value: ["보고서", "분석", "결과", "현황", "통계", "데이터", "report"],
            }
            
            best_type = DocumentType.GENERAL.value
            best_score = 0
            
            for doc_type, keywords in type_keywords.items():
                score = sum(1 for keyword in keywords if keyword in question_lower)
                if score > best_score:
                    best_score = score
                    best_type = doc_type
            
            # 업로드된 파일들의 유형 분포를 고려한 가중치 적용
            type_counts = {}
            for doc_type in self.document_files.values():
                type_counts[doc_type] = type_counts.get(doc_type, 0) + 1
            
            # 가장 많은 파일이 있는 유형에 가중치 적용 (동점일 경우)
            if best_score == 0 and type_counts:
                best_type = max(type_counts.items(), key=lambda x: x[1])[0]
            
            agent = self.type_agents.get(best_type)
            logger.info(f"🎯 자동 선택된 유형: {best_type} (점수: {best_score})")
            
            return best_type, agent
            
        except Exception as e:
            logger.error(f"최적 유형 찾기 오류: {str(e)}")
            return DocumentType.GENERAL.value, self.type_agents.get(DocumentType.GENERAL.value)
    
    def get_agent_status(self) -> Dict[str, Any]:
        """유형별 에이전트 상태 반환"""
        try:
            # 유형별 파일 수 계산
            type_file_counts = {}
            for doc_type in self.document_files.values():
                type_file_counts[doc_type] = type_file_counts.get(doc_type, 0) + 1
            
            agents_status = {}
            for doc_type, agent in self.type_agents.items():
                agents_status[doc_type] = {
                    "type": doc_type,
                    "status": "active",
                    "file_count": type_file_counts.get(doc_type, 0),
                    "specialized_config": agent.specialized_config
                }
            
            return {
                "status": "active",
                "total_types": len(self.type_agents),
                "total_files": len(self.document_files),
                "type_agents": agents_status,
                "document_files": self.document_files
            }
            
        except Exception as e:
            logger.error(f"❌ 에이전트 상태 조회 오류: {str(e)}")
            return {
                "status": "error",
                "error": str(e),
                "total_types": 0,
                "total_files": 0,
                "type_agents": {},
                "document_files": {}
            }

import os
import json
import time
import asyncio
import logging
import requests
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import re
import faiss

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
import fitz  # PyMuPDF
from PIL import Image
import io

from config.settings import settings
from .image_processing_service import ImageProcessingService
from .azure_openai_service import AzureOpenAIService

logger = logging.getLogger(__name__)

class DocumentType:
    """문서 유형 열거형"""
    RFP = "rfp"
    LEGAL = "legal"
    TECHNICAL = "technical"
    BUSINESS = "business"
    MANUAL = "manual"
    SPECIFICATION = "specification"
    REPORT = "report"
    GENERAL = "general"

class LegalDocumentType:
    """법률 문서 세부 분류"""
    CIVIL_CODE = "civil_code"  # 민법
    COMMERCIAL_CODE = "commercial_code"  # 상법
    CRIMINAL_CODE = "criminal_code"  # 형법
    CIVIL_PROCEDURE = "civil_procedure"  # 민사소송법
    CRIMINAL_PROCEDURE = "criminal_procedure"  # 형사소송법
    ADMINISTRATIVE = "administrative"  # 행정법
    LABOR = "labor"  # 노동법
    TAX = "tax"  # 세법
    CONSTITUTION = "constitution"  # 헌법
    OTHER = "other"  # 기타 법률

class FileUploadService:
    def __init__(self):
        self.upload_dir = settings.upload_dir
        self.vector_index_dir = settings.vector_index_dir
        self.upload_dir.mkdir(exist_ok=True)
        self.vector_index_dir.mkdir(exist_ok=True)
        
        # Ollama 설정
        self.ollama_base_url = settings.ollama_base_url
        self.embedding_model = settings.embedding_model
        
        # 인덱스 캐시 (메모리 절약을 위해 LRU 방식으로 최대 3개만 캐시)
        self._index_cache = {}
        self._chunks_cache = {}
        self.max_cache_size = 3
        
        # 법률 문서 분류 패턴
        self.legal_document_patterns = {
            LegalDocumentType.CIVIL_CODE: [
                r'민법', r'민사', r'계약', r'소유권', r'상속', r'친족', r'채권', r'물권'
            ],
            LegalDocumentType.COMMERCIAL_CODE: [
                r'상법', r'회사', r'주식', r'상행위', r'해상', r'보험', r'어음', r'수표'
            ],
            LegalDocumentType.CRIMINAL_CODE: [
                r'형법', r'범죄', r'벌칙', r'죄', r'형사', r'범죄', r'처벌'
            ],
            LegalDocumentType.CIVIL_PROCEDURE: [
                r'민사소송법', r'민사소송', r'소송절차', r'재판', r'집행'
            ],
            LegalDocumentType.CRIMINAL_PROCEDURE: [
                r'형사소송법', r'형사소송', r'수사', r'기소', r'공판'
            ],
            LegalDocumentType.ADMINISTRATIVE: [
                r'행정법', r'행정처분', r'행정심판', r'행정소송', r'행정기관'
            ],
            LegalDocumentType.LABOR: [
                r'노동법', r'근로기준법', r'최저임금', r'산업안전', r'근로계약'
            ],
            LegalDocumentType.TAX: [
                r'세법', r'소득세', r'부가가치세', r'법인세', r'세무', r'과세'
            ],
            LegalDocumentType.CONSTITUTION: [
                r'헌법', r'기본권', r'국가기관', r'입법', r'사법', r'행정'
            ]
        }
        
        # 문서 유형별 임베딩 전략 설정 (고급 옵션 포함)
        self.document_embedding_strategies = {
            DocumentType.RFP: {
                "chunk_size": settings.default_chunk_size,
                "chunk_overlap": settings.default_chunk_overlap,
                "separators": ["\n\n", "\n", " ", ""],
                "splitting_method": "requirement_based",
                "description": "제안요청서 - 요구사항 단위 분할 (요구사항 고유번호 ~ - 산출물)",
                "regex_patterns": [
                    r'요구사항\s*고유번호',  # 요구사항 고유번호 시작
                    r'-\s*산출물',  # - 산출물 끝
                ],
                "chunking_options": {
                    "use_regex": True,
                    "preserve_structure": True,
                    "min_chunk_size": 200,
                    "max_chunk_size": 2000,
                    "smart_boundaries": True,
                    "requirement_unit": True  # 요구사항 단위 청킹 활성화
                }
            },
            DocumentType.LEGAL: {
                "chunk_size": 800,
                "chunk_overlap": 150,
                "separators": ["\n\n", "\n", ".", " ", ""],
                "splitting_method": "legal_based",
                "description": "법령/규정 - 조문(제○조), 편, 장, 절단위 구조적 분할. 법령의 논리적 단위를 보존하여 정확한 조문 검색 지원",
                "regex_patterns": [
                    r'^(제\d+조(?:의\d+)?)(?:\(([^)]+)\))?',    # '제n조(조문제목)' 패턴 - 조문의2, 조문의3 등도 포함
                    r'^제\d+편\s*([^\n]*)',  # 제1편
                    r'^제\d+장\s*([^\n]*)',  # 제1장
                    r'^제\d+절\s*([^\n]*)',  # 제1절
                ],
                "chunking_options": {
                    "use_regex": True,
                    "preserve_structure": True,
                    "min_chunk_size": 100,
                    "max_chunk_size": 1500,
                    "smart_boundaries": True,
                    "legal_structure": True
                }
            },
            DocumentType.TECHNICAL: {
                "chunk_size": 1200,
                "chunk_overlap": 250,
                "separators": ["\n\n", "\n", " ", ""],
                "splitting_method": "general",
                "description": "기술 문서 - 일반적인 분할 전략",
                "regex_patterns": [
                    r'^\d+\.\s*[가-힣a-zA-Z\s]+',  # 1. 제목
                    r'^[A-Z]\s*\.\s*[가-힣a-zA-Z\s]+',  # A. 제목
                    r'^[가-힣]\s*\.\s*[가-힣a-zA-Z\s]+',  # 가. 제목
                ],
                "chunking_options": {
                    "use_regex": False,
                    "preserve_structure": False,
                    "min_chunk_size": 300,
                    "max_chunk_size": 2000,
                    "smart_boundaries": False
                }
            },
            DocumentType.BUSINESS: {
                "chunk_size": 1000,
                "chunk_overlap": 200,
                "separators": ["\n\n", "\n", " ", ""],
                "splitting_method": "business_based",
                "description": "비즈니스 요구사항 - 비즈니스 로직 단위 분할",
                "regex_patterns": [
                    r'^[A-Z]{2,4}-\d{3}',  # BR-001 형식
                    r'^요구사항\s*\d+',  # 요구사항 1
                    r'^기능\s*\d+',  # 기능 1
                ],
                "chunking_options": {
                    "use_regex": True,
                    "preserve_structure": True,
                    "min_chunk_size": 200,
                    "max_chunk_size": 1800,
                    "smart_boundaries": True
                }
            },
            DocumentType.MANUAL: {
                "chunk_size": 800,
                "chunk_overlap": 150,
                "separators": ["\n\n", "\n", " ", ""],
                "splitting_method": "manual_based",
                "description": "매뉴얼/가이드 - 단계별 분할",
                "regex_patterns": [
                    r'^단계\s*\d+',  # 단계 1
                    r'^Step\s*\d+',  # Step 1
                    r'^\d+\.\s*[가-힣a-zA-Z\s]+',  # 1. 제목
                ],
                "chunking_options": {
                    "use_regex": True,
                    "preserve_structure": True,
                    "min_chunk_size": 150,
                    "max_chunk_size": 1200,
                    "smart_boundaries": True
                }
            },
            DocumentType.SPECIFICATION: {
                "chunk_size": 1000,
                "chunk_overlap": 200,
                "separators": ["\n\n", "\n", " ", ""],
                "splitting_method": "specification_based",
                "description": "명세서 - 기능별 분할",
                "regex_patterns": [
                    r'^기능\s*\d+',  # 기능 1
                    r'^요구사항\s*\d+',  # 요구사항 1
                    r'^인터페이스\s*\d+',  # 인터페이스 1
                ],
                "chunking_options": {
                    "use_regex": True,
                    "preserve_structure": True,
                    "min_chunk_size": 200,
                    "max_chunk_size": 1800,
                    "smart_boundaries": True
                }
            },
            DocumentType.REPORT: {
                "chunk_size": 1200,
                "chunk_overlap": 250,
                "separators": ["\n\n", "\n", " ", ""],
                "splitting_method": "report_based",
                "description": "보고서 - 섹션별 분할",
                "regex_patterns": [
                    r'^[0-9]+\s*\.\s*[가-힣a-zA-Z\s]+',  # 1. 제목
                    r'^[0-9]+\s*\.\s*[0-9]+\s*\.\s*[가-힣a-zA-Z\s]+',  # 1.1. 제목
                    r'^[가-힣]\s*\.\s*[가-힣a-zA-Z\s]+',  # 가. 제목
                ],
                "chunking_options": {
                    "use_regex": True,
                    "preserve_structure": True,
                    "min_chunk_size": 300,
                    "max_chunk_size": 2000,
                    "smart_boundaries": True
                }
            },
            DocumentType.GENERAL: {
                "chunk_size": settings.default_chunk_size,
                "chunk_overlap": settings.default_chunk_overlap,
                "separators": ["\n\n", "\n", " ", ""],
                "splitting_method": "general",
                "description": "일반 문서 - 기본 분할 전략",
                "regex_patterns": [],
                "chunking_options": {
                    "use_regex": False,
                    "preserve_structure": False,
                    "min_chunk_size": 200,
                    "max_chunk_size": 2000,
                    "smart_boundaries": False
                }
            }
        }
        
        # 이미지 처리 서비스 초기화
        self.image_service = ImageProcessingService()
        
        # Azure OpenAI 서비스 초기화
        self.azure_openai_service = AzureOpenAIService()
        
        # 요구사항 패턴 정의 (RFP용)
        self.requirement_patterns = [
            r'[A-Z]{3}-\d{3}',  # ECR-001, SFR-051, DAR-010 등
            r'[A-Z]{2,4}-\d{2,4}',  # 다양한 요구사항 형식
        ]
        
        # 법령/규정 패턴 정의 (LEGAL용) - 상세화
        self.legal_patterns = {
            "article": r'제\s*(\d+)\s*조(?:\s*\([^)]+\))?',  # 제1조, 제1조(상인-당연상인)
            "paragraph": r'①|②|③|④|⑤|⑥|⑦|⑧|⑨|⑩|\(\d+\)',  # ①, ②, (1), (2)
            "item": r'제\s*(\d+)\s*호',  # 제1호, 제2호
            "section": r'제\s*(\d+)\s*절',  # 제1절, 제2절
            "chapter": r'제\s*(\d+)\s*장',  # 제1장, 제2장
            "appendix": r'부\s*칙',  # 부칙
            "attachment": r'별\s*표\s*(\d+)?|별\s*지\s*(\d+)?',  # 별표, 별지
            "definition": r'용어의?\s*정의|정의',  # 용어정의
            "penalty": r'벌\s*칙|과태료|과징금|형사처벌',  # 벌칙
            "enforcement": r'시행일|시행령|시행규칙',  # 시행
            "amendment": r'개정|제정|폐지',  # 개정이력
        }
        
        # 법령 특수 키워드
        self.legal_keywords = {
            "definitions": ["정의", "용어", "의미"],
            "exceptions": ["예외", "단서", "다만", "제외"],
            "penalties": ["벌칙", "과태료", "과징금", "처벌", "형사"],
            "enforcement": ["시행", "적용", "효력"],
            "amendments": ["개정", "제정", "폐지", "신설"]
        }
    
    def _extract_law_name_from_filename(self, filename: str) -> str:
        """파일명에서 법률명 추출"""
        try:
            logger.info(f"법률명 추출 시작: {filename}")
            # 파일명에서 법률명 패턴 찾기 (법률명(법률) 형태)
            law_patterns = [
                r'([가-힣]+법)(?=\(법률\))',  # 민법(법률), 상법(법률), 형법(법률) 등
                r'([가-힣]+법)',  # 민법, 상법, 형법 등 (일반 형태)
                r'([가-힣]+법률)',  # 민법률, 상법률 등
                r'([가-힣]+법령)',  # 민법령, 상법령 등
                r'([가-힣]+규정)',  # 민규정, 상규정 등
            ]
            
            for i, pattern in enumerate(law_patterns):
                match = re.search(pattern, filename)
                logger.info(f"패턴 {i+1}: {pattern} -> {match}")
                if match:
                    law_name = match.group(1)
                    logger.info(f"파일명에서 법률명 추출 성공: {filename} -> {law_name}")
                    return law_name
            
            # 파일명에서 추출할 수 없는 경우 기본값
            logger.info(f"파일명에서 법률명 추출 실패: {filename} -> 기본값")
            return "기타법률"
            
        except Exception as e:
            logger.error(f"법률명 추출 오류: {str(e)}")
            return "기타법률"
    
    def _classify_legal_document(self, filename: str, content: str = "") -> str:
        """법률 문서 세부 분류"""
        try:
            # 파일명과 내용을 모두 검사
            text_to_analyze = f"{filename} {content[:1000]}"  # 파일명 + 내용 일부
            
            # 각 법률 유형별 점수 계산
            scores = {}
            for legal_type, patterns in self.legal_document_patterns.items():
                score = 0
                for pattern in patterns:
                    matches = re.findall(pattern, text_to_analyze, re.IGNORECASE)
                    score += len(matches)
                scores[legal_type] = score
            
            # 가장 높은 점수의 법률 유형 반환
            if scores:
                best_match = max(scores.items(), key=lambda x: x[1])
                if best_match[1] > 0:
                    logger.info(f"법률 문서 분류: {filename} -> {best_match[0]} (점수: {best_match[1]})")
                    return best_match[0]
            
            # 매칭되지 않으면 기타로 분류
            logger.info(f"법률 문서 분류: {filename} -> {LegalDocumentType.OTHER}")
            return LegalDocumentType.OTHER
            
        except Exception as e:
            logger.error(f"법률 문서 분류 오류: {str(e)}")
            return LegalDocumentType.OTHER
    
    def _create_category_folder(self, document_type: str, legal_subtype: str = None) -> Path:
        """문서 유형별 폴더 생성"""
        try:
            # 기본 카테고리 폴더
            if document_type == DocumentType.LEGAL and legal_subtype:
                # 법률 문서는 세부 분류별로 폴더 생성
                category_folder = self.vector_index_dir / "legal" / legal_subtype
            else:
                # 일반 문서는 문서 유형별로 폴더 생성
                category_folder = self.vector_index_dir / document_type
            
            # 폴더 생성
            category_folder.mkdir(parents=True, exist_ok=True)
            logger.info(f"카테고리 폴더 생성: {category_folder}")
            
            return category_folder
            
        except Exception as e:
            logger.error(f"카테고리 폴더 생성 오류: {str(e)}")
            # 오류 시 기본 폴더 사용
            return self.vector_index_dir
    
    def get_document_types(self) -> List[Dict[str, str]]:
        """사용 가능한 문서 유형 목록 반환"""
        return [
            {"value": DocumentType.RFP, "label": "제안요청서 (RFP)", "description": "제안요청서, 입찰 문서"},
            {"value": DocumentType.LEGAL, "label": "법령/규정", "description": "법령, 규정, 정책 문서"},
            {"value": DocumentType.TECHNICAL, "label": "기술 문서", "description": "기술 명세서, 시스템 문서"},
            {"value": DocumentType.BUSINESS, "label": "비즈니스 요구사항", "description": "사업 계획서, 요구사항 문서"},
            {"value": DocumentType.MANUAL, "label": "매뉴얼/가이드", "description": "사용자 매뉴얼, 운영 가이드"},
            {"value": DocumentType.SPECIFICATION, "label": "명세서", "description": "소프트웨어 명세서, 설계 문서"},
            {"value": DocumentType.REPORT, "label": "보고서", "description": "분석 보고서, 연구 문서"},
            {"value": DocumentType.GENERAL, "label": "일반 문서", "description": "기타 일반적인 문서"}
        ]
    
    def get_embedding_strategy(self, document_type: str) -> Dict[str, Any]:
        """특정 문서 유형의 임베딩 전략 정보 반환"""
        return self.document_embedding_strategies.get(
            document_type, 
            self.document_embedding_strategies[DocumentType.GENERAL]
        )
    
    def get_all_embedding_strategies(self) -> Dict[str, Dict[str, Any]]:
        """모든 문서 유형의 임베딩 전략 정보 반환"""
        return self.document_embedding_strategies.copy()
    
    def update_embedding_strategy(self, document_type: str, strategy: Dict[str, Any]) -> Dict[str, Any]:
        """특정 문서 유형의 임베딩 전략 업데이트"""
        try:
            # 기존 전략이 있는지 확인
            if document_type not in self.document_embedding_strategies:
                raise ValueError(f"알 수 없는 문서 유형: {document_type}")
            
            # 전략 업데이트
            self.document_embedding_strategies[document_type].update(strategy)
            
            logger.info(f"임베딩 전략 업데이트 완료: {document_type}")
            return self.document_embedding_strategies[document_type]
            
        except Exception as e:
            logger.error(f"임베딩 전략 업데이트 오류: {str(e)}")
            raise e
    
    def _get_text_splitter(self, document_type: str) -> RecursiveCharacterTextSplitter:
        """문서 유형별 텍스트 분할기 반환"""
        strategy = self.document_embedding_strategies.get(document_type, self.document_embedding_strategies[DocumentType.GENERAL])
        
        return RecursiveCharacterTextSplitter(
            chunk_size=strategy["chunk_size"],
            chunk_overlap=strategy["chunk_overlap"],
            length_function=len,
            separators=strategy["separators"]
        )
    
    async def process_file(self, file_path: Path, document_type: str = DocumentType.GENERAL, 
                          embedding_provider: str = "ollama", embedding_model: str = None) -> Dict[str, Any]:
        """파일 처리 및 임베딩 (임베딩 제공자 선택 가능)"""
        start_time = time.time()
        
        try:
            logger.info(f"파일 처리 시작: {file_path.name}, 문서 유형: {document_type}, 임베딩 제공자: {embedding_provider}")
            
            # 문서 유형 검증
            valid_types = [DocumentType.RFP, DocumentType.LEGAL, DocumentType.TECHNICAL, DocumentType.BUSINESS, DocumentType.MANUAL, DocumentType.SPECIFICATION, DocumentType.REPORT, DocumentType.GENERAL]
            if document_type not in valid_types:
                document_type = DocumentType.GENERAL
                logger.warning(f"잘못된 문서 유형, 기본값으로 설정: {document_type}")
            
            # 임베딩 제공자 검증
            if embedding_provider == "azure_openai" and not self.azure_openai_service.is_available():
                logger.warning("Azure OpenAI가 사용할 수 없습니다. Ollama로 대체합니다.")
                embedding_provider = "ollama"
            
            # 1. PDF 텍스트 추출
            extracted_text = self._extract_text_from_pdf(file_path)
            
            # 2. 법률 문서 세부 분류 및 법률명 추출 (법률 문서인 경우)
            legal_subtype = None
            law_name = None
            if document_type == DocumentType.LEGAL:
                legal_subtype = self._classify_legal_document(file_path.name, extracted_text)
                law_name = self._extract_law_name_from_filename(file_path.name)
                logger.info(f"법률 문서 세부 분류: {legal_subtype}, 법률명: {law_name}")
            
            # 3. 유형별 폴더 구조 생성
            category_folder = self._create_category_folder(document_type, legal_subtype)
            
            # 4. 이미지 추출 및 OCR
            images_data = await self.image_service.extract_images_from_pdf(file_path)
            
            # 5. 문서 유형별 텍스트 분할
            # 파일명을 인스턴스 변수로 저장 (법령 청킹에서 사용)
            self._current_filename = file_path.name
            chunks = self._split_text_by_document_type(extracted_text, document_type)
            # 분할 결과가 비어있는 경우 폴백 분할 수행
            if not chunks and extracted_text and extracted_text.strip():
                logger.warning("텍스트 분할 결과가 비어있습니다. 폴백 분할을 수행합니다.")
                chunks = self._fallback_text_split(extracted_text)
            
            # 6. 이미지 청크 추가
            image_chunks = self._create_image_chunks(images_data)
            chunks.extend(image_chunks)
            # 텍스트/이미지 모두 비어있는 경우 최소 1개 플레이스홀더 청크 생성
            if not chunks:
                logger.warning("생성된 청크가 없습니다. 플레이스홀더 청크를 생성합니다.")
                placeholder_text = extracted_text if extracted_text and extracted_text.strip() else "빈 문서"
                chunks = [Document(
                    page_content=placeholder_text,
                    metadata={
                        "chunk_id": "placeholder_0",
                        "chunk_type": "text",
                        "document_type": document_type,
                        "chunk_index": 0,
                        "chunk_size": len(placeholder_text),
                        "splitting_method": "placeholder",
                        "regex_based": False
                    }
                )]
            
            # 7. 임베딩 생성 (선택된 제공자 사용)
            embeddings = await self._generate_embeddings(chunks, document_type, embedding_provider, embedding_model)
            
            # 6. FAISS 인덱스 생성 및 저장 (카테고리별)
            await self._create_and_save_faiss_index(file_path, chunks, embeddings, category_folder)
            
            # 7. 메타데이터 저장
            # 문서 유형별 임베딩 전략 정보 가져오기
            strategy_info = self.document_embedding_strategies.get(document_type, {})
            
            metadata = {
                "filename": file_path.name,
                "document_type": document_type,
                "embedding_strategy": strategy_info,
                "processing_date": datetime.now().isoformat(),
                "chunks_count": len(chunks),
                "images_count": len(images_data),
                "legal_subtype": legal_subtype if document_type == DocumentType.LEGAL else None,
                "law_name": law_name if document_type == DocumentType.LEGAL else None,
                "chunks": [
                    {
                        "chunk_id": chunk.metadata.get("chunk_id", f"chunk_{i}"),
                        "content": chunk.page_content[:200] + "..." if len(chunk.page_content) > 200 else chunk.page_content,
                        "metadata": chunk.metadata,
                        "chunk_type": chunk.metadata.get("chunk_type", "text")
                    }
                    for i, chunk in enumerate(chunks)
                ]
            }
            
            metadata_file = category_folder / f"{file_path.stem}_metadata.json"
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
            
            processing_time = time.time() - start_time
            logger.info(f"파일 처리 완료: {file_path.name}, 시간: {processing_time:.2f}초")
            
            return {
                "filename": file_path.name,
                "chunks_count": len(chunks),
                "processing_time": processing_time,
                "images_count": len(images_data),
                "embedding_strategy": strategy_info.get("description", "기본 전략"),
                "legal_subtype": legal_subtype if document_type == DocumentType.LEGAL else None,
                "law_name": law_name if document_type == DocumentType.LEGAL else None
            }
            
        except Exception as e:
            logger.error(f"파일 처리 오류: {str(e)}")
            raise e
    
    async def process_file_with_custom_strategy(self, file_path: Path, document_type: str, custom_strategy: Dict[str, Any]) -> Dict[str, Any]:
        """커스텀 임베딩 전략으로 파일 처리"""
        start_time = time.time()
        
        try:
            logger.info(f"커스텀 전략으로 파일 처리 시작: {file_path.name}")
            logger.info(f"커스텀 전략: {custom_strategy}")
            
            # 원본 전략 백업
            original_strategy = self.document_embedding_strategies.get(document_type)
            
            # 임시로 커스텀 전략 적용
            self.document_embedding_strategies[document_type] = custom_strategy
            
            try:
                # 1. PDF 텍스트 추출
                extracted_text = self._extract_text_from_pdf(file_path)
                
                # 2. 이미지 추출 및 OCR
                images_data = await self.image_service.extract_images_from_pdf(file_path)
                
                # 3. 커스텀 전략으로 텍스트 분할
                chunks = self._split_text_by_document_type(extracted_text, document_type)
                
                # 4. 이미지 청크 추가
                image_chunks = self._create_image_chunks(images_data)
                chunks.extend(image_chunks)
                
                # 5. 임베딩 생성
                embeddings = await self._generate_embeddings(chunks, document_type)
                
                # 6. FAISS 인덱스 생성 및 저장
                await self._create_and_save_faiss_index(file_path, chunks, embeddings)
                
                # 7. 메타데이터 저장 (커스텀 전략 정보 포함)
                metadata = {
                    "filename": file_path.name,
                    "document_type": document_type,
                    "embedding_strategy": custom_strategy,
                    "is_custom_strategy": True,
                    "processing_date": datetime.now().isoformat(),
                    "chunks_count": len(chunks),
                    "images_count": len(images_data),
                    "chunks": [
                        {
                            "chunk_id": chunk.metadata.get("chunk_id", f"chunk_{i}"),
                            "content": chunk.page_content[:200] + "..." if len(chunk.page_content) > 200 else chunk.page_content,
                            "metadata": chunk.metadata,
                            "chunk_type": chunk.metadata.get("chunk_type", "text")
                        }
                        for i, chunk in enumerate(chunks)
                    ]
                }
                
                metadata_file = self.vector_index_dir / f"{file_path.stem}_metadata.json"
                with open(metadata_file, 'w', encoding='utf-8') as f:
                    json.dump(metadata, f, ensure_ascii=False, indent=2)
                
                processing_time = time.time() - start_time
                logger.info(f"커스텀 전략 파일 처리 완료: {file_path.name}, 시간: {processing_time:.2f}초")
                
                return {
                    "filename": file_path.name,
                    "chunks_count": len(chunks),
                    "processing_time": processing_time,
                    "images_count": len(images_data),
                    "embedding_strategy": custom_strategy["description"],
                    "is_custom_strategy": True
                }
                
            finally:
                # 원본 전략 복원
                if original_strategy:
                    self.document_embedding_strategies[document_type] = original_strategy
                    
        except Exception as e:
            logger.error(f"커스텀 전략 파일 처리 오류: {str(e)}")
            raise e
    
    def _extract_text_from_pdf(self, file_path: Path) -> str:
        """PDF에서 텍스트 추출"""
        text = ""
        
        try:
            # PyMuPDF로 텍스트 추출
            doc = fitz.open(str(file_path))
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text += page.get_text("text")
            doc.close()
            
        except Exception as e:
            logger.warning(f"PyMuPDF 텍스트 추출 실패, PyPDF2 사용: {str(e)}")
            try:
                # PyPDF2로 대체 추출
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    for page in pdf_reader.pages:
                        text += page.extract_text()
            except Exception as e2:
                logger.error(f"PyPDF2 텍스트 추출도 실패: {str(e2)}")
                raise e2
        
        return text
    
    def _split_text_by_document_type(self, text: str, document_type: str) -> List[Document]:
        """문서 유형별 텍스트 분할 (정규식 기반 고급 분할 지원)"""
        try:
            strategy = self.document_embedding_strategies.get(document_type, self.document_embedding_strategies[DocumentType.GENERAL])
            
            # 요구사항 단위 청킹 확인 (RFP 전용)
            if (document_type == DocumentType.RFP and 
                strategy.get("chunking_options", {}).get("requirement_unit", False)):
                logger.info(f"요구사항 단위 청킹 사용: {document_type}")
                return self._split_text_by_requirement_unit(text, document_type, strategy)
            
            # 법령 구조 기반 분할 확인 (LEGAL 전용)
            elif document_type == DocumentType.LEGAL:
                logger.info(f"법령 구조 기반 분할 사용: {document_type}")
                return self._split_legal_text_by_articles(text, document_type)
            
            # 정규식 기반 분할 사용 여부 확인
            elif strategy.get("chunking_options", {}).get("use_regex", False) and strategy.get("regex_patterns"):
                logger.info(f"정규식 기반 분할 사용: {document_type}")
                return self._split_text_with_regex(text, document_type, strategy)
            else:
                logger.info(f"일반 분할 사용: {document_type}")
                return self._split_text_general(text, document_type, strategy)
                
        except Exception as e:
            logger.error(f"텍스트 분할 오류: {str(e)}")
            # 기본 분할로 폴백
            return self._fallback_text_split(text)
    
    def _split_text_by_requirement_unit(self, text: str, document_type: str, strategy: Dict[str, Any]) -> List[Document]:
        """요구사항 단위 텍스트 분할 (요구사항 고유번호 ~ - 산출물)"""
        try:
            regex_patterns = strategy.get("regex_patterns", [])
            chunking_options = strategy.get("chunking_options", {})
            
            # 요구사항 시작 패턴과 끝 패턴
            start_pattern = r'요구사항\s*고유번호'
            end_pattern = r'-\s*산출물'
            
            chunks = []
            current_chunk = []
            in_requirement = False
            
            # 텍스트를 라인별로 분할
            lines = text.split('\n')
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # 요구사항 시작 확인
                if re.search(start_pattern, line, re.IGNORECASE):
                    # 이전 청크가 있으면 저장
                    if current_chunk:
                        chunk_text = '\n'.join(current_chunk)
                        if chunk_text.strip():
                            chunks.append(chunk_text)
                    current_chunk = [line]
                    in_requirement = True
                    continue
                
                # 요구사항 끝 확인
                if in_requirement and re.search(end_pattern, line, re.IGNORECASE):
                    current_chunk.append(line)
                    # 요구사항 단위 청크 저장
                    chunk_text = '\n'.join(current_chunk)
                    if chunk_text.strip():
                        chunks.append(chunk_text)
                    current_chunk = []
                    in_requirement = False
                    continue
                
                # 현재 라인 추가
                if in_requirement:
                    current_chunk.append(line)
                else:
                    # 요구사항 외부 텍스트는 별도 청크로 처리
                    if line.strip():
                        chunks.append(line)
            
            # 마지막 청크 처리
            if current_chunk:
                chunk_text = '\n'.join(current_chunk)
                if chunk_text.strip():
                    chunks.append(chunk_text)
            
            # Document 객체로 변환
            documents = []
            for i, chunk in enumerate(chunks):
                if chunk.strip():
                    # 요구사항 단위인지 확인
                    is_requirement_unit = bool(re.search(start_pattern, chunk, re.IGNORECASE))
                    
                    doc = Document(
                        page_content=chunk.strip(),
                        metadata={
                            "chunk_id": f"requirement_chunk_{i}",
                            "chunk_type": "requirement_unit" if is_requirement_unit else "text",
                            "document_type": document_type,
                            "chunk_index": i,
                            "chunk_size": len(chunk),
                            "splitting_method": "requirement_based",
                            "regex_based": True,
                            "patterns_used": regex_patterns,
                            "is_requirement_unit": is_requirement_unit
                        }
                    )
                    documents.append(doc)
            
            logger.info(f"요구사항 단위 분할 완료: {len(documents)}개 청크 생성")
            return documents
            
        except Exception as e:
            logger.error(f"요구사항 단위 분할 오류: {str(e)}")
            return self._split_text_general(text, document_type, strategy)
    
    def _split_text_with_regex(self, text: str, document_type: str, strategy: Dict[str, Any]) -> List[Document]:
        """정규식 기반 텍스트 분할"""
        try:
            regex_patterns = strategy.get("regex_patterns", [])
            chunking_options = strategy.get("chunking_options", {})
            
            # 텍스트를 라인별로 분할
            lines = text.split('\n')
            chunks = []
            current_chunk = []
            current_size = 0
            
            min_chunk_size = chunking_options.get("min_chunk_size", 200)
            max_chunk_size = chunking_options.get("max_chunk_size", 2000)
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # 정규식 패턴 매칭 확인
                is_boundary = False
                for pattern in regex_patterns:
                    if re.match(pattern, line):
                        is_boundary = True
                        break
                
                # 청크 경계 확인
                if is_boundary and current_chunk and current_size >= min_chunk_size:
                    # 현재 청크 저장
                    chunk_text = '\n'.join(current_chunk)
                    if chunk_text.strip():
                        chunks.append(chunk_text)
                    current_chunk = []
                    current_size = 0
                
                # 라인 추가
                current_chunk.append(line)
                current_size += len(line)
                
                # 최대 크기 초과 시 강제 분할
                if current_size >= max_chunk_size:
                    chunk_text = '\n'.join(current_chunk)
                    if chunk_text.strip():
                        chunks.append(chunk_text)
                    current_chunk = []
                    current_size = 0
            
            # 마지막 청크 처리
            if current_chunk:
                chunk_text = '\n'.join(current_chunk)
                if chunk_text.strip():
                    chunks.append(chunk_text)
            
            # Document 객체로 변환
            documents = []
            for i, chunk in enumerate(chunks):
                if chunk.strip():
                    doc = Document(
                        page_content=chunk.strip(),
                        metadata={
                            "chunk_id": f"chunk_{i}",
                            "chunk_type": "text",
                            "document_type": document_type,
                            "chunk_index": i,
                            "chunk_size": len(chunk),
                            "splitting_method": strategy["splitting_method"],
                            "regex_based": True,
                            "patterns_used": regex_patterns
                        }
                    )
                    documents.append(doc)
            
            logger.info(f"정규식 기반 분할 완료: {len(documents)}개 청크 생성")
            return documents
            
        except Exception as e:
            logger.error(f"정규식 기반 분할 오류: {str(e)}")
            return self._split_text_general(text, document_type, strategy)
    
    def _split_text_general(self, text: str, document_type: str, strategy: Dict[str, Any]) -> List[Document]:
        """일반 텍스트 분할"""
        try:
            # 문서 유형별 분할기 가져오기
            text_splitter = self._get_text_splitter(document_type)
            
            # 텍스트 분할
            chunks = text_splitter.split_text(text)
            
            # 청크를 Document 객체로 변환
            documents = []
            for i, chunk in enumerate(chunks):
                if chunk.strip():  # 빈 청크 제외
                    doc = Document(
                        page_content=chunk.strip(),
                        metadata={
                            "chunk_id": f"chunk_{i}",
                            "chunk_type": "text",
                            "document_type": document_type,
                            "chunk_index": i,
                            "chunk_size": len(chunk),
                            "splitting_method": strategy["splitting_method"],
                            "regex_based": False
                        }
                    )
                    documents.append(doc)
            
            logger.info(f"일반 분할 완료: {len(documents)}개 청크 생성")
            return documents
            
        except Exception as e:
            logger.error(f"일반 분할 오류: {str(e)}")
            return self._fallback_text_split(text)
    
    def _fallback_text_split(self, text: str) -> List[Document]:
        """폴백 텍스트 분할"""
        try:
            # 기본 분할기 사용
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len,
                separators=["\n\n", "\n", " ", ""]
            )
            
            chunks = splitter.split_text(text)
            documents = []
            
            for i, chunk in enumerate(chunks):
                if chunk.strip():
                    doc = Document(
                        page_content=chunk.strip(),
                        metadata={
                            "chunk_id": f"fallback_chunk_{i}",
                            "chunk_type": "text",
                            "chunk_index": i,
                            "chunk_size": len(chunk),
                            "splitting_method": "fallback",
                            "regex_based": False
                        }
                    )
                    documents.append(doc)
            
            logger.info(f"폴백 분할 완료: {len(documents)}개 청크 생성")
            return documents
            
        except Exception as e:
            logger.error(f"폴백 분할 오류: {str(e)}")
            # 최소한 하나의 Document 객체는 반환
            return [Document(
                page_content=text[:1000] if text else "빈 문서",
                metadata={
                    "chunk_id": "error_fallback_chunk",
                    "chunk_type": "text",
                    "chunk_index": 0,
                    "chunk_size": len(text) if text else 0,
                    "splitting_method": "error_fallback",
                    "regex_based": False
                }
            )]
    
    def _split_legal_text_by_articles(self, text: str, document_type: str) -> List[Document]:
        """법령 문서를 조문 단위로 분할 (편/장/절/조 구조 지원)"""
        chunks = []
        
        # 텍스트를 라인별로 분할
        lines = text.split('\n')
        current_chunk = None
        current_structure = {"편": "", "장": "", "절": "", "조문번호": "", "조문제목": ""}
        chunk_id_counter = 1
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # 편(Part) 패턴 확인
            part_match = re.search(r'제\s*(\d+)\s*편\s*(.+)?', line)
            if part_match:
                # 이전 청크 저장
                if current_chunk and current_chunk["text"].strip():
                    chunks.append(self._create_legal_document(current_chunk, document_type, chunk_id_counter))
                    chunk_id_counter += 1
                
                # 새로운 편 시작
                current_structure["편"] = f"제{part_match.group(1)}편"
                current_structure["장"] = ""
                current_structure["절"] = ""
                current_structure["조문번호"] = ""
                current_structure["조문제목"] = ""
                
                current_chunk = {
                    "meta": current_structure.copy(),
                    "text": line
                }
                continue
            
            # 장(Chapter) 패턴 확인
            chapter_match = re.search(r'제\s*(\d+)\s*장\s*(.+)?', line)
            if chapter_match:
                # 이전 청크 저장
                if current_chunk and current_chunk["text"].strip():
                    chunks.append(self._create_legal_document(current_chunk, document_type, chunk_id_counter))
                    chunk_id_counter += 1
                
                # 새로운 장 시작
                current_structure["장"] = f"제{chapter_match.group(1)}장"
                current_structure["절"] = ""
                current_structure["조문번호"] = ""
                current_structure["조문제목"] = ""
                
                current_chunk = {
                    "meta": current_structure.copy(),
                    "text": line
                }
                continue
            
            # 절(Section) 패턴 확인
            section_match = re.search(r'제\s*(\d+)\s*절\s*(.+)?', line)
            if section_match:
                # 이전 청크 저장
                if current_chunk and current_chunk["text"].strip():
                    chunks.append(self._create_legal_document(current_chunk, document_type, chunk_id_counter))
                    chunk_id_counter += 1
                
                # 새로운 절 시작
                current_structure["절"] = f"제{section_match.group(1)}절"
                current_structure["조문번호"] = ""
                current_structure["조문제목"] = ""
                
                current_chunk = {
                    "meta": current_structure.copy(),
                    "text": line
                }
                continue
            
            # 조문(Article) 패턴 확인 - 더 정확한 패턴으로 수정
            article_match = re.search(r'제\s*(\d+)\s*조(?:\s*\(([^)]+)\))?', line)
            # 추가 패턴: 조문번호만 있는 경우도 확인
            if not article_match:
                article_match = re.search(r'^(\d+)\s*조(?:\s*\(([^)]+)\))?', line)
            if article_match:
                # 이전 청크 저장
                if current_chunk and current_chunk["text"].strip():
                    chunks.append(self._create_legal_document(current_chunk, document_type, chunk_id_counter))
                    chunk_id_counter += 1
                
                # 새로운 조문 시작
                article_num = article_match.group(1)
                article_title = article_match.group(2) if article_match.group(2) else ""
                
                # 조문번호 형식 통일
                if line.startswith('제'):
                    current_structure["조문번호"] = f"제{article_num}조"
                else:
                    current_structure["조문번호"] = f"제{article_num}조"
                current_structure["조문제목"] = article_title
                
                current_chunk = {
                    "meta": current_structure.copy(),
                    "text": line
                }
                continue
            
            # 일반 텍스트 라인
            if current_chunk:
                current_chunk["text"] += "\n" + line
            else:
                # 구조 정보가 없는 경우 기본 청크 생성
                current_chunk = {
                    "meta": current_structure.copy(),
                    "text": line
                }
        
        # 마지막 청크 저장
        if current_chunk and current_chunk["text"].strip():
            chunks.append(self._create_legal_document(current_chunk, document_type, chunk_id_counter))
        
        return chunks
    
    def _create_legal_document(self, chunk_data: Dict[str, Any], document_type: str, chunk_id: int) -> Document:
        """법령 청크를 Document 객체로 변환"""
        # 파일명 추출 (process_file에서 전달받은 파일명 사용)
        filename = getattr(self, '_current_filename', 'unknown.pdf')
        
        # 법률명 추출
        law_name = self._extract_law_name_from_filename(filename)
        
        metadata = {
            "text": chunk_data["text"],
            "page": 1,  # 기본값, 필요시 수정 가능
            "filename": filename,
            "law_name": law_name,  # 법률명 추가
            "조문번호": chunk_data["meta"]["조문번호"],
            "조문제목": chunk_data["meta"]["조문제목"],
            "편": chunk_data["meta"]["편"],
            "장": chunk_data["meta"]["장"],
            "절": chunk_data["meta"]["절"],
            "id": chunk_id
        }
        
        # 영어 메타데이터 필드 추가
        metadata["article_number"] = metadata.get("조문번호", "")
        metadata["article_title"] = metadata.get("조문제목", "")
        metadata["chapter"] = metadata.get("편", "")
        metadata["section"] = metadata.get("장", "")
        metadata["subsection"] = metadata.get("절", "")
        
        return Document(
            page_content=chunk_data["text"],
            metadata=metadata
        )
    
    def _extract_article_title(self, article_match: str) -> str:
        """조문 제목 추출 (예: 제1조(상인-당연상인) -> 상인-당연상인)"""
        title_match = re.search(r'\(([^)]+)\)', article_match)
        return title_match.group(1) if title_match else ""
    
    # 기존 항 단위 분할 메서드는 제거 (새로운 구조 기반 분할로 대체)
    
    # 기존 복잡한 메타데이터 추출 메서드는 제거 (새로운 구조 기반 메타데이터로 대체)
    
    def _extract_legal_keywords(self, text: str) -> List[str]:
        """법령 키워드 추출"""
        keywords = []
        
        # 한글 명사 추출 (간단한 버전)
        korean_words = re.findall(r'[가-힣]{2,}', text)
        
        # 법령 전문 용어 필터링
        legal_terms = []
        for word in korean_words:
            if len(word) >= 2 and word not in ['것은', '경우', '때는', '이를', '그런', '이런']:
                legal_terms.append(word)
        
        # 중복 제거 및 빈도순 정렬
        from collections import Counter
        word_freq = Counter(legal_terms)
        keywords = [word for word, freq in word_freq.most_common(10)]
        
        return keywords
    
    def _detect_legal_special_patterns(self, text: str) -> Dict[str, bool]:
        """법령 특수 패턴 탐지"""
        patterns = {}
        
        for pattern_type, keywords in self.legal_keywords.items():
            patterns[pattern_type] = any(keyword in text for keyword in keywords)
        
        return patterns
    
    def _extract_legal_references(self, text: str) -> List[str]:
        """조문 참조 추출"""
        references = []
        
        # 조문 참조 패턴
        ref_patterns = [
            r'제\s*(\d+)\s*조',
            r'제\s*(\d+)\s*항',
            r'제\s*(\d+)\s*호',
            r'이\s*법',
            r'동\s*조',
            r'전\s*조',
            r'다음\s*각\s*호'
        ]
        
        for pattern in ref_patterns:
            matches = re.findall(pattern, text)
            references.extend([match if isinstance(match, str) else f"제{match}조" for match in matches])
        
        return list(set(references))  # 중복 제거
    
    def _calculate_legal_search_priority(self, text: str, special_patterns: Dict[str, bool]) -> int:
        """법령 검색 우선순위 계산"""
        priority = 1
        
        # 정의 조항은 높은 우선순위
        if special_patterns.get("definitions", False):
            priority += 3
        
        # 벌칙 조항은 중요도 높음
        if special_patterns.get("penalties", False):
            priority += 2
        
        # 예외 조항도 중요
        if special_patterns.get("exceptions", False):
            priority += 1
        
        return priority
    
    def _classify_legal_content_type(self, text: str, special_patterns: Dict[str, bool]) -> str:
        """법령 내용 유형 분류"""
        if special_patterns.get("definitions", False):
            return "definition"
        elif special_patterns.get("penalties", False):
            return "penalty"
        elif special_patterns.get("exceptions", False):
            return "exception"
        elif special_patterns.get("enforcement", False):
            return "enforcement"
        elif special_patterns.get("amendments", False):
            return "amendment"
        else:
            return "general"
    
    def _split_legal_special_sections(self, text: str, document_type: str) -> List[Document]:
        """특수 섹션 분할 (부칙, 별표 등)"""
        chunks = []
        splitter = self._get_text_splitter(document_type)
        
        # 기본 분할 후 법령 메타데이터 추가
        text_chunks = splitter.split_text(text)
        for i, chunk_text in enumerate(text_chunks):
            # 특수 패턴 탐지
            special_patterns = self._detect_legal_special_patterns(chunk_text)
            keywords = self._extract_legal_keywords(chunk_text)
            
            chunk_id = f"special_{i}_{hashlib.md5(chunk_text.encode()).hexdigest()[:8]}"
            
            metadata = {
                "chunk_id": chunk_id,
                "chunk_type": "legal_special",
                "document_type": document_type,
                "chunk_index": i,
                "keywords": keywords,
                "special_patterns": special_patterns,
                "content_type": self._classify_legal_content_type(chunk_text, special_patterns)
            }
            
            chunks.append(Document(
                page_content=chunk_text,
                metadata=metadata
            ))
        
        return chunks
    
    def _create_image_chunks(self, images_data: List[Dict[str, Any]]) -> List[Document]:
        """이미지 데이터로 청크 생성"""
        chunks = []
        
        for image_data in images_data:
            # OCR 텍스트와 캡션을 결합
            content = ""
            if image_data.get("ocr_text"):
                content += f"OCR 텍스트: {image_data['ocr_text']}\n"
            if image_data.get("caption"):
                content += f"이미지 캡션: {image_data['caption']}\n"
            
            if content:
                chunk_id = f"image_{image_data['image_id']}"
                chunks.append(Document(
                    page_content=content,
                    metadata={
                        "chunk_id": chunk_id,
                        "chunk_type": "image",
                        "image_id": image_data["image_id"],
                        "image_type": image_data.get("image_type", "unknown"),
                        "page_number": image_data.get("page_number", 0),
                        "base64_data": image_data.get("base64_data", "")
                    }
                ))
        
        return chunks
    
    async def _generate_embeddings(self, chunks: List[Document], document_type: str, embedding_provider: str = "ollama", embedding_model: str = None) -> np.ndarray:
        """문서 유형별 임베딩 생성 (Ollama 또는 Azure OpenAI 선택 가능)"""
        embeddings = []
        strategy = self.document_embedding_strategies[document_type]
        
        logger.info(f"임베딩 생성 시작: {len(chunks)}개 청크, 전략: {strategy['description']}, 제공자: {embedding_provider}")
        
        # Azure OpenAI 사용 시 배치 처리
        if embedding_provider == "azure_openai" and self.azure_openai_service.is_available():
            return await self._generate_embeddings_azure_openai(chunks, document_type, embedding_model)
        
        # Ollama 사용 (기본값)
        for i, chunk in enumerate(chunks):
            try:
                # Document 객체 검증
                if not isinstance(chunk, Document):
                    logger.error(f"청크 {i}가 Document 객체가 아닙니다: {type(chunk)}")
                    embeddings.append([0.0] * 384)
                    continue
                
                # 빈 내용 검증
                if not chunk.page_content or not chunk.page_content.strip():
                    logger.warning(f"청크 {i}의 내용이 비어있습니다")
                    embeddings.append([0.0] * 384)
                    continue
                
                # 문서 유형별 프롬프트 전처리
                prompt = self._preprocess_prompt_by_document_type(chunk.page_content, document_type)
                
                # Ollama 임베딩 API 호출
                response = requests.post(
                    f"{self.ollama_base_url}/api/embeddings",
                    json={
                        "model": self.embedding_model,
                        "prompt": prompt
                    },
                    timeout=120  # 2분 타임아웃
                )
                
                if response.status_code == 200:
                    embedding = response.json()["embedding"]
                    embeddings.append(embedding)
                else:
                    logger.error(f"임베딩 생성 실패: {response.status_code}")
                    # 기본값으로 0 벡터 사용
                    embeddings.append([0.0] * 384)  # 기본 차원
                    
            except Exception as e:
                logger.error(f"임베딩 생성 오류 (청크 {i}): {str(e)}")
                embeddings.append([0.0] * 384)
                
            # API 호출 간격 조절
            await asyncio.sleep(0.1)
        
        logger.info(f"임베딩 생성 완료: {len(embeddings)}개 임베딩")
        return np.array(embeddings, dtype=np.float32)
    
    async def _generate_embeddings_azure_openai(self, chunks: List[Document], document_type: str, embedding_model: str = None) -> np.ndarray:
        """Azure OpenAI를 사용한 임베딩 생성 (배치 처리)"""
        try:
            # 텍스트 추출 및 전처리
            texts = []
            valid_chunks = []
            
            for i, chunk in enumerate(chunks):
                # Document 객체 검증
                if not isinstance(chunk, Document):
                    logger.error(f"청크 {i}가 Document 객체가 아닙니다: {type(chunk)}")
                    continue
                
                # 빈 내용 검증
                if not chunk.page_content or not chunk.page_content.strip():
                    logger.warning(f"청크 {i}의 내용이 비어있습니다")
                    continue
                
                # 문서 유형별 프롬프트 전처리
                prompt = self._preprocess_prompt_by_document_type(chunk.page_content, document_type)
                texts.append(prompt)
                valid_chunks.append(chunk)
            
            if not texts:
                logger.warning("처리할 텍스트가 없습니다.")
                return np.array([], dtype=np.float32)
            
            # Azure OpenAI 배치 임베딩 생성
            embeddings = self.azure_openai_service.create_embeddings_batch(texts, embedding_model)
            
            # 결과 검증 및 패딩
            result_embeddings = []
            for i, embedding in enumerate(embeddings):
                if embedding and len(embedding) > 0:
                    result_embeddings.append(embedding)
                else:
                    logger.warning(f"청크 {i}의 임베딩이 비어있습니다")
                    # 기본 차원으로 0 벡터 생성
                    default_dim = 1536 if embedding_model == "text-embedding-3-large" else 3072
                    result_embeddings.append([0.0] * default_dim)
            
            logger.info(f"Azure OpenAI 임베딩 생성 완료: {len(result_embeddings)}개 임베딩")
            return np.array(result_embeddings, dtype=np.float32)
            
        except Exception as e:
            logger.error(f"Azure OpenAI 임베딩 생성 오류: {str(e)}")
            # 오류 시 기본 차원으로 0 벡터 반환
            default_dim = 1536 if embedding_model == "text-embedding-3-large" else 3072
            return np.array([[0.0] * default_dim] * len(chunks), dtype=np.float32)
    
    def _preprocess_prompt_by_document_type(self, content: str, document_type: str) -> str:
        """문서 유형별 프롬프트 전처리"""
        if document_type == DocumentType.RFP:
            # RFP는 요구사항 정보 강조
            return f"제안요청서 내용: {content}"
        elif document_type == DocumentType.LEGAL:
            # LEGAL은 법령 정보 강조
            return f"법령/규정 내용: {content}"
        elif document_type == DocumentType.TECHNICAL:
            # TECHNICAL은 기술 정보 강조
            return f"기술 문서 내용: {content}"
        else:
            # 일반 문서는 내용 그대로 사용
            return content
    
    async def _create_and_save_faiss_index(self, file_path: Path, chunks: List[Document], embeddings: np.ndarray, category_folder: Path = None):
        """FAISS 인덱스 생성 및 저장 (카테고리별)"""
        try:
            # 임베딩 차원 확인
            if embeddings.size == 0:
                logger.warning("임베딩이 비어있습니다.")
                return
            
            dimension = embeddings.shape[1]
            
            # FAISS 인덱스 생성
            index = faiss.IndexFlatL2(dimension)
            index.add(embeddings)
            
            # 카테고리 폴더가 지정되지 않으면 기본 폴더 사용
            if category_folder is None:
                category_folder = self.vector_index_dir
            
            # 인덱스 저장 (카테고리별 폴더에)
            index_file = category_folder / f"{file_path.stem}_index.faiss"
            faiss.write_index(index, str(index_file))
            
            # 청크 데이터 저장 (카테고리별 폴더에)
            chunks_data = []
            for i, chunk in enumerate(chunks):
                chunks_data.append({
                    "id": i,
                    "content": chunk.page_content,
                    "metadata": chunk.metadata
                })
            
            chunks_file = category_folder / f"{file_path.stem}_chunks.json"
            with open(chunks_file, 'w', encoding='utf-8') as f:
                json.dump(chunks_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"FAISS 인덱스 저장 완료: {index_file}")
            
        except Exception as e:
            logger.error(f"FAISS 인덱스 생성 오류: {str(e)}")
            raise e
    
    async def search_similar_chunks(self, query: str, filename: Optional[str] = None, top_k: int = 5) -> List[Dict[str, Any]]:
        """유사도 기반 청크 검색"""
        try:
            # 쿼리 임베딩 생성
            response = requests.post(
                f"{self.ollama_base_url}/api/embeddings",
                json={
                    "model": self.embedding_model,
                    "prompt": query
                },
                timeout=120  # 2분 타임아웃
            )
            
            if response.status_code != 200:
                logger.error(f"쿼리 임베딩 생성 실패: {response.status_code}")
                return []
            
            query_embedding = np.array([response.json()["embedding"]], dtype=np.float32)
            
            results = []
            
            # 특정 파일 검색 또는 모든 파일 검색
            if filename:
                file_stem = Path(filename).stem
                # 해당 파일명의 index 파일을 재귀적으로 검색
                search_files = []
                for index_file in self.vector_index_dir.rglob(f"{file_stem}_index.faiss"):
                    search_files.append((file_stem, index_file.parent))
                if not search_files:
                    # 폴백: 기존 방식으로 검색
                    search_files = [file_stem]
            else:
                # 재귀적으로 모든 하위 디렉토리에서 index 파일 검색
                search_files = []
                for index_file in self.vector_index_dir.rglob("*_index.faiss"):
                    file_stem = index_file.stem.replace("_index", "")
                    search_files.append((file_stem, index_file.parent))
            
            for file_info in search_files:
                if isinstance(file_info, tuple):
                    file_stem, file_dir = file_info
                    index_file = file_dir / f"{file_stem}_index.faiss"
                    chunks_file = file_dir / f"{file_stem}_chunks.json"
                else:
                    # 이전 방식과의 호환성 (특정 파일 검색시)
                    file_stem = file_info
                    index_file = self.vector_index_dir / f"{file_stem}_index.faiss"
                    chunks_file = self.vector_index_dir / f"{file_stem}_chunks.json"
                
                if not index_file.exists() or not chunks_file.exists():
                    continue
                
                try:
                    # 캐시에서 인덱스와 청크 데이터 로드 시도
                    if file_stem in self._index_cache and file_stem in self._chunks_cache:
                        index = self._index_cache[file_stem]
                        chunks_data = self._chunks_cache[file_stem]
                    else:
                        # FAISS 인덱스 로드 (시간 소요)
                        logger.info(f"FAISS 인덱스 로드 중: {file_stem} ({index_file.stat().st_size / 1024 / 1024:.1f}MB)")
                        index = faiss.read_index(str(index_file))
                        
                        # 청크 데이터 로드
                        with open(chunks_file, 'r', encoding='utf-8') as f:
                            chunks_data = json.load(f)
                        
                        # 캐시에 저장 (LRU 방식)
                        self._update_cache(file_stem, index, chunks_data)
                        logger.info(f"인덱스 캐시 저장 완료: {file_stem}")
                    
                    # 유사도 검색
                    distances, indices = index.search(query_embedding, min(top_k, len(chunks_data)))
                    
                    for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                        if idx < len(chunks_data):
                            chunk = chunks_data[idx]
                            results.append({
                                "filename": f"{file_stem}.pdf",
                                "chunk_id": chunk["metadata"].get("chunk_id", f"chunk_{idx}"),
                                "content": chunk["content"],
                                "metadata": chunk["metadata"],
                                "similarity_score": float(1 / (1 + distance))  # 거리를 유사도로 변환
                            })
                
                except Exception as e:
                    logger.error(f"파일 {file_stem} 검색 오류: {str(e)}")
                    continue
            
            # 유사도 기준으로 정렬
            results.sort(key=lambda x: x["similarity_score"], reverse=True)
            
            return results[:top_k]
            
        except Exception as e:
            logger.error(f"유사도 검색 오류: {str(e)}")
            return []
    
    def _update_cache(self, file_stem: str, index, chunks_data: list):
        """LRU 방식으로 캐시 업데이트"""
        try:
            # 캐시 크기 제한
            if len(self._index_cache) >= self.max_cache_size:
                # 가장 오래된 항목 제거 (간단한 FIFO 방식)
                oldest_key = next(iter(self._index_cache))
                del self._index_cache[oldest_key]
                del self._chunks_cache[oldest_key]
                logger.info(f"캐시 공간 확보: {oldest_key} 제거")
            
            # 새 항목 추가
            self._index_cache[file_stem] = index
            self._chunks_cache[file_stem] = chunks_data
            
        except Exception as e:
            logger.error(f"캐시 업데이트 오류: {str(e)}")
    
    def get_file_chunks(self, filename: str) -> List[Dict[str, Any]]:
        """파일의 모든 청크 조회"""
        try:
            file_stem = Path(filename).stem
            chunks_file = self.vector_index_dir / f"{file_stem}_chunks.json"
            
            if not chunks_file.exists():
                return []
            
            with open(chunks_file, 'r', encoding='utf-8') as f:
                chunks_data = json.load(f)
            
            return chunks_data
            
        except Exception as e:
            logger.error(f"파일 청크 조회 오류: {str(e)}")
            return []
    
    def get_vector_db_info(self) -> Dict[str, Any]:
        """벡터 DB 정보 조회"""
        try:
            info = {
                "total_files": 0,
                "total_vectors": 0,
                "index_files": [],
                "total_size": 0
            }
            
            for index_file in self.vector_index_dir.glob("*_index.faiss"):
                file_stem = index_file.stem.replace("_index", "")
                chunks_file = self.vector_index_dir / f"{file_stem}_chunks.json"
                
                if chunks_file.exists():
                    with open(chunks_file, 'r', encoding='utf-8') as f:
                        chunks_data = json.load(f)
                    
                    info["total_files"] += 1
                    info["total_vectors"] += len(chunks_data)
                    info["index_files"].append({
                        "filename": f"{file_stem}.pdf",
                        "vectors_count": len(chunks_data),
                        "index_size": index_file.stat().st_size
                    })
                    info["total_size"] += index_file.stat().st_size
            
            return info
            
        except Exception as e:
            logger.error(f"벡터 DB 정보 조회 오류: {str(e)}")
            return {
                "total_files": 0,
                "total_vectors": 0,
                "index_files": [],
                "total_size": 0
            } 
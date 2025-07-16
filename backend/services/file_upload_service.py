import os
import json
import time
import re
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
import asyncio
from datetime import datetime
from enum import Enum

import fitz  # PyMuPDF
import PyPDF2
import requests
import numpy as np
import faiss
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from .image_processing_service import ImageProcessingService
from config.settings import settings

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
        
        # 문서 유형별 임베딩 전략 설정
        self.document_embedding_strategies = {
            DocumentType.RFP.value: {
                "chunk_size": settings.default_chunk_size,
                "chunk_overlap": settings.default_chunk_overlap,
                "separators": ["\n\n", "\n", " ", ""],
                "splitting_method": "requirement_based",
                "description": "제안요청서 - 요구사항 기반 분할"
            },
            DocumentType.LEGAL.value: {
                "chunk_size": 800,
                "chunk_overlap": 150,
                "separators": ["\n\n", "\n", ".", " ", ""],
                "splitting_method": "legal_based",
                "description": "법령/규정 - 조항 기반 분할 (추후 지시에 따라 변경 예정)"
            },
            DocumentType.TECHNICAL.value: {
                "chunk_size": 1200,
                "chunk_overlap": 250,
                "separators": ["\n\n", "\n", " ", ""],
                "splitting_method": "general",
                "description": "기술 문서 - 일반적인 분할 전략"
            },
            DocumentType.BUSINESS.value: {
                "chunk_size": settings.default_chunk_size,
                "chunk_overlap": settings.default_chunk_overlap,
                "separators": ["\n\n", "\n", " ", ""],
                "splitting_method": "general",
                "description": "비즈니스 문서 - 일반적인 분할 전략"
            },
            DocumentType.MANUAL.value: {
                "chunk_size": 1500,
                "chunk_overlap": 300,
                "separators": ["\n\n", "\n", " ", ""],
                "splitting_method": "general",
                "description": "매뉴얼 - 일반적인 분할 전략"
            },
            DocumentType.SPECIFICATION.value: {
                "chunk_size": settings.default_chunk_size,
                "chunk_overlap": settings.default_chunk_overlap,
                "separators": ["\n\n", "\n", " ", ""],
                "splitting_method": "general",
                "description": "명세서 - 일반적인 분할 전략"
            },
            DocumentType.REPORT.value: {
                "chunk_size": settings.default_chunk_size,
                "chunk_overlap": settings.default_chunk_overlap,
                "separators": ["\n\n", "\n", " ", ""],
                "splitting_method": "general",
                "description": "보고서 - 일반적인 분할 전략"
            },
            DocumentType.GENERAL.value: {
                "chunk_size": settings.default_chunk_size,
                "chunk_overlap": settings.default_chunk_overlap,
                "separators": ["\n\n", "\n", " ", ""],
                "splitting_method": "general",
                "description": "일반 문서 - 일반적인 분할 전략"
            }
        }
        
        # 이미지 처리 서비스 초기화
        self.image_service = ImageProcessingService()
        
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
    
    def get_document_types(self) -> List[Dict[str, str]]:
        """사용 가능한 문서 유형 목록 반환"""
        return [
            {"value": DocumentType.RFP.value, "label": "제안요청서 (RFP)", "description": "제안요청서, 입찰 문서"},
            {"value": DocumentType.LEGAL.value, "label": "법령/규정", "description": "법령, 규정, 정책 문서"},
            {"value": DocumentType.TECHNICAL.value, "label": "기술 문서", "description": "기술 명세서, 시스템 문서"},
            {"value": DocumentType.BUSINESS.value, "label": "비즈니스 요구사항", "description": "사업 계획서, 요구사항 문서"},
            {"value": DocumentType.MANUAL.value, "label": "매뉴얼/가이드", "description": "사용자 매뉴얼, 운영 가이드"},
            {"value": DocumentType.SPECIFICATION.value, "label": "명세서", "description": "소프트웨어 명세서, 설계 문서"},
            {"value": DocumentType.REPORT.value, "label": "보고서", "description": "분석 보고서, 연구 문서"},
            {"value": DocumentType.GENERAL.value, "label": "일반 문서", "description": "기타 일반적인 문서"}
        ]
    
    def get_embedding_strategy(self, document_type: str) -> Dict[str, Any]:
        """특정 문서 유형의 임베딩 전략 정보 반환"""
        return self.document_embedding_strategies.get(
            document_type, 
            self.document_embedding_strategies[DocumentType.GENERAL.value]
        )
    
    def get_all_embedding_strategies(self) -> Dict[str, Dict[str, Any]]:
        """모든 문서 유형의 임베딩 전략 정보 반환"""
        return self.document_embedding_strategies.copy()
    
    def _get_text_splitter(self, document_type: str) -> RecursiveCharacterTextSplitter:
        """문서 유형별 텍스트 분할기 반환"""
        strategy = self.document_embedding_strategies.get(document_type, self.document_embedding_strategies[DocumentType.GENERAL.value])
        
        return RecursiveCharacterTextSplitter(
            chunk_size=strategy["chunk_size"],
            chunk_overlap=strategy["chunk_overlap"],
            length_function=len,
            separators=strategy["separators"]
        )
    
    async def process_file(self, file_path: Path, document_type: str = DocumentType.GENERAL.value) -> Dict[str, Any]:
        """파일 처리 및 임베딩"""
        start_time = time.time()
        
        try:
            logger.info(f"파일 처리 시작: {file_path.name}, 문서 유형: {document_type}")
            
            # 문서 유형 검증
            valid_types = [dt.value for dt in DocumentType]
            if document_type not in valid_types:
                document_type = DocumentType.GENERAL.value
                logger.warning(f"잘못된 문서 유형, 기본값으로 설정: {document_type}")
            
            # 문서 유형별 임베딩 전략 로그
            strategy = self.document_embedding_strategies[document_type]
            logger.info(f"임베딩 전략: {strategy['description']}")
            
            # 1. PDF 텍스트 추출
            extracted_text = self._extract_text_from_pdf(file_path)
            
            # 2. 이미지 추출 및 OCR
            images_data = await self.image_service.extract_images_from_pdf(file_path)
            
            # 3. 문서 유형별 텍스트 분할
            chunks = self._split_text_by_document_type(extracted_text, document_type)
            
            # 4. 이미지 청크 추가
            image_chunks = self._create_image_chunks(images_data)
            chunks.extend(image_chunks)
            
            # 5. 임베딩 생성
            embeddings = await self._generate_embeddings(chunks, document_type)
            
            # 6. FAISS 인덱스 생성 및 저장
            await self._create_and_save_faiss_index(file_path, chunks, embeddings)
            
            # 7. 메타데이터 저장
            metadata = {
                "filename": file_path.name,
                "document_type": document_type,
                "embedding_strategy": strategy,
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
            logger.info(f"파일 처리 완료: {file_path.name}, 시간: {processing_time:.2f}초")
            
            return {
                "filename": file_path.name,
                "chunks_count": len(chunks),
                "processing_time": processing_time,
                "images_count": len(images_data),
                "embedding_strategy": strategy["description"]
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
        """문서 유형별로 텍스트 분할"""
        chunks = []
        splitter = self._get_text_splitter(document_type)
        
        if document_type == DocumentType.RFP.value:
            # RFP는 요구사항 기반 분할 (현재 방식 유지)
            requirement_matches = []
            for pattern in self.requirement_patterns:
                matches = list(re.finditer(pattern, text))
                requirement_matches.extend(matches)
            
            requirement_matches.sort(key=lambda x: x.start())
            
            if requirement_matches:
                for i, match in enumerate(requirement_matches):
                    req_id = match.group()
                    start_pos = match.start()
                    
                    if i + 1 < len(requirement_matches):
                        end_pos = requirement_matches[i + 1].start()
                    else:
                        end_pos = len(text)
                    
                    chunk_text = text[start_pos:end_pos].strip()
                    
                    if chunk_text:
                        chunk_id = f"{req_id}_{hashlib.md5(chunk_text.encode()).hexdigest()[:8]}"
                        chunks.append(Document(
                            page_content=chunk_text,
                            metadata={
                                "chunk_id": chunk_id,
                                "requirement_id": req_id,
                                "chunk_type": "requirement",
                                "start_pos": start_pos,
                                "end_pos": end_pos,
                                "document_type": document_type
                            }
                        ))
            
            # 요구사항이 없는 경우 일반 분할
            if not chunks:
                text_chunks = splitter.split_text(text)
                for i, chunk_text in enumerate(text_chunks):
                    chunk_id = f"chunk_{i}_{hashlib.md5(chunk_text.encode()).hexdigest()[:8]}"
                    chunks.append(Document(
                        page_content=chunk_text,
                        metadata={
                            "chunk_id": chunk_id,
                            "chunk_type": "text",
                            "chunk_index": i,
                            "document_type": document_type
                        }
                    ))
        
        elif document_type == DocumentType.LEGAL.value:
            # LEGAL은 법령 특화 분할 (조문/항/호 단위)
            chunks = self._split_legal_text_by_articles(text, document_type)
        
        else:
            # 일반 문서는 기본 분할기 사용
            text_chunks = splitter.split_text(text)
            for i, chunk_text in enumerate(text_chunks):
                chunk_id = f"chunk_{i}_{hashlib.md5(chunk_text.encode()).hexdigest()[:8]}"
                chunks.append(Document(
                    page_content=chunk_text,
                    metadata={
                        "chunk_id": chunk_id,
                        "chunk_type": "text",
                        "chunk_index": i,
                        "document_type": document_type
                    }
                ))
        
        return chunks
    
    def _split_legal_text_by_articles(self, text: str, document_type: str) -> List[Document]:
        """법령 문서를 조문/항/호 단위로 분할"""
        chunks = []
        
        # 1. 조문(Article) 단위로 1차 분할
        article_pattern = self.legal_patterns["article"]
        article_matches = list(re.finditer(article_pattern, text))
        
        if article_matches:
            for i, match in enumerate(article_matches):
                article_number = match.group(1)
                article_title = self._extract_article_title(match.group())
                start_pos = match.start()
                
                # 다음 조문까지 또는 텍스트 끝까지
                if i + 1 < len(article_matches):
                    end_pos = article_matches[i + 1].start()
                else:
                    end_pos = len(text)
                
                article_text = text[start_pos:end_pos].strip()
                
                if article_text:
                    # 조문 내에서 항(paragraph) 분할
                    paragraph_chunks = self._split_article_by_paragraphs(
                        article_text, article_number, article_title, start_pos, document_type
                    )
                    chunks.extend(paragraph_chunks)
        
        # 조문이 없는 경우 특수 섹션으로 분할
        if not chunks:
            chunks = self._split_legal_special_sections(text, document_type)
        
        return chunks
    
    def _extract_article_title(self, article_match: str) -> str:
        """조문 제목 추출 (예: 제1조(상인-당연상인) -> 상인-당연상인)"""
        title_match = re.search(r'\(([^)]+)\)', article_match)
        return title_match.group(1) if title_match else ""
    
    def _split_article_by_paragraphs(self, article_text: str, article_number: str, article_title: str, 
                                   base_pos: int, document_type: str) -> List[Document]:
        """조문을 항 단위로 분할"""
        chunks = []
        paragraph_pattern = self.legal_patterns["paragraph"]
        paragraph_matches = list(re.finditer(paragraph_pattern, article_text))
        
        if paragraph_matches:
            for i, match in enumerate(paragraph_matches):
                para_symbol = match.group()
                start_pos = match.start()
                
                # 다음 항까지 또는 조문 끝까지
                if i + 1 < len(paragraph_matches):
                    end_pos = paragraph_matches[i + 1].start()
                else:
                    end_pos = len(article_text)
                
                para_text = article_text[start_pos:end_pos].strip()
                
                if para_text:
                    # 법령 메타데이터 추출
                    legal_metadata = self._extract_legal_metadata(
                        para_text, article_number, article_title, para_symbol, document_type
                    )
                    
                    chunks.append(Document(
                        page_content=para_text,
                        metadata=legal_metadata
                    ))
        else:
            # 항이 없는 경우 조문 전체를 하나의 청크로
            legal_metadata = self._extract_legal_metadata(
                article_text, article_number, article_title, "", document_type
            )
            
            chunks.append(Document(
                page_content=article_text,
                metadata=legal_metadata
            ))
        
        return chunks
    
    def _extract_legal_metadata(self, text: str, article_number: str, article_title: str, 
                               paragraph_symbol: str, document_type: str) -> Dict[str, Any]:
        """법령 메타데이터 추출"""
        # 키워드 추출
        keywords = self._extract_legal_keywords(text)
        
        # 특수 패턴 탐지
        special_patterns = self._detect_legal_special_patterns(text)
        
        # 참조 조문 추출
        references = self._extract_legal_references(text)
        
        metadata = {
            "chunk_id": f"제{article_number}조_{paragraph_symbol}_{hashlib.md5(text.encode()).hexdigest()[:8]}",
            "chunk_type": "legal_article",
            "document_type": document_type,
            
            # 법령 구조 정보
            "law_title": "상법",  # 추후 동적으로 추출
            "law_version": "2025.1.31",  # 추후 동적으로 추출
            "article_number": f"제{article_number}조",
            "article_title": article_title,
            "paragraph_symbol": paragraph_symbol,
            "full_title": f"제{article_number}조({article_title})" if article_title else f"제{article_number}조",
            
            # 법령 내용 분석
            "keywords": keywords,
            "special_patterns": special_patterns,
            "references": references,
            
            # 검색 최적화
            "search_priority": self._calculate_legal_search_priority(text, special_patterns),
            "content_type": self._classify_legal_content_type(text, special_patterns)
        }
        
        return metadata
    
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
    
    async def _generate_embeddings(self, chunks: List[Document], document_type: str) -> np.ndarray:
        """문서 유형별 임베딩 생성"""
        embeddings = []
        strategy = self.document_embedding_strategies[document_type]
        
        logger.info(f"임베딩 생성 시작: {len(chunks)}개 청크, 전략: {strategy['description']}")
        
        for i, chunk in enumerate(chunks):
            try:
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
    
    def _preprocess_prompt_by_document_type(self, content: str, document_type: str) -> str:
        """문서 유형별 프롬프트 전처리"""
        if document_type == DocumentType.RFP.value:
            # RFP는 요구사항 정보 강조
            return f"제안요청서 내용: {content}"
        elif document_type == DocumentType.LEGAL.value:
            # LEGAL은 법령 정보 강조
            return f"법령/규정 내용: {content}"
        elif document_type == DocumentType.TECHNICAL.value:
            # TECHNICAL은 기술 정보 강조
            return f"기술 문서 내용: {content}"
        else:
            # 일반 문서는 내용 그대로 사용
            return content
    
    async def _create_and_save_faiss_index(self, file_path: Path, chunks: List[Document], embeddings: np.ndarray):
        """FAISS 인덱스 생성 및 저장"""
        try:
            # 임베딩 차원 확인
            if embeddings.size == 0:
                logger.warning("임베딩이 비어있습니다.")
                return
            
            dimension = embeddings.shape[1]
            
            # FAISS 인덱스 생성
            index = faiss.IndexFlatL2(dimension)
            index.add(embeddings)
            
            # 인덱스 저장
            index_file = self.vector_index_dir / f"{file_path.stem}_index.faiss"
            faiss.write_index(index, str(index_file))
            
            # 청크 데이터 저장
            chunks_data = []
            for i, chunk in enumerate(chunks):
                chunks_data.append({
                    "id": i,
                    "content": chunk.page_content,
                    "metadata": chunk.metadata
                })
            
            chunks_file = self.vector_index_dir / f"{file_path.stem}_chunks.json"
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
                search_files = [file_stem]
            else:
                search_files = [f.stem for f in self.vector_index_dir.glob("*_index.faiss")]
                search_files = [f.replace("_index", "") for f in search_files]
            
            for file_stem in search_files:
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
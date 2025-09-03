import re
import json
import numpy as np
import requests
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import logging
try:
    import faiss
except ImportError:
    faiss = None

logger = logging.getLogger(__name__)

class SearchService:
    """검색 관련 기능을 담당하는 서비스"""
    
    def __init__(self, vector_index_dir: Path, ollama_base_url: str):
        self.vector_index_dir = vector_index_dir
        self.ollama_base_url = ollama_base_url
        
        # 조문번호 패턴 (법령 문서용)
        self.article_patterns = [
            r'제\s*(\d+)\s*조',
            r'조\s*(\d+)',
            r'(\d+)\s*조',
            r'Article\s*(\d+)',
            r'조문\s*(\d+)',
            r'제(\d+)조',
        ]
        
        # 요구사항 패턴
        self.requirement_patterns = [
            r'[A-Z]{3}-\d{3}',
            r'[A-Z]{2,4}-\d{2,4}',
        ]
        
        # 한글/영문 단어 추출 패턴
        self.korean_pattern = r'[가-힣]+'
        self.english_pattern = r'[a-zA-Z]+'
        
    async def search_by_article_number(self, question: str) -> List[Dict[str, Any]]:
        """조문번호 기반 검색"""
        try:
            results = []
            extracted_articles = []
            logger.info(f"질문에서 조문번호 추출 시작: '{question}'")
            
            # 조문번호 추출
            for pattern in self.article_patterns:
                matches = re.finditer(pattern, question, re.IGNORECASE)
                for match in matches:
                    full_match = match.group(0)
                    extracted_articles.append(full_match)
                    logger.info(f"추출된 조문번호: {full_match}")
            
            if not extracted_articles:
                logger.info("조문번호가 질문에서 발견되지 않음")
                return []
            
            # 법률명 추출
            law_name_patterns = [
                r'([가-힣]+법)(?=\(법률\))',
                r'([가-힣]+법)',
            ]
            
            extracted_law_name = None
            logger.info(f"법률명 추출 시도: '{question}'")
            for pattern in law_name_patterns:
                logger.info(f"패턴 시도: {pattern}")
                match = re.search(pattern, question)
                if match:
                    extracted_law_name = match.group(1)
                    logger.info(f"질문에서 법률명 추출: {extracted_law_name} (패턴: {pattern})")
                    break
            
            if not extracted_law_name:
                logger.info("질문에서 법률명을 찾을 수 없음")
            
            # 메타데이터 파일 검색
            metadata_files = self._get_metadata_files()
            
            for metadata_file in metadata_files:
                try:
                    with open(metadata_file, 'r', encoding='utf-8') as f:
                        metadata = json.load(f)
                    
                    logger.info(f"메타데이터 파일 검사: {metadata_file}")
                    chunk_count = 0
                    for chunk in metadata.get("chunks", []):
                        chunk_count += 1
                        meta = chunk.get("metadata", {})
                        chunk_law_name = meta.get("law_name", "")
                        
                        # 법률명 필터링 (개선된 매칭)
                        if extracted_law_name and chunk_law_name:
                            law_match = self._is_law_name_match(extracted_law_name, chunk_law_name, meta)
                            logger.info(f"법률명 매칭: '{extracted_law_name}' vs '{chunk_law_name}' = {law_match}")
                            if not law_match:
                                continue
                        
                        # 조문번호 매칭
                        for article_num in extracted_articles:
                            matched = False
                            for k in ["article_number", "조문번호"]:
                                meta_val = meta.get(k, "")
                                logger.info(f"조문번호 비교: '{article_num}' vs '{meta_val}' (키: {k})")
                                if article_num == meta_val:
                                    logger.info(f"조문번호 매칭 성공: {article_num} (파일: {metadata['filename']})")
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
                                    break
                            if matched:
                                break
                    
                    logger.info(f"파일 {metadata_file}에서 {chunk_count}개 청크 검사 완료")
                
                except Exception as e:
                    logger.warning(f"파일 {metadata_file} 조문번호 검색 중 오류: {str(e)}")
                    continue
            
            return self._deduplicate_results(results)[:10]
            
        except Exception as e:
            logger.error(f"조문번호 검색 오류: {str(e)}")
            return []
    
    async def search_by_requirement_id(self, question: str) -> List[Dict[str, Any]]:
        """요구사항 ID 기반 검색"""
        results = []
        
        try:
            # 요구사항 ID 추출
            requirement_ids = []
            for pattern in self.requirement_patterns:
                matches = re.findall(pattern, question)
                requirement_ids.extend(matches)
            
            if not requirement_ids:
                return results
            
            # 메타데이터 파일에서 검색
            for req_id in requirement_ids:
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
                                    "similarity_score": 1.0
                                })
                    
                    except Exception as e:
                        logger.error(f"요구사항 ID 검색 오류 {metadata_file}: {str(e)}")
                        continue
            
            logger.info(f"요구사항 ID 검색 완료: {len(results)}개 결과")
            return results
            
        except Exception as e:
            logger.error(f"요구사항 ID 검색 오류: {str(e)}")
            return []
    
    async def search_by_keywords(self, keywords: List[str]) -> List[Dict[str, Any]]:
        """키워드 기반 검색"""
        results = []
        
        try:
            for keyword in keywords:
                for metadata_file in self.vector_index_dir.glob("*_metadata.json"):
                    try:
                        with open(metadata_file, 'r', encoding='utf-8') as f:
                            metadata = json.load(f)
                        
                        for chunk in metadata.get("chunks", []):
                            content = chunk.get("content", "").lower()
                            if keyword.lower() in content:
                                keyword_count = content.count(keyword.lower())
                                
                                results.append({
                                    "filename": metadata["filename"],
                                    "chunk_id": chunk["chunk_id"],
                                    "content": chunk["content"],
                                    "metadata": chunk["metadata"],
                                    "search_type": "keyword",
                                    "matched_keyword": keyword,
                                    "keyword_count": keyword_count,
                                    "similarity_score": min(0.8, 0.1 * keyword_count)
                                })
                    
                    except Exception as e:
                        logger.error(f"키워드 검색 오류 {metadata_file}: {str(e)}")
                        continue
            
            results.sort(key=lambda x: x["similarity_score"], reverse=True)
            logger.info(f"키워드 검색 완료: {len(results)}개 결과")
            return results[:20]
            
        except Exception as e:
            logger.error(f"키워드 검색 오류: {str(e)}")
            return []
    
    async def search_by_category(self, question: str, category: str = None, legal_subtype: str = None) -> List[Dict[str, Any]]:
        """카테고리별 검색"""
        try:
            results = []
            
            # 검색 디렉토리 결정
            if category and legal_subtype:
                search_dir = self.vector_index_dir / "legal" / legal_subtype
                logger.info(f"법률 문서 세부 분류 검색: {legal_subtype}")
            elif category:
                search_dir = self.vector_index_dir / category
                logger.info(f"문서 유형별 검색: {category}")
            else:
                search_dir = self.vector_index_dir
                logger.info("전체 문서 검색")
            
            if not search_dir.exists():
                logger.warning(f"검색 디렉토리가 존재하지 않습니다: {search_dir}")
                return []
            
            # 인덱스 파일 검색
            index_files = list(search_dir.glob("*_index.faiss"))
            logger.info(f"검색할 인덱스 파일 수: {len(index_files)}")
            
            for index_file in index_files:
                file_stem = index_file.stem.replace("_index", "")
                chunks_file = search_dir / f"{file_stem}_chunks.json"
                
                if not chunks_file.exists():
                    continue
                
                try:
                    # FAISS 인덱스 로드
                    if faiss is None:
                        logger.error("FAISS가 설치되지 않았습니다. pip install faiss-cpu로 설치해주세요.")
                        continue
                    index = faiss.read_index(str(index_file))
                    
                    # 청크 데이터 로드
                    with open(chunks_file, 'r', encoding='utf-8') as f:
                        chunks_data = json.load(f)
                    
                    # 쿼리 임베딩 생성
                    query_embedding = await self._get_query_embedding(question)
                    if query_embedding is not None:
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
                                    "law_name": chunk["metadata"].get("law_name", "")
                                })
                
                except Exception as e:
                    logger.error(f"인덱스 파일 {index_file} 검색 오류: {str(e)}")
                    continue
            
            results.sort(key=lambda x: x["similarity_score"], reverse=True)
            logger.info(f"카테고리별 검색 완료: {len(results)}개 결과")
            return results[:10]
            
        except Exception as e:
            logger.error(f"카테고리별 검색 오류: {str(e)}")
            return []
    
    def extract_keywords(self, text: str) -> List[str]:
        """키워드 추출"""
        keywords = []
        
        try:
            # 한글 단어 추출
            korean_words = re.findall(self.korean_pattern, text)
            korean_keywords = [word for word in korean_words if len(word) > 1]
            
            # 영문 단어 추출
            english_words = re.findall(self.english_pattern, text)
            english_keywords = [word for word in english_words if len(word) > 2]
            
            keywords = korean_keywords + english_keywords
            keywords = list(set(keywords))
            keywords.sort(key=len, reverse=True)
            
            logger.info(f"키워드 추출: {keywords[:5]}...")
            return keywords[:10]
            
        except Exception as e:
            logger.error(f"키워드 추출 오류: {str(e)}")
            return []
    
    def combine_and_deduplicate_results(self, *result_lists: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """결과 결합 및 중복 제거"""
        all_results = []
        seen_chunks = set()
        
        try:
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
                
                if search_type == "article_metadata" and "metadata" in match_source:
                    return 5
                elif search_type == "article_content" and match_source == "content":
                    return 4
                elif search_type == "requirement_id":
                    return 3
                elif search_type == "keyword":
                    return 2
                else:
                    return 1
            
            all_results.sort(key=lambda x: (
                get_search_priority(x),
                x.get("similarity_score", 0)
            ), reverse=True)
            
            logger.info(f"결과 결합 완료: {len(all_results)}개 고유 결과")
            return all_results[:15]
            
        except Exception as e:
            logger.error(f"결과 결합 오류: {str(e)}")
            return []
    
    async def _get_query_embedding(self, question: str) -> Optional[np.ndarray]:
        """쿼리 임베딩 생성"""
        try:
            response = requests.post(
                f"{self.ollama_base_url}/api/embeddings",
                json={
                    "model": "nomic-embed-text",
                    "prompt": question
                },
                timeout=120
            )
            
            if response.status_code == 200:
                return np.array([response.json()["embedding"]], dtype=np.float32)
        except Exception as e:
            logger.error(f"쿼리 임베딩 생성 오류: {str(e)}")
        
        return None
    
    def _get_metadata_files(self) -> List[Path]:
        """메타데이터 파일 목록 반환"""
        metadata_files = []
        
        logger.info(f"메타데이터 검색 디렉토리: {self.vector_index_dir}")
        logger.info(f"디렉토리 존재여부: {self.vector_index_dir.exists()}")
        
        # 루트 폴더 검색
        root_files = list(self.vector_index_dir.glob("*_metadata.json"))
        logger.info(f"루트 폴더에서 찾은 메타데이터 파일: {len(root_files)}개")
        metadata_files.extend(root_files)
        
        # 카테고리별 폴더 검색
        for category_dir in self.vector_index_dir.iterdir():
            if category_dir.is_dir():
                category_files = list(category_dir.glob("*_metadata.json"))
                logger.info(f"{category_dir.name} 폴더에서 찾은 메타데이터 파일: {len(category_files)}개")
                metadata_files.extend(category_files)
                # 하위 폴더도 검색
                for sub_dir in category_dir.iterdir():
                    if sub_dir.is_dir():
                        sub_files = list(sub_dir.glob("*_metadata.json"))
                        logger.info(f"{category_dir.name}/{sub_dir.name} 폴더에서 찾은 메타데이터 파일: {len(sub_files)}개")
                        metadata_files.extend(sub_files)
        
        logger.info(f"총 {len(metadata_files)}개 메타데이터 파일 발견")
        return metadata_files
    
    def _deduplicate_results(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """결과 중복 제거"""
        unique_results = []
        seen_chunks = set()
        
        for result in results:
            chunk_key = f"{result['filename']}_{result['chunk_id']}"
            if chunk_key not in seen_chunks:
                unique_results.append(result)
                seen_chunks.add(chunk_key)
        
        # 메타데이터 매칭 우선 정렬
        unique_results.sort(key=lambda x: (
            x.get("match_source", "").startswith("metadata"),
            x.get("similarity_score", 0)
        ), reverse=True)
        
        return unique_results
    
    def _is_law_name_match(self, extracted_law: str, chunk_law: str, chunk_metadata: dict = None) -> bool:
        """법률명 매칭 개선 (메타데이터 기반 상법/민법 구분)"""
        try:
            # 정확히 일치
            if extracted_law == chunk_law:
                return True
            
            # 메타데이터 기반 상법/민법 구분
            if chunk_metadata:
                article_title = chunk_metadata.get("article_title", "")
                chapter = chunk_metadata.get("chapter", "")
                content = chunk_metadata.get("text", "")
                
                # 상법 특징 키워드
                commercial_keywords = ["전환사채", "주식", "회사", "상행위", "운송", "보험", "상업등기", "무한회사", "주식회사"]
                # 민법 특징 키워드  
                civil_keywords = ["권리능력", "행위능력", "법인", "물권", "채권", "친족", "상속", "배서", "어음", "수표"]
                
                if extracted_law == "상법":
                    # 상법 조문의 특징 확인
                    if any(keyword in article_title or keyword in content for keyword in commercial_keywords):
                        return chunk_law in ["기타법률", "상법", "commercial_code", "Commercial Code"]
                    # 민법 키워드가 있으면 매칭하지 않음
                    elif any(keyword in article_title or keyword in content for keyword in civil_keywords):
                        return False
                
                elif extracted_law == "민법":
                    # 민법 조문의 특징 확인
                    if any(keyword in article_title or keyword in content for keyword in civil_keywords):
                        return chunk_law in ["기타법률", "민법", "civil_code", "Civil Code"]
                    # 상법 키워드가 있으면 매칭하지 않음
                    elif any(keyword in article_title or keyword in content for keyword in commercial_keywords):
                        return False
            
            # 기존 법률명 매칭 로직
            if extracted_law == "민법":
                civil_law_variants = ["기타법률", "민법", "civil_code", "Civil Code"]
                return chunk_law in civil_law_variants
            
            if extracted_law == "상법":
                commercial_variants = ["기타법률", "상법", "commercial_code", "Commercial Code"]
                return chunk_law in commercial_variants
            
            if extracted_law == "형법":
                criminal_variants = ["기타법률", "형법", "criminal_code", "Criminal Code"]
                return chunk_law in criminal_variants
            
            # 부분 매칭
            if extracted_law in chunk_law or chunk_law in extracted_law:
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"법률명 매칭 오류: {str(e)}")
            return True  # 오류 시 매칭 허용
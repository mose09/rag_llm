import time
import json
import hashlib
import asyncio
from typing import Any, Dict, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class CacheManager:
    """캐싱 관리자"""
    
    def __init__(self, cache_dir: Path, default_ttl: int = 3600):
        self.cache_dir = cache_dir
        self.default_ttl = default_ttl
        self.cache_dir.mkdir(exist_ok=True)
        
        # 메모리 캐시
        self.memory_cache: Dict[str, Dict[str, Any]] = {}
        
        # 캐시 통계
        self.stats = {
            "hits": 0,
            "misses": 0,
            "memory_hits": 0,
            "disk_hits": 0
        }
    
    def get(self, key: str) -> Optional[Any]:
        """캐시 데이터 조회"""
        try:
            # 메모리 캐시 확인
            if key in self.memory_cache:
                cache_entry = self.memory_cache[key]
                if self._is_valid(cache_entry):
                    self.stats["hits"] += 1
                    self.stats["memory_hits"] += 1
                    logger.debug(f"메모리 캐시 히트: {key}")
                    return cache_entry["data"]
                else:
                    # 만료된 캐시 제거
                    del self.memory_cache[key]
            
            # 디스크 캐시 확인
            cache_file = self._get_cache_file(key)
            if cache_file.exists():
                with open(cache_file, 'r', encoding='utf-8') as f:
                    cache_entry = json.load(f)
                
                if self._is_valid(cache_entry):
                    # 메모리 캐시에도 저장
                    self.memory_cache[key] = cache_entry
                    self.stats["hits"] += 1
                    self.stats["disk_hits"] += 1
                    logger.debug(f"디스크 캐시 히트: {key}")
                    return cache_entry["data"]
                else:
                    # 만료된 파일 제거
                    cache_file.unlink()
            
            self.stats["misses"] += 1
            logger.debug(f"캐시 미스: {key}")
            return None
            
        except Exception as e:
            logger.error(f"캐시 조회 오류: {str(e)}")
            self.stats["misses"] += 1
            return None
    
    def set(self, key: str, data: Any, ttl: Optional[int] = None) -> bool:
        """캐시 데이터 저장"""
        try:
            ttl = ttl or self.default_ttl
            expires_at = time.time() + ttl
            
            cache_entry = {
                "data": data,
                "expires_at": expires_at,
                "created_at": time.time()
            }
            
            # 메모리 캐시에 저장
            self.memory_cache[key] = cache_entry
            
            # 디스크 캐시에 저장
            cache_file = self._get_cache_file(key)
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache_entry, f, ensure_ascii=False, indent=2)
            
            logger.debug(f"캐시 저장 완료: {key} (TTL: {ttl}초)")
            return True
            
        except Exception as e:
            logger.error(f"캐시 저장 오류: {str(e)}")
            return False
    
    def delete(self, key: str) -> bool:
        """캐시 데이터 삭제"""
        try:
            # 메모리 캐시에서 제거
            if key in self.memory_cache:
                del self.memory_cache[key]
            
            # 디스크 캐시에서 제거
            cache_file = self._get_cache_file(key)
            if cache_file.exists():
                cache_file.unlink()
            
            logger.debug(f"캐시 삭제 완료: {key}")
            return True
            
        except Exception as e:
            logger.error(f"캐시 삭제 오류: {str(e)}")
            return False
    
    def clear(self) -> bool:
        """모든 캐시 삭제"""
        try:
            # 메모리 캐시 클리어
            self.memory_cache.clear()
            
            # 디스크 캐시 클리어
            for cache_file in self.cache_dir.glob("*.json"):
                cache_file.unlink()
            
            # 통계 초기화
            self.stats = {
                "hits": 0,
                "misses": 0,
                "memory_hits": 0,
                "disk_hits": 0
            }
            
            logger.info("모든 캐시 삭제 완료")
            return True
            
        except Exception as e:
            logger.error(f"캐시 클리어 오류: {str(e)}")
            return False
    
    def cleanup_expired(self) -> int:
        """만료된 캐시 정리"""
        cleaned_count = 0
        current_time = time.time()
        
        try:
            # 메모리 캐시 정리
            expired_keys = []
            for key, cache_entry in self.memory_cache.items():
                if not self._is_valid(cache_entry, current_time):
                    expired_keys.append(key)
            
            for key in expired_keys:
                del self.memory_cache[key]
                cleaned_count += 1
            
            # 디스크 캐시 정리
            for cache_file in self.cache_dir.glob("*.json"):
                try:
                    with open(cache_file, 'r', encoding='utf-8') as f:
                        cache_entry = json.load(f)
                    
                    if not self._is_valid(cache_entry, current_time):
                        cache_file.unlink()
                        cleaned_count += 1
                
                except Exception as e:
                    logger.warning(f"캐시 파일 정리 중 오류 {cache_file}: {str(e)}")
                    # 손상된 파일 제거
                    cache_file.unlink()
                    cleaned_count += 1
            
            if cleaned_count > 0:
                logger.info(f"만료된 캐시 {cleaned_count}개 정리 완료")
            
            return cleaned_count
            
        except Exception as e:
            logger.error(f"캐시 정리 오류: {str(e)}")
            return cleaned_count
    
    def get_stats(self) -> Dict[str, Any]:
        """캐시 통계 반환"""
        total_requests = self.stats["hits"] + self.stats["misses"]
        hit_rate = (self.stats["hits"] / total_requests * 100) if total_requests > 0 else 0
        
        return {
            **self.stats,
            "total_requests": total_requests,
            "hit_rate": round(hit_rate, 2),
            "memory_cache_size": len(self.memory_cache),
            "disk_cache_files": len(list(self.cache_dir.glob("*.json")))
        }
    
    def _get_cache_key(self, data: str) -> str:
        """캐시 키 생성"""
        return hashlib.md5(data.encode('utf-8')).hexdigest()
    
    def _get_cache_file(self, key: str) -> Path:
        """캐시 파일 경로 반환"""
        safe_key = self._get_cache_key(key)
        return self.cache_dir / f"{safe_key}.json"
    
    def _is_valid(self, cache_entry: Dict[str, Any], current_time: Optional[float] = None) -> bool:
        """캐시 엔트리 유효성 확인"""
        current_time = current_time or time.time()
        return cache_entry.get("expires_at", 0) > current_time


# 전역 캐시 매니저 인스턴스
_cache_manager: Optional[CacheManager] = None

def get_cache_manager(cache_dir: Path = None, default_ttl: int = 3600) -> CacheManager:
    """캐시 매니저 싱글톤 인스턴스 반환"""
    global _cache_manager
    
    if _cache_manager is None:
        if cache_dir is None:
            cache_dir = Path("./cache")
        _cache_manager = CacheManager(cache_dir, default_ttl)
    
    return _cache_manager

def cache_result(key: str, ttl: Optional[int] = None):
    """함수 결과 캐싱 데코레이터"""
    def decorator(func):
        async def async_wrapper(*args, **kwargs):
            try:
                cache_manager = get_cache_manager()
                
                # 캐시 키 생성
                cache_key = f"{func.__name__}:{key}:{hash(str(args) + str(kwargs))}"
                
                # 캐시에서 조회
                cached_result = cache_manager.get(cache_key)
                if cached_result is not None:
                    return cached_result
                
                # 함수 실행 및 결과 캐싱
                result = await func(*args, **kwargs)
                cache_manager.set(cache_key, result, ttl)
                return result
            except Exception as e:
                logger.warning(f"캐시 처리 중 오류, 원본 함수 실행: {str(e)}")
                return await func(*args, **kwargs)
        
        def sync_wrapper(*args, **kwargs):
            try:
                cache_manager = get_cache_manager()
                
                # 캐시 키 생성
                cache_key = f"{func.__name__}:{key}:{hash(str(args) + str(kwargs))}"
                
                # 캐시에서 조회
                cached_result = cache_manager.get(cache_key)
                if cached_result is not None:
                    return cached_result
                
                # 함수 실행 및 결과 캐싱
                result = func(*args, **kwargs)
                cache_manager.set(cache_key, result, ttl)
                return result
            except Exception as e:
                logger.warning(f"캐시 처리 중 오류, 원본 함수 실행: {str(e)}")
                return func(*args, **kwargs)
        
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper
    
    return decorator
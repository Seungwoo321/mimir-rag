# 같은 연구 자료를 두 작업에서 찾기

```sh
python scripts/check.py --tests tests/test_end_to_end.py::test_shared_retrieval tests/test_main.py tests/test_empty_library.py tests/test_vector_store.py
```

1. 첫 작업 폴더에서 MIMIR_DB_PATH에 전용 절대 경로를 지정한다. init의 database가 그 경로와 일치해야 한다. 합성 research.md를 상대 경로로 ingest하고 retrieve --json -- 으로 feedback을 찾는다. 종료 0과 awaiting_proposal은 근거를 찾았다는 뜻이다.
2. 별도 작업 폴더에서 잘못된 환경값을 두고 같은 경로를 --db로 지정한다. doctor에서 대상을 확인하고 list에서 첫 문서 ID와 권한을 다시 읽는다. retrieve 결과의 출처와 원문 URI가 일치하고 각 문자 범위가 파일 본문과 같아야 한다. DB는 한 개이고 두 번째 폴더는 비어 있어야 한다.
3. --db를 빼면 잘못된 환경 경로에서 종료 2가 나와야 한다. 미선택, 상대 경로, 잘못된 우선 옵션도 중단한다. 빈 자료는 종료 3과 insufficient_evidence, 임베딩 대역 실패는 종료 3과 embedding_provider_failure를 확인한다. 합성 요청은 0건이다. 손상, 타 DB, 권한과 링크 거절 뒤 원본을 다시 비교한다.

[저장 계약](../schema.md)과 [설정](../../src/mimir_rag/config.py)을 참조한다. 실제 캐시를 쓰는 경우에는 로컬 터미널에서만 MIMIR_EMBEDDING_LOCAL_FILES_ONLY=true로 실행한다. 캐시가 없으면 멈춘다.

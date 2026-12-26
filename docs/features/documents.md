# 권한 있는 문헌 관리

```sh
python scripts/check.py --tests tests/test_end_to_end.py tests/test_ingestor.py tests/test_extraction_identity.py tests/test_ingestion_review.py
```

합성 원고를 /ingest로 등록하고 list에서 제목과 저자, 문서 ID를 읽는다. 같은 경로에 ingest를 반복하면 unchanged이며 임베딩 횟수는 늘지 않는다. graph --document-id로 두 개념의 공동 출현을 확인한다. 인과관계로 해석하지 않는다.

원고 수정 후에는 같은 ID에 새 세대와 인용 ID가 나타난다. 임베딩 실패나 취소 후에는 이전 세대가 검색되어야 한다. delete 후 list와 graph는 비고 /ask는 종료 3이다. PDF와 UTF-8 원문 좌표, 디코더 교체는 [출처 식별 설계](../decisions/0001-extracted-source-identity.md)를 따른다. 호스트의 ingest 진입은 [호스트](hosts.md)에서 별도로 확인한다.

# 답변과 독립 검토

```sh
python scripts/check.py --tests tests/test_end_to_end.py tests/test_evidence_session.py tests/test_generator_review.py tests/test_claude_code.py tests/test_providers.py
```

/ask와 ask --json -- 에 합성 질문을 전달한다. 모의 API에 제안과 독립 검토 두 요청이 도착하고 수락된 답변의 링크가 파일의 줄과 문자 범위를 가리켜야 한다. 무관한 질문은 추가 전송 없이 종료 3이다. 가짜 Claude 실행 파일에서는 표준 입력, 도구 차단과 환경 격리를 확인한다.

수동 경로는 retrieve 또는 MIMIR_SYNTHESIS_PROVIDER=agent인 ask로 시작한다. [제안과 검토 형식](../../README.md#answers-and-citations)에 따라 별도 작성한 비공개 JSON을 review-context와 verify에 전달한다. 세션 테스트는 이 단계의 엔진을 직접 호출한다. 해시, 인용, 검토 판정 또는 현재 자료가 달라지면 답변을 내보내지 않아야 한다. CLI 전체 수동 왕복, 실제 모델의 의미 판단과 독립성은 이 검사로 입증되지 않는다.

# 플러그인과 단독 스킬

```sh
python scripts/check.py --tests tests/test_package.py tests/test_runtime_review.py
python scripts/check.py --hosts
```

임시 --target에 설치한 스킬 본문을 원본과 대조한다. 두 번째 설치는 그대로 두고 사용자가 바꾼 내용이나 심볼릭 링크는 종료 2로 보호한다. 두 호스트의 로컬 마켓플레이스 경로, 버전, 명령 인수와 Claude 배포 파일의 엄격 검사를 확인한다.

실제 설치 검증에는 별도 승인된 일회용 호스트 프로필과 런타임이 필요하다. [설치 안내](../../README.md#claude-code-plugin)에 따라 각 목록에 mimir-rag가 하나인지 확인한다. 새 전용 DB를 init한 뒤 같은 MIMIR_DB_PATH로 Claude의 /mimir-rag:ingest 또는 Codex의 $mimir-rag:mimir-rag에 합성 문서를 지정한다. 터미널 list에서 ID를 다시 확인한다. 외부 합성 권한이 있을 때만 /mimir-rag:ask 또는 해당 Codex 스킬로 질문하고 원문과 인용을 비교한다. 단독 설치는 별도 프로필의 $mimir-rag로 반복한다. 일회용 프로필과 자료만 폐기한다. 선언 검증은 설치나 모델 호출의 증거가 아니다.

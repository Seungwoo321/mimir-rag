# Mimir RAG

권한 있는 문헌을 읽는 사람이 인터넷을 다시 검색하지 않고 근거를 찾아 원문까지 검산한다. 서로 다른 작업에서 같은 개인 라이브러리를 명시적으로 선택할 수 있다. [설계](docs/architecture.md)와 [저장 계약](docs/schema.md)이 구현 기준이다.

1. 자료를 다룰 권한과 사용자의 선택이 먼저다. 다른 DB, 다른 모델이나 웹 검색으로 실패를 감추지 않는다. 공통 연구 자료에 계좌, 개인 거래 내역이나 복기 기록을 넣지 않는다.
2. 답변보다 추적 가능한 근거가 우선이다. 문헌의 이론, 실제 시장 데이터 검증, 개인 성과를 구분한다. 원문 위치와 인용을 검산하고 근거가 모자라면 보류한다.
3. 두 호스트는 같은 CLI를 사용한다. 저장과 검색은 로컬 엔진, 전송 동의와 자료 선택은 사용자, 답변과 독립 검토는 허용된 합성 경로가 맡는다. 호스트도 전송 경계다. 설치 편의 때문에 권한이나 검증을 완화하지 않는다.

Python 개발을 시작하거나 재개할 때, 장기 중단으로 자원을 정리할 때는 [개발 환경 관리](.agents/skills/manage-dev-environment/SKILL.md)를 따른다.

[기능 검증 지도](docs/feature-map.md)에서 해당 입구를 찾고 [개발과 릴리스](docs/release.md)에 따라 검증과 독립 리뷰가 끝난 작업은 해당 릴리스 브랜치에 즉시 PR로 병합한다. 요구 변경이나 반복 실패로 환경이 어긋나면 [improve-environment](.agents/skills/improve-environment/SKILL.md)로 근거를 확인하고 원인을 고친다.
이슈는 [버그](.github/ISSUE_TEMPLATE/bug.md) 또는 [개선](.github/ISSUE_TEMPLATE/improvement.md), 변경은 [PR 양식](.github/pull_request_template.md)을 사용한다. CLI와 API에도 작성한 본문만 보낸다. 원문, 로컬 경로, 자격 증명, 세션은 공유하지 않는다.

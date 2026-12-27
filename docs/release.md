# 개발과 릴리스

## 작업 시작과 통합

1. `git status -sb`, `git worktree list`, `git branch -avv`로 기존 작업을 확인한다. 원격 대상과 계정을 확인한 뒤 최신 정식 브랜치 `main`, 공개 태그, 진행 중인 PR과 자동 배포 조건을 대조한다. 호환성과 범위에 맞춰 다음 버전을 정한다.
2. 통합 대상은 `release/vX.Y.Z`다. 진행 중인 해당 릴리스를 재사용하고 없으면 확인한 정식 브랜치에서 만든다. 작업 단위마다 이 릴리스에서 별도 브랜치와 워크트리를 만든다. 예를 들어 `git worktree add -b feat/library .local/tmp/library origin/release/v0.3.0`을 사용한다.
3. 변경 단위로 커밋하고 아래 검사와 기능 지도에서 영향을 받은 경로를 확인한다. 독립 리뷰 지적을 해결하고 최종 커밋을 검증한다. 기준이나 내용이 바뀌면 영향받은 검사를 다시 실행한다.
4. 통과한 작업은 즉시 푸시하고 [PR 양식](../.github/pull_request_template.md)에 따라 기준 릴리스로 PR을 연다. 필수 검사가 통과하면 추가 확인 없이 `gh pr merge --merge --match-head-commit <검증한-SHA>`로 바로 병합한다. 릴리스에 직접 커밋하거나 강제 푸시하지 않는다. 보호 규칙을 우회하지 않는다.
5. 병합 상태와 통합 트리를 대조한 뒤 작업 브랜치 끝이 그대로이고 워크트리가 깨끗한 경우에만 해당 작업의 워크트리와 브랜치를 정리한다. 진행 중인 릴리스는 유지한다.

## 개발 환경과 검사

개발 기준은 [.python-version](../.python-version)의 Python 3.15.3, FTS5를 지원하는 SQLite와 uv(검증 버전 0.14.0)다. 공개 런타임은 Python 3.11 이상을 지원한다. NumPy 2.5는 Python 3.12 이상을 요구하므로 3.11에서는 잠금 파일의 2.4 계열을 사용한다.

Git 루트에서 변경과 stash를 확인하고 [개발 환경 관리](../.agents/skills/manage-dev-environment/SKILL.md)에 따라 이 워크트리 전용 .venv를 준비한다. 기존 환경이 다른 Python 버전이거나 링크면 아래 명령을 실행하지 않는다. 지정 버전의 Python을 먼저 준비한다. 빌드 백엔드도 dev 잠금에 포함된다.

```sh
UV_PROJECT_ENVIRONMENT=.venv uv sync --python "$(cat .python-version)" --locked --extra dev --inexact --offline --no-python-downloads &&
.venv/bin/python -I -c 'import platform, pathlib, sys; assert platform.python_version() == pathlib.Path(".python-version").read_text().strip() and pathlib.Path(sys.prefix) == pathlib.Path(".venv").resolve()' &&
.venv/bin/python scripts/run.py --version
```

캐시가 부족하면 멈춘다. 패키지 다운로드가 허용된 경우에만 `--offline`을 빼고 실행한다. 잠금 불일치는 별도로 해결한다.

- 기본 검사는 `.venv/bin/python scripts/check.py`로 실행한다. Python 주석과 독립 문자열, Ruff, 엄격한 mypy, 패키지 계약, 전체 합성 테스트, sdist와 그 소스로 만든 wheel을 검사한다.
- 배포 전에는 위 명령에 `--hosts`를 붙인다. Claude CLI로 새 sdist의 marketplace, plugin, commands, skills를 각각 엄격 모드로 검증한다. Git 루트의 CLAUDE.md는 기여자용이다. 루트 매니페스트를 직접 검사하면 이 파일이 설치 시 로드되지 않는다는 경고가 발생한다. 배포 기능은 commands와 skills에 둔다. Codex marketplace와 플러그인 선언도 같은 버전과 로컬 소스를 가리켜야 한다.

[기능 검증 지도](feature-map.md)로 바뀐 사용 경로부터 실행하고 독립 리뷰 지적을 해결한 뒤 최종 검사를 한다. 소스의 설명 주석이나 docstring 대신 이름과 구조로 의도를 드러내고 설계 근거는 architecture 또는 schema에 둔다. Python 토큰과 AST로 Git의 추적 파일과 무시되지 않은 새 파일을 판독한다. 런타임 프롬프트와 SQL은 데이터다.

프로젝트 스킬이 바뀌면 심볼릭 링크를 보존한 깨끗한 체크아웃에서 사용자 스킬과 플러그인이 없는 별도 홈으로 확인한다. Codex app-server의 skills/list에서 해당 루트에 활성 repo 항목 하나가 같은 SKILL.md로 해석되어야 한다. Claude Code SDK 초기화 commands에는 source가 project인 항목 하나가 있어야 한다. 모델에 프롬프트를 보낼 필요가 없다.

## 공개 전

`main` 승격, 태그, 릴리스 게시와 배포는 별도 승인이 필요하다. 승격 전 통합 후보의 전체 기능과 패키지를 확인하고 승격 후 검증된 트리와 일치하는 커밋에만 새 태그를 붙인다. 공개 태그는 이동하지 않는다. 긴급 수정은 해당 공개 태그에서 시작해 지원 중인 릴리스에도 반영한다.

승인된 버전만 pyproject, 런타임, 두 plugin.json과 Claude marketplace에 함께 반영한다. [변경 기록](../CHANGELOG.md)에 사용자에게 달라진 동작, 필요한 조치, 호환성과 한계를 기록한다. 릴리스 노트에는 제품명과 버전, 사용자가 체감하는 변화와 필요한 조치를 적고 개인 경로와 내부 기록은 제외한다. 배포 경로는 README의 두 Git 마켓플레이스와 Python 런타임, 선택형 단독 스킬이다. 스킬 설치만으로 CLI가 제공되지 않는다. 설치와 실제 외부 합성은 별도 승인 범위다. 문제가 생기면 배포를 멈추고 마지막 호환 버전과 라이브러리 경로를 확인한다. DB를 덮어쓰거나 자동 복원하지 않는다.

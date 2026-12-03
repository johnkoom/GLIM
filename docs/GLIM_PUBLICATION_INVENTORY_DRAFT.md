# GLIM 공개 인벤토리 초안

생성일: 2026-12-04 (Asia/Seoul)

## 판정

`D:\글림파일들`은 GitHub에 바로 올릴 수 있는 단일 소스 저장소가 아니다. 전체 약 40.93 GiB, 294,109개 파일이 있고, 여기에는 2.45 GiB의 `.git`, Python 런타임·가상환경 약 10 GiB, Node 의존성, 실험 캐시·중간 산출물, 체크포인트, 제3자 자료, 특허 문서가 섞여 있다. 일부 GLIM4 디렉터리는 읽기 권한이 없어 전체 열거가 완전하지 않다.

## 측정값

| 항목 | 확인 결과 |
|---|---:|
| 파일 수 | 294,109 |
| 합계 크기 | 43,948,884,349 bytes (약 40.93 GiB) |
| 100 MB 초과 파일 | 65 |
| Git 추적 파일 | 1,980 |
| Git 추적 제외 미추적 파일 | 113,432 |
| `.git` 디렉터리 | 약 2.45 GiB |
| `.python312` | 약 5.42 GiB |
| `.venv_glim` | 약 4.90 GiB |
| `.codex_tmp` | 약 4.32 GiB |
| `.glim_runtime_gpu` | 약 1.10 GiB |

파일 수에는 Git 개체와 설치 라이브러리 등이 포함된다. 일부 접근 거부 경로는 집계되지 않았다.

## 자료 분류와 처리

| 범주 | 예시 | 패키지 처리 |
|---|---|---|
| 교육 자료 | `GLIM_HANGUL_EDUCATION/` | 문서·웹 원본·참조 이미지 포함 후보 |
| 연구 코드 | `GLIM*.py`, 실험별 코드 | 소스 중심으로 포함 후보. 실행 전 환경 의존성 문서화 필요 |
| 연구 판단·역사 | `GLIM_연구결산_2026-10-23.md`, `_glim*/REPORT.md`, `CLOSURE.json`, 판정·계약 문서 | 연대표와 보고서 인덱스로 구성 |
| 특허·발명 | `*_발명*.md`, `_glim_patent_review.docx`, `_codex_patent_session/` | 민감도와 권리 상태가 다양함. 원문은 별도 표시 후 사용자가 전부 공개하라고 명시한 범위에서 보존 후보 |
| 모델 체크포인트 | `*.pt`, `*.pth`, `.safetensors` | Git LFS나 별도 아카이브 필요. 일반 Git 커밋에 직접 넣지 않음 |
| 대규모 실험 배열 | `*.npy`, `*.npz`, `*.bin`, `*.mat` | Git LFS 또는 별도 아카이브 필요 |
| 제3자 자료 | `한국어 데이터/`, `external_eval/`, `_codex_patent_session/prior_art/` | 라이선스·배포 조건을 파일별로 기록 |
| 환경·도구 | `.codex/`, `.claude/`, `.cursor/`, `.python312/`, `.venv*`, `node_modules/`, `w64devkit/` | 재현에 필요한 설정만 선별. 비밀값 검사를 거치지 않은 설정은 업로드 금지 |
| 로그·캐시·임시 | `*.log`, `__pycache__/`, `.codex_tmp/`, `tmp/` | 재현 증거로 선정된 것만 보존. 나머지는 공개 저장소에서 제외하고 목록화 |

## 공개 저장소 구성안

새 저장소 `JOHNKOOM/GLIM`을 만들고 다음 구조로 첫 공개 스냅샷을 구성한다.

```text
README.md
LICENSE (선택할 때까지 미지정)
docs/
  research-history.md
  publication-inventory.md
  patent-and-invention-index.md
education/GLIM_HANGUL_EDUCATION/
research/              # 출처와 라이선스가 확인된 코드·문서
archive-manifest.csv   # 원본 전체 파일 경로·크기·분류·상태
```

첫 커밋은 현재 저장소의 `.git` 이력을 복사하지 않는 새 이력으로 만든다. 특허 원문·외부 데이터·인증 설정의 공개 가능성은 각 항목의 권리와 보유 상태를 기록한 뒤 결정한다. 원본 이력에는 사용자 선택 전에 이미 커밋된 자료가 있을 수 있으므로 공개 스냅샷에 과거 `.git`을 그대로 연결하지 않는다.

## 업로드 경로와 막힌 지점

- 인증된 GitHub 계정: `johnkoom` (사용자가 준 프로필과 일치)
- 확인된 저장소: `johnkoom/gpt-memory-server` (비어 있음, private), `johnkoom/johnkoom.github.io` (public)
- 이 둘은 GLIM 저장소로 선택되지 않았다.
- 현재 GitHub 연결 도구는 파일·Git 객체 쓰기를 제공하지만 새 저장소 생성 기능은 노출하지 않는다.
- 로컬 `gh` CLI도 설치되어 있지 않다.
- 따라서 새 저장소 생성과 실제 push는 아직 되지 않았다.

## 다음에 필요한 실행 방법

새 공개 저장소를 `JOHNKOOM/GLIM` 이름으로 생성한 뒤 Git remote를 연결하고, LFS·라이선스·파일별 공개 매니페스트를 확인해 업로드한다. 이 인벤토리는 새 저장소의 전체 파일이 업로드 완료됐다는 뜻이 아니다.

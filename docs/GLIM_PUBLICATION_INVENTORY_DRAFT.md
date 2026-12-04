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
| 모델 체크포인트 | `*.pt`, `*.pth`, `.safetensors` | 6,407개 추가 연구 파일과 함께 공개 Release 아카이브에 포함 |
| 대규모 실험 배열 | `*.npy`, `*.npz`, `*.bin`, `*.mat` | 12개 Release 조각으로 분할하고 SHA-256 검증 |
| 제3자 자료 | `한국어 데이터/`, `external_eval/`, `_codex_patent_session/prior_art/` | 라이선스·배포 조건을 파일별로 기록 |
| 환경·도구 | `.codex/`, `.claude/`, `.cursor/`, `.python312/`, `.venv*`, `node_modules/`, `w64devkit/` | 재현에 필요한 설정만 선별. 비밀값 검사를 거치지 않은 설정은 업로드 금지 |
| 로그·캐시·임시 | `*.log`, `__pycache__/`, `.codex_tmp/`, `tmp/` | 재현 증거로 선정된 것만 보존. 나머지는 공개 저장소에서 제외하고 목록화 |

## 실제 공개 저장소

2026-12-04에 `johnkoom/GLIM`을 만들고 공개로 전환했다. 저장소 설명과 주제 태그는 한국어·한글 언어모델 연구 검색을 돕도록 설정했다. 첫 스냅샷은 기존 로컬 `.git` 이력을 복사하지 않은 새 Git 이력이다.

```text
README.md
UPLOAD_SCOPE.md
docs/
  GLIM_RESEARCH_HISTORY_DRAFT.md
  GLIM_PUBLICATION_INVENTORY_DRAFT.md
  GLIM_PUBLICATION_FILE_MANIFEST.csv.gz
  GLIM_PATENT_INVENTION_INDEX.csv
  GLIM_UNREADABLE_PATHS.md
GLIM_HANGUL_EDUCATION/
실험 코드·보고서·판정 문서·특허 검토 문서
```

Git 스냅샷에는 13,639개 파일, 총 1,353,932,059 bytes의 소스와 문서를 넣었다. 별도 공개 Release에는 추가 연구 파일 6,407개, 총 21,294,676,328 bytes를 12개 tar 조각으로 올리고 각 조각의 크기와 SHA-256을 확인했다. 전체 로컬 폴더 40.93 GiB에는 런타임·캐시·제3자 평가 자료·별도 Binance 봇이 포함되며, 17개 GLIM4 경로는 읽기 권한이 없어 열거할 수 없었다. 전체 경계는 저장소의 `UPLOAD_SCOPE.md`와 압축 전체 파일 매니페스트에서 확인한다.

## 업로드 경로와 막힌 지점

- 인증된 GitHub 계정: `johnkoom` (사용자가 준 프로필과 일치)
- `https://github.com/johnkoom/GLIM`은 공개 상태다. README, 연구 역사, 인벤토리, 특허 인덱스, 전체 경로 매니페스트, Release 복원 안내를 원격에 올렸다.
- 공개 Release `research-archive-2026-12-04-v2`에 12개 아카이브 조각과 체크섬 파일이 있다. 모든 조각의 바이트 크기와 SHA-256은 API 응답과 로컬 체크섬 목록을 대조해 확인했다.
- 제3자 데이터는 재배포 조건을 확인하지 못해 제외했다. 읽기 제한 17개 폴더도 제외 목록에 기록했다.

## 다음에 필요한 실행 방법

Release를 내려받아 복원하려면 `docs/RELEASE_ARCHIVE.md`의 절차를 따른다. 원본 전체 폴더의 환경·캐시·제3자 자료·접근 제한 경로는 공개본과 구분해 `UPLOAD_SCOPE.md`에 기록했다.

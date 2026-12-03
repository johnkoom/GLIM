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

첫 스냅샷에는 13,639개 파일, 총 1,353,932,059 bytes의 소스와 문서를 넣었다. 전체 40.93 GiB의 원본은 아직 업로드하지 않았다. 25 MiB 이상 파일, 모델·배열·체크포인트, 런타임, 캐시, 제3자 평가 데이터 폴더, 별도 Binance 봇, 비밀 문자열 정규식에 걸린 HTML 원문, 접근 제한 폴더는 첫 스냅샷에서 제외했다. 목록은 공개 저장소의 `UPLOAD_SCOPE.md`와 압축 전체 파일 매니페스트를 확인한다.

## 업로드 경로와 막힌 지점

- 인증된 GitHub 계정: `johnkoom` (사용자가 준 프로필과 일치)
- `https://github.com/johnkoom/GLIM`은 공개 상태이며 `main` 브랜치의 README와 압축 매니페스트를 원격에서 확인했다.
- 전체 파일을 아직 전송하지 않았다. 19.4 GB의 이진 실험자료만으로도 일반 Git 및 기본 LFS 한도를 넘을 수 있고, 추가 저장 비용은 승인 없이 발생시키지 않았다.

## 다음에 필요한 실행 방법

남은 원본을 모두 올리려면 GitHub LFS 유료 저장 공간 또는 별도 아카이브 저장소가 필요하다. 제3자 데이터 재배포 조건과 접근 제한 폴더도 먼저 해결해야 한다. 이 인벤토리는 전체 파일이 업로드 완료됐다는 뜻이 아니다.

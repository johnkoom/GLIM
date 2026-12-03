# Coverage 실행 설정 정정

첫 coverage 시도는 2.100539초에 MEMORY_LIMIT(542,769,152 bytes)으로 중단됐다. NumPy를 core/audit보다 먼저 import하여 그 모듈의 thread1 환경 설정이 NumPy 초기화 뒤에 적용되는 순서 오류를 확인했다. 양쪽 coverage 스크립트의 NumPy import 전에 OPENBLAS/OMP/MKL thread1 설정만 옮겼다. 이 오류가 실제 메모리 초과의 원인인지는 정정 후 실행 결과와 구분한다.

원래 시도 코드와 잠금은 *_attempt1으로 보존했고 WATCH_03은 그대로다. 원래 모델/결과/분할/후보/문턱/계수/입력의 해시는 바꾸지 않았다. 첫 실패시간은 총120초와 coverage main20초에 포함한다. 남은 main 한도17초, 독립 검산20초;512MiB 유지.

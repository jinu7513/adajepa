# Paper B 추가 실험

2026-12-25T14:26:36-05:00 · PID 801578 · queue_ended

기존 GPU 0 큐 complete 57 · reused 7

추가 작업 verified 28

학습 4회, 단기 재현 2회, OFF 18셀 중 기존 6셀 재사용. 추가 예상 약 96시간, 여유 공간 15 GiB 이상 유지.

첫 배치는 diag/000000.json의 실제 업데이트 확인 후 표시합니다.

|작업|종류|seed|ID|상태|첫 배치|로그 또는 결과|
|---|---|---|---|---|---|---|
|C7-SG|fit|0|a5886d522055|verified|d5924782c003|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/C7-SG_fit_0.1.priority17.log|
|C7-SG|offline|0|3ec1667c4bfa|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/C7-SG_offline_0.1.priority17.log|
|C7-ref|fit|0|864081f021a6|verified|d5924782c003|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/C7-ref_fit_0.1.priority17.log|
|S7-SG|fit|0|7252faae140d|verified|b7980b040b09|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/S7-SG_fit_0.1.priority17.log|
|S7-SG|offline|0|f5c17895ae4f|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/S7-SG_offline_0.1.priority17.log|
|S7-ref|fit|0|52840302fb23|verified|b7980b040b09|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/S7-ref_fit_0.1.priority17.log|
|P23|fit|0|db0671633e53|verified|87ccb3a3304b|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/P23_fit_0.1.priority17.log|
|P23|offline|0|b362620f2a6c|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/P23_offline_0.1.priority17.log|
|Cycle|fit|0|998f95c9129b|verified|838e96a8cf93|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/Cycle_fit_0.1.priority17.log|
|Cycle|offline|0|589d8fcaf63e|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/Cycle_offline_0.1.priority17.log|
|D7|default|0|9d5ffc600c31|verified|—|verified reuse|
|D7|redBlock|0|2d72f8b00d61|verified|—|verified reuse|
|S7|default|0|002f44fe8ad8|verified|—|verified reuse|
|S7|redBlock|0|8300b409c068|verified|—|verified reuse|
|C7|default|0|5a38bc78baa8|verified|—|verified reuse|
|C7|redBlock|0|cd3a3314acf5|verified|—|verified reuse|
|D7|default|1|5574a750070a|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/D7_default_1.1.priority17.log|
|D7|redBlock|1|cf24e6f3f75a|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/D7_redBlock_1.1.priority17.log|
|S7|default|1|7996bf1e2067|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/S7_default_1.1.priority17.log|
|S7|redBlock|1|cecae9f3cf4b|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/S7_redBlock_1.1.priority17.log|
|C7|default|1|fcff3b5f2d40|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/C7_default_1.1.priority17.log|
|C7|redBlock|1|9a363208076e|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/C7_redBlock_1.1.priority17.log|
|D7|default|2|6b1900ffd07b|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/D7_default_2.1.priority17.log|
|D7|redBlock|2|57d9dc05a3cb|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/D7_redBlock_2.1.priority17.log|
|S7|default|2|3782dc2483cc|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/S7_default_2.1.priority17.log|
|S7|redBlock|2|c8e232335243|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/S7_redBlock_2.1.priority17.log|
|C7|default|2|f9b265617baa|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/C7_default_2.1.priority17.log|
|C7|redBlock|2|f1f86baf6307|verified|—|/home/jinwoo/adajepa-paper-b/docs/research/mechanisms_2026-12-15/logs/C7_redBlock_2.1.priority17.log|

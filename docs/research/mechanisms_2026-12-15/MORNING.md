# Paper B 추가 실험

2026-12-16T13:59:14-05:00 · PID 418556 · waiting_overnight

기존 GPU 0 큐 reused 7 · complete 5 · running 1 · queued 21

추가 작업 queued 22 · verified 6

학습 4회, 단기 재현 2회, OFF 18셀 중 기존 6셀 재사용. 추가 예상 약 96시간, 여유 공간 15 GiB 이상 유지.

첫 배치는 diag/000000.json의 실제 업데이트 확인 후 표시합니다.

|작업|종류|seed|ID|상태|첫 배치|로그 또는 결과|
|---|---|---|---|---|---|---|
|C7-SG|fit|0|a5886d522055|queued|—||
|C7-SG|offline|0|3ec1667c4bfa|queued|—||
|S7-SG|fit|0|7252faae140d|queued|—||
|S7-SG|offline|0|f5c17895ae4f|queued|—||
|C7-ref|fit|0|864081f021a6|queued|—||
|S7-ref|fit|0|52840302fb23|queued|—||
|P23|fit|0|db0671633e53|queued|—||
|P23|offline|0|b362620f2a6c|queued|—||
|D7|default|0|9d5ffc600c31|verified|—|verified reuse|
|D7|redBlock|0|2d72f8b00d61|verified|—|verified reuse|
|S7|default|0|002f44fe8ad8|verified|—|verified reuse|
|S7|redBlock|0|8300b409c068|verified|—|verified reuse|
|C7|default|0|5a38bc78baa8|verified|—|verified reuse|
|C7|redBlock|0|cd3a3314acf5|verified|—|verified reuse|
|D7|default|1|5574a750070a|queued|—||
|D7|redBlock|1|cf24e6f3f75a|queued|—||
|S7|default|1|7996bf1e2067|queued|—||
|S7|redBlock|1|cecae9f3cf4b|queued|—||
|C7|default|1|fcff3b5f2d40|queued|—||
|C7|redBlock|1|9a363208076e|queued|—||
|D7|default|2|6b1900ffd07b|queued|—||
|D7|redBlock|2|57d9dc05a3cb|queued|—||
|S7|default|2|3782dc2483cc|queued|—||
|S7|redBlock|2|c8e232335243|queued|—||
|C7|default|2|f9b265617baa|queued|—||
|C7|redBlock|2|f1f86baf6307|queued|—||
|Cycle|fit|0|998f95c9129b|queued|—||
|Cycle|offline|0|589d8fcaf63e|queued|—||

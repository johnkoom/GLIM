# 동결 결과의 관계 사용과 Read 불변량 검사

새 관측: 주REC가table10을선택했고모든204fitgradient가1e-5이하였다. 전체gate는최근TWO대조에실패했다. table의입력의존성을실제먼입력사용이라고과장하지않기위해동결모델에후속검사를붙인다. 새적합·관문변경·후보수정은0이다.

이후검사는이미저장된MODELS/RESULT/SCORES/POSITIVE_ROWS와원래metadata만읽는다. 알려진합성규칙에대한diagnostic이며독립자료나자연어를추가하지않는다. 네길이target240개에서memory의값이원문LAST비트누적parity와일치하는지확인한다. 각길이첫episode의가장먼입력글자1개만바꾼counterfactual prefix에서REC memory/확률이반응하고독립TWO가반응하지않는지검사한다. target label을바꾸지않는반응검사이며품질검사가아니다. fit에는target_offsets를제공하지않았다.

현재Read `p(c|l,m) proportional p0(c|l) exp(shared_m,c)`는같은m에서두출력c,d의local간odds비를보존한다. 이를수식증명하고선택모델의scalar/생산확률에서확인한다. 이불변량자체가NO_GAIN의단독원인이나어떤theta도전체gate통과불가능하다는증명은아니다. local편향의완전제거를현재공유식으로주장할수없는제약이다.

fullrawloss를target/non-target로분해해TWO에대한손실을기록한다. frozen비교의분해이며학습loss를바꾸거나target군만최적화하지않는다. allpositive반전신호는기존SCORES에서읽기만한다.

이번child10초·WATCH15초,본WATCH12.9137435초와prepare0.0212014초를합한동일묶음60초/256MiB안에서진행한다. log2MiB/artifact32MiB원래한도를유지한다. 한회,cap/예외후자동재실행0. source작성·레드팀·보고시간은미측정이다. 원래START/TRACE/RESULT/MODELS/FREEZE는불변이다.

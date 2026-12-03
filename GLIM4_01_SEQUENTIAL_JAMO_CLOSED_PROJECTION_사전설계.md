# Sequential Jamo Grammar closed-frame projection 사전설계

100K joint grammar는 full 19x21x28 Hangul에 normalized되어 open-vocabulary BPC 7.19998을
냈다. exact bigram은 corpus vocab 1,817 frame에만 normalized되므로 직접 비교가 불공정하다.

- TRUE/TOKEN checkpoint 완전 동결, strict load.
- 각 context에서 sequential flag/cho/jung/jong 확률을 corpus의 동일 1,817 GLIM64 frame에
  exact 합산하고 재정규화한다.
- train/calibration/parameter 변경 없음.

gate: open grammar 대비 `>=0.25 BPC`, projected TRUE `<=6.76546`(bigram+0.75),
TOKEN-TRUE `>=0.15`, finite. 실패하면 sequential field-joint 계열을 닫는다.

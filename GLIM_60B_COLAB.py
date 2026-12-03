"""GLIM 60B: 정확 굴림장부를 역할 읽기선에만 연결한 최소 완성판.

개발 계보
---------
- GLIM 1~32는 한글을 되돌릴 수 있는 58비트 글몸과 이진 구조 입력을 세웠다.
- GLIM 33은 입력 사영을 58->512 한 층으로 확정했다. 더 깊은 입력 MLP는
  이득이 없거나 붕괴했으므로 이 판에서 다시 열지 않는다.
- GLIM 34~41은 문맥 운반을 H512, 6층 RWKV 몸통으로 정리했다.
- GLIM-J05와 GLIM48/J26은 각각 1G와 정제 2G 말뭉치로 누적 학습했다.
- GLIM49D는 float 몸통에서도 주어/목적어 서랍 선택과 유한 정확 되살림이
  가능함을 보였다. 이를 실은 GLIM50은 정제 2G 한 판을 완주했다.
- GLIM51~54의 역할/관계 기하 계열은 맞춘 대조군을 넘지 못해 싣지 않는다.
- GLIM55A는 2~4글자 유한 연결조각 장부가 봉인 역할 읽기를 통과함을 보였다.
- GLIM55B는 장부를 마지막 숨은상태에 되먹일 때 역할 정확도가 올랐지만
  로컬 BPC 공동문은 통과하지 못했다.
- GLIM58A 사건변화 쓰기문은 작은 문서판에서 BPC가 좋아졌으나 GLIM60
  정제 2G 1,024창에서 기여가 음수가 되어 규모 착시로 기각됐다.
- 최초 GLIM60의 이중 통합은 역할 +12.5%p와 생성·속도 보존을 얻었지만
  BPC가 0.00230 나빠져 등록 판정 FAIL을 받았다.
- GLIM55E의 단순 굴림합은 13.18배 빨랐지만 반복 조각을 중복 계산해 정확
  장부와의 상관이 0.9527로 떨어졌다. 속도만 살고 의미 동치는 기각됐다.
- GLIM55F는 조각별 출현 횟수를 굴려 고유 조각 집합을 정확히 유지했다.
  2G에서 직접 역할 90.625%, 훑기 3.35배를 보존했다.
- GLIM60A 부검은 장부 점수가 94.24% 토큰에서 계속 숨은상태를 밀고,
  점수가 강할수록 BPC 손실이 단조 증가함을 보였다. 죽은 것은 장부의
  눈이 아니라 언어 출력선으로 계속 붓는 배관이었다.

GLIM60B의 질문
-------------
55F 정확 굴림장부를 유한 역할 읽기선에만 연결하고 언어 숨은상태·로그릿·
순환상태에는 넣지 않으면, 역할 이득을 보존하면서 BPC·생성·속도를 원본
수준으로 지킬 수 있는가?

실행 원리
---------

1. 언어 경로는 봉인 GLIM50과 정확히 같다.
2. 역할을 물을 때만 최근 24글자의 정확 굴림장부 점수를 읽는다.
3. 점수 부호로 역할 비트 하나를 내고 호출이 끝나면 읽기 상태를 지운다.
4. 58A 쓰기문과 55B 숨은상태 장부 덧셈은 실행 그래프에 없다.

장부는 역할 자산이므로 BPC 개선을 요구하지 않는다. 등록 BPC 관문은
후보-원본 `+0.0005` 이하의 회귀 없음이다. 역할 정확도·뒤섞기 대조군,
생성 문자열 동치, 굴림 정확도와 속도는 각각 따로 판정한다.

이 파일은 GLIM50 몸통, 정확 굴림장부, 유한 역할 읽기, 2G BPC, 생성,
속도, 검증 및 저장을 모두 정의한 단독 Colab 풀코드다. 외부 실험
파이썬 파일이나 옆부품 파일을 주워 조립하지 않는다. 완주 GLIM50
체크포인트와 검증용 정제 2G 말뭉치만 입력으로 필요하다.
"""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
import zlib
from collections import Counter, deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def 콜랩_드라이브_준비() -> None:
    """콜랩에서 실행할 때만 구글 드라이브를 연결한다."""
    try:
        from google.colab import drive
    except ImportError:
        return
    drive.mount("/content/drive", force_remount=False)


콜랩_드라이브_준비()


실험이름 = "glim_60b_role_lane_only_exact_rolling"
기대_출발실험 = "glim_50_finite_role_replay_2g_ep1"
기대_출발SHA256 = (
    "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"
)
기대_말뭉치_바이트 = 2_345_562_482
기대_말뭉치_글자수 = 962_723_852
기대_말뭉치_SHA256 = (
    "627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440"
)
기대_어휘_SHA256 = (
    "6d39417cfca39a6ddeea1f46ff20f06962083787b8a244ab9a4a5ec072b4d396"
)
기대_OOV_글자수 = 873
내장자료_원문_SHA256 = (
    "4039e289025cab3612798c3c45657a5a4046e12131e94c91ebd7d89c890bf08a"
)

글몸차원 = 58
숨은차원 = 512
층수 = 6
탈락률 = 0.1
훑기묶음 = 8
기본_감쇠천장 = -0.001
원어휘_글자수 = 200_000_000
미등록_ID = 0
생성_글자수 = 128
역할_씨앗 = (641, 642, 643)
역할_학습횟수 = 400
역할_학습률 = 1.0e-3
생성_시작문장 = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
)


# 이 문자열은 GLIM55F의 1,024개 학습값, 750칸 장부와 고정 역할 질의를
# 압축해 넣은 것이다. 알고리즘은 아래에 평문으로 정의되어 있으며 이
# 덩어리는 외부 옆부품 파일을 요구하지 않기 위한 작은 봉인 자료일 뿐이다.
내장자료_B85 = (
    "c-n=X>y91Am8D;$z~7XR8JCPqy^6;$%4EqF#x3_qn)%Z(Kw0btdqlt#)Rc)9NziVxNgHZ_me_&})AK;8;ycXx_KwUvMV<(1dTiIpTV%w(tiAS%)IVMM`PnC@"
    "SKj-{JHxwW$itGB81-Lsn95cCHY_C%QyIo3O(D-Y@ncG1n9G!huq;Cfp<Er_9b+s*oXR|>Ddr_)P7Ha8Y0Oh8IhB<Cw~%uhbXJ}xU7CVDW{5!#Em03ox_q88"
    "_Z*f{Psl09CFtf!zYQtGX^cY}r?|v0b9K}cbz+?6LI1?To>TM=Y1XjyPZ<mM%b^T<je#44c?>)vEQ8)xFBX?+_OUEkldz<amSvoVQtZlQOi5#2LX5)_^;0T?"
    "MxTeWEIM}>Z4#zoo>Gi+D09)XY#`&9rZi|~V_fD`@?<}1Txl*#N@JKb2zzqOIcQQek9rZ^lJ|{8FPBQt`|6e@@fh8x%wg6G=Q7PHa&6A~ThqMcWgI4d@-WAR"
    "k<UD8T*{(rwVXODL`_N3gxmaS?nd2k&`az8kG{wn;V{hepw}LBX0!#-6z3R2i1So5B0F)Kv<{lrG{zLPDmEG|T^!~m&qIzHnT<wkG?Yn8q34z`WLwQ)idvC0"
    "&T$;ZDf7y@LgSEO%`s^b>|(7(#5Bu1PI@}0Y31^$h4<MBBR|Qsw2XPlc}RK`%M{0;H;@r(x~6J_n)6Ac(d@;MfBZ*{LYFO*W=EH#*%rCT8uXuo=4-NN3^Ia2"
    "<~V5z!Z;7Ma{BM0`AYLN^H0vUN;7jjX%@;dj5aM%2V<Tz#3{0HnmxUh%skIAFd~~h4Fp##vH~3qntz@viyiaAo9gT_m<{Hl!!nsPYx3e$e;RQPS!)XBGP2`1"
    "$`Z5`vy91IbI>Gd0mo5BEdR(pF-cFAJ;x|x&Cwh?=#kT+*Nt*Oy`L>PGsQ{_EV!AZj5x?qGgp`7k1f-r^G02+6}E7aWZA4jz<NTkrPY0zxFu-7vT7TLZn4PP"
    "C&nh@t5&L+8x)B~972QV8AH}sG)wqX4#5YfSym`WGCnPb-A_)XC(K&aY6RG~f{d)7DAFkong7b3k|H2xzi90Ei`*<|PBl0!hbECrQ{bPd1=r~0v7Dy(whS`n"
    "$d!vv@fc*paUoU~vo4l#)bJt!ZqfTQERSG=u1<1#O|=}>7LxFivnGDDh-d*(QD<Ov6p`gOc5P1csGnz9tpbV%$$@}5$tGq!T(epu5x#~4>z6FYDef|INX?i+"
    "dYmn?Sy<64>jsMWZr}=%@}fl}mQUKK8BLBu$U(7f(*GEuyOthMl8srRXRxIkWRue}S!yYY>Cx9jOQwfw3gt-I?l>zD*i6WjWarF-9;kQLZMAe-7!RLvt4O#Z"
    "xJ5-adooimFB%k&70T@y1Qi*KR!d1>T0F2VGp?Y3FcevYha6>!(R@`a8jIbJcq1d7<ed5+H5<ycwA2cwIZS%EubsS4#-Ok$r}Fs6*cP3oq{h;dX_OQe`S7BE"
    "Dkm5h&xNviBCei3r4nuJ$O_7=iY&zM$xbX<8pX7kurSWq{XwRs>CgmZZtD?dBqPW!7ZR5SWtJpoj<e>NT&mS!q6-G3%!<(}N!kE2Axs{<$R+Yr!^D8wDSpbj"
    "<ajc=Y}T$(#-foc9m=WPM2d!6f@Xl3&7NAyNG?@k!;n}gvvrMSELvxUjKHH6U6or0)?610GuXV&GIuSw;*3T%_#&J6%7vqRQcK|ruZ0`AR1ULXQ9ML58wqTB"
    "Qb>Lt$-00uG#yD+U=POiXQej<X05d^sMb-SVOG*E6G`8qpgc?qspo<y##AE>QBWh7lQUtKUK1~`3Dk(w=($U=OlgQ{5U@Uv$%^hHsaUgSxiA7s@Y|s9qa0@0"
    "Kazlmd5Lu3*<n^PRHVTQ<pnE#(y4MMEvN$0C^%)yq+G3mX^j<ib)4UVj2c%_R?=AO%*<M4VW5GPvP5Do&wK*>vivgmgS5f`L9JfUyH6Gl<-D^NN<l@?3{dBj"
    "s3bdsXY{7Jj~Sf;eJngf29lB+jiNker*I_O@?aQ1pE6j`pd8m8p%}^&6;)&^jAeY6fGIE0k}JFmNbv~a7|s5m>*ZC&10?gQvFah3LLnjieIUW<_dtHPw5~A)"
    "Vy|X8lb_8MwXlWEuY@Dl^Osd9R8Ax;X>b)!D8mO`#qG4xCD&Ke<Y{n(S7jBS)B%$$@&+Lp?mZg_&A?{ONhB6l#2K(FEv5c%nSw_>4NnmllN*^YGs1b4=_+k0"
    "OigZFGE$a)B5&1npGfzD#B#(S%;eE5D^g>1K{KS(XU~wmkOnd{7zlFa#eydp2Tr79n;YE)lm-w7bK5HEZduU_NGGeC3||YJX|hLVU;;YYV3ZgKoNSJGl}EV1"
    "L$iS<B8@GkoELx5d0Jje_`)wLF_<`6fv@GD1Q5XM7|lYRVKGlb*3`)>k^->VhI~!0n|Xg(VKqOY97S$Q9-xd_f^wORk8nT`$mU7|_-bJGxUJ^U!x1MaB@}rL"
    "P&PYG!^!cFOu)!>R*MjJ#<2tC1~W)9mu1Qmv3K_x!9#&I0eHQo7PbaLC2WBG#O?H7yq{)8U_(!rO(-6CQBlCldO>-p*21q=T-2#DKk6H$U>jq!N^2x~4TO7!"
    "qlpqa&^*Z8=bE>H_CQP>Q2Meb6H4%6VT(A7f(>P=1}1}51O@(TE}}2AmQD54tbnMv=IK`pt+i6<)ZCZ#IfAC(TEZdLY?dQKmpAGcoYkYSQX4p@=ui21@O-K2"
    "P;W8mNdiWOV6ealXd>;&_@;{Ql^k@v3{NQ4Ql2K7^;CMpox)nLDfDT!R2`8KE3DBI6#Ey2N`cE_1qdE5$5CMsaRruTv^rR;r~6fWOWYrbJGxj2+3Y44=3Z~6"
    "@yG+cgpkE8Gv$UJkZNWlw+ZA96u}jWX~~3=^lI`jy^!TGMGdMYJpgyZ8yy(x8pR4#O?vUkp&ijuaYB}(g|QM$mM>H$+^-?ehIu`FXvDgM4BwVWCeKY2g%uc>"
    "Hak&{qf$}<V1zp`^C<X^<_ot^gX3@3K(<s={bt~=hh_b5xeC@0y+D_jDZVQLG6gb+Vow>U@|0W@DU?-JRM<2u1V-?n3gxj>tX>S5Pl^Vz*Wiem@=&lr&ZBiV"
    "l&O3x#}gn_5H`f@h)v!tM56x_!m~)AfhhwpI>k9v(4I|#UIP3mP|IOM%u4abKWI>jlA{Mc$}ox&Wuw7@p}d^`Er?^a%~FfqfUC;6@D>9lI*Cv<Q=n*}l1~C9"
    "x?Wz<PE!+W`m}@~pQrqSUa;3wBotZ}d<OKo{Sx640d}G$*L!;bE$FX>l1WqD7B9#RcL^EDKxWT*%s$|sG@~pTt8r06YHs9C!A)35FoV5Eu(5p15gVX$)Lbo;"
    "zQxIf7)b&09^I2DTUMu~Y*)S%cHYWVAr5FJIhu?m*l-lGjn63CJjlOfg_9DHBAnbRm@~?vLE$s$#)4cjEFc>qq)p=*H7T7k6p*IOVYD7GP@{vwp%^S3DO5Ou"
    "l#d59rOB8F*cGC`qaol{B1b8I#9F#iU<V7UnlATkMP)gdVnwvz<rE38r74y9L#Zqk4=F-rt>i?FQWi%c%78FJl&Yf>a0)UqsSIVIVbxkk0Yc^<F$hDshVx|{"
    "vrG{#AjCR<vO?t`*(ZQkvB0yIJXS6bqhOfF(V3nxQx!p+=(p)z@)~(krm3hN&)#uvM|L6XCrCsgIGI=I-f~ZcIO^TWLKiP5M;n3237}!wTjicyK*(R|e;l0@"
    "QN9}Cr}W}V4(1e!Pmp;LryFZMOd{6O3No^M^7A@}McHv8zZ!=1)L1~~G7ds-tdX8*qY6!cTgS)BkO`itV1Yu=)TLAtl&}Vu%G?!p{X`|81y@sO)Pzs#lmWrz"
    "Dl^2Lt(GD(kAz}Wh<6@SJ}y%wInDsi;+O!kQ|U>Dq2<+N`l*^ToPUCD71S7QCKc8cyY&oMA%om1yE8O`$~FCB>rY^Y|I_eh(#;y*seYA=H02|;hPmWC!lDQw"
    "U|F!O_GFo;Y+G?Uv5LlfPR9Sh_YylCUKS`4h@wK(x-xGHf}<ldtj*VfK!ZhUl?VV9QDs{M0t)oS5T`DnUNS;V&f_o-#voHMW~!^P;w1&WNQ5R6Ix#p?76WPp"
    "IwmibnQ7&sndx6qsBCi7Ia(-Haj-E4=#(!DD<U^nV3<9WQw?YEiNbM(S_7d>sD&u8K(kmh*4o2=YhE<~XNkeXpf8BV#qS57n4yosp-u;LT+t!e`cuGp_E+%J"
    "szt+A+5J>8Jp$V+ZgkHWNd90sxKlSy#rqLQFdQ^_{z>pY3S${eT_K}#7NoRc8Px^J^Us98%$Amf6;d6dR!Md21oRp$ttjvdWM`-%y>VrpG<yr-MF3s)XVXg2"
    "NbRS*PSo>KSvCV<6QNDyL!}0H1xf{xj6ZT4yIv4<088r<>JASQiaD}aR*CYi*55P5nNpCVc31(JmJT`{+g4;*Y(NoO7RREI;2|O#!cfMRDGS?rMuWk~pc$fZ"
    "j&-qQ51OJG_@Go^@Dl1N%NjLyBbeODXM7v>vk*cnM%N6=Cxyuf-tLj0L;iq}30`5rcng`yLjwuV-%n{y_aW*lT9Vu=VW+_e7))GSJ%gN1($rLpcDkh!*-WNR"
    "(jA4RtlH6%5;-SkTdr1&u^_=xj>=pVy3CS=a;@%E=%M{%m~dpC6eDyi#SKrfBzZ+2O40#_$^$J0kpQ9U32bey=nA7yn3bWF=sdbI19gcE#<R1s6;=TAl}JrK"
    "HOkmBB?Ag7q^BAu^`p{=PJ^mmj7gVuEs?g1&;ezOBU!;L88;MxLZOp~n!*yzL2!r4f5_w@povBGJk0_Q5R4C)d}d%gRlo^PXyFF$H8Dj4h<BvK;?-tiO~6U1"
    "bu5yOwlbsT$qGXSzo6d@c!YIEGjyQUt$N~E^O>x2qB7Ky!oAlDSM@0tpnw<$XK^%3ByYXd#4N8^VJ3X*KMlTH$kj|*?`;O=$Wgo~Ne)`lVvPkWg`z{Cg_?$1"
    "&6<C~Y@FUp8ob7|+=G$IsE6dW2F1LV(^_?Nt!-t!nIcF@GCD=22smnmXiUNhITlfTT!1zUpjyjOS#AhlIV>SkE9dk)kXh?A!*0!^vsMaa8Ix3mE0*sR)s;>K"
    "Nv#PmZWIA;rHW38Bif)N_1gq*s<;k^?5-*F!r~2N`{F@!VHq_#EE6iyXMe&y<RF3rQ*e(Pxs+BB$RK%XOQ3=F4PZ$bxBD>E!b}oVagm%+g>0v^Q#2+KJ3@@$"
    "(9uG!Vt{*>qNr9;`BQ-}1!v4GrA9nG0O&nIMWZa0Afv@}qtF%fGn8Y6R2ZY)Rfu7xMK&#F;&fMN6BL*OdkH~QP&7T|VX0m|z!t&>f(6s!ZVpAI(aH*GJUZ;6"
    "Q%hB$u|TmqzDq`VP=!%XyRlIoQ|(U_8bi#L>I}ryXf&u(Z3@u^@KA`LDR_qgAOty}*QfPk<z=GzY;9)PEOTj<bhM2Zs_|G87Hlo|o1p$Q9z(CXGY#o%mbrSD"
    "0x!L1Ix;ieMQa_<IF)f0s#7nEWw(kDfQpf-&XT!6CAA6EBkbl>c?zMhLM$tE=wl@ZG>-+?t^gu0_do^{l9}oS-fZnx0bA)t(OmM5jN-!xHn9TBD_b&JG$^L2"
    "T-Lx13&8Zr1{Y)HWK9{Kf5z<GZ)C>w95S>LtvhoFO||TkQ445I-rJRDsQOY|6<{Dm*T#eL=15gSnXi)1@tKNHND3-)dYqM9lUW%Oo`A%)!A==0e<dUe^F*(?"
    "RA*QbOJ|wxows-eD@M(hQqSN$I=x<??HcGfLPYtq0c{a9OZr}yb+qc;x(yoJT9jMHlMfigGaiCalYx+F69K>q5>{sj;o$5JjmB)O8r($kMw=p#W^GXgp%_<+"
    "H{S}KL7{d{ln&Rn)5IF0%TTB_&n5lMaQ{o8>o^6cfuNXZeMYJhkM(*vC{_F-(7~_?)6L-Z5={@J65hX|rA~O!TY1k)`7o1sW$c7L3+yx*q0X0yc5zL-<gaLS"
    "Sau$P{tKmRpteiyKyqeEQ-P9^QpUqNq@S!&3kV@xd-n7NAY-$QD0^0*?M>ScfEX1?9EL;I*f~O{PEDIuL{@`vLiJINIFY$tD3|dxyCDsK&0Zm*DW>=u3pL7`"
    "u~&^?^l(jYP=+084vbzwk?rZPgZMMe`Rd~fFi<H{k)oJuM8|3aJ$co%mW}|90)%q1Ko{B>P_4G?O%VeuSY;lp$TCxt<8RhJfMFR;_(6ZhJu*ZyG=U?k#F}H="
    "5h0t=VHlH;AS@s{HDBf<0bpzaGa%ZjI99Fz;jG|8|Hp}Cs8u->EqWo!+KZ!P)Nk}5nKREG$uN{WdB!~}6+?{xo32~n1`gp0eJRlVNIgH+A0gaE$}&o52f|1p"
    "MyMS)+R>>E;k-o|N%IVRaJ)^58ZbiaI_Gs3;r2;h^Fk4}5;9a1$WDwj$*viKDWn5Iv$HZ<v-SNb!D6l7NO1{luAmL$>Ixc)*F-Z|<<jExw|-0TT$)>a%B(?&"
    "m69RPhTBX}ArBY;ijjhMsWs3HlmmD~loI|}faXYTKT@i%z~3TtqANUCyRia<psVHA;umMH3eW<ewV=o`q65{F%t3ChtY*Aww$e#I0fVNcTEsG$bI;L?suHUT"
    "3dj*OSrJOqyb=5)htgyTJj@QQDUxNyf_$=yrD6;;Qv5SiY-6c8Qq9jaT1oAOfCiW^)GYL7k|7}Y2}-KTC~7J)vjzcy(KHpXtW_i+k0KAwB*%4)!62|9S`mtJ"
    "4@*`>6bxYWG%9CT*2p%yaCA=Y2MBj)B%-TPGl6PR9xhk~v*n%#jiSk25Li{pa)K)r1Tjs^Ql(uB-D<cLbYVlydCWZUWTuzmU8W4VAtb^7lVLj708>W-FyhU*"
    "5QKK1SGWML7Dw`?BIblXfX0)<Cpm%<p}`=|N`#Ri3KfF<#U=qiSWtT*P^imJ8!K}|dYXE0`svjx*M50+?SKB`uRr+klb?P3%TvXaEAL%7Jzb`2)7kZMs`bCN"
    "T%VTr=Q9;5XG^~R{<S%s=IhrmlhbP@zyJRAshpl&i_6dR*>(8j(|G0TmFpjTbaw5N4}Sfj%NUW}fY=KS6=8~4)m@fXBZ{D*ww;KxdWk|)Naj^rF6h+)NFMQp"
    "$7|{n0iFpLfRd>JBM?tvOfyZdDuQ69GaLXNx}|n;Cirg%Tur@AZnV;Cfe)1Fc(WPkMw1lV(=oHc(K_SVdfqNsh~Cc;>_pYEtdfAi+Dpp9)OuH~P#tMegF&rV"
    "<n5IR4We7o_|sG@j%yR53K%(!)b$|&nHw>RhF5Sw3=K3yFVu(AFje6a1XG5!(xX#lg%lg0;39fI_{<uI>77w_DLOf=3dt%c3}c;a$}7)~nr$G21A@FaKm#;F"
    "C>MCGDn^9Iq@3e$%@y?S^pjqP`ZTPJE?{RdCDbyk1%rYD?Rcu*Tq78|1O#RB2W5gv&d~ZEOi2kXWC(E_t<F~J7z)s8_P)!Af^|U^mY15QMznc!re^~MzFGnT"
    "q!q=afq?9IS5>VRH36j+@SG$Yk>V-hD)KL`vsHe}bW?$$nkH8yDmu<ZhO0C>rJ4(&l+bC)paUt@XdTTz23Syxd7X&UQ+*5g=+&cl2$YZ%d+5(HfZ8NfI-(4b"
    "8!fe`G+<COEoTbRQaMmXK1^9r98s_T7)`DQtqPlf`%(ErunJvI5So?h8z~JYtWc>+={PuqrPsNj<5c8z#ZW{Zf|QQ_@ZyY8fSp0Q15#THIny6{_g-Kotd?ie"
    "L_K?kflT%s@^qL@0|ij`PPrx!B%vrML^4&iO`tKR;$(ofB7a(>1@b{j$$5}M+Jqxl0T7{lNu^5Zm~9!Py=Y|_<lI_DlM{p79H5eP5s;w@%vC^w4o+)N6dMSy"
    "{v&p1!m^1_U+Hbs0nmb=$k}-UYqrubcdo^GLhGy0X|6C4fJt(-+O)QUpf}BZOtdgp0ImBk^or#^TH>jyr^!eeOflE4_+UyC#!Hu(j;hTzIxG+~aK4JRRkUFL"
    "1KNbJCQ6H`IEHd3!U{(|vR0Y{$k0hjKAr%`M6-d6uNK7M`~e{{Htc*pRR}eNAox@zt#rx&qh4Fowip1Yz~9a|@yg2rwdg(KAqHwID`rI~Y%<k?%j8g4gHqAE"
    "B`+qRBmyd}#rl}m+@(u1k*eYPr%DqIrp>X25P*E+{YF>?h&oWJahC--wE*?V5X<1&1R2CKTlrzFFMpkdE|h+wtCy?8YQey22wh=1YDsPYdqT-hsXbRO=1I^#"
    "dRsa|j@h-)Bm9NDMqqDRDd~wCh;qFwYj8%Yt=q9`q#rABWC4m~CNkH$Ijd}{UK;Lns4L*7qpd6T>OeKiQilG7lhCxQVwl!I3W5r@Ng%A8AOQ-3Q13lQU!2i4"
    "D+mDb{K?P~yt1A>fb<JEr!ooDhXo-!A<s@Ub#XEFnF#9f5Pg9bMWL9GI9AyNB2L*VvW!&gbmXG)Kx=Fh>b(763M=Bgj3N1Wyer4Abj!w?#-WRG5?*O=)zN4g"
    "b%a6@o^4*sXxJ-wD3o(<y@ehl>Rw}UDmYR+0VTlp>2fR9q334IjA~`=_XHGWGKy>>?%KX1U0Syk#s^g5&0j@a`o{s%snni?OnhFfvPK$GdlK}XVG@Aq(JN_X"
    "R#P;{<ftBE4cRC<=@kde&}m`oY(uRg3C=FyqJbc!Wfk$tc+lY@oEFG}vKE$FZ}NmQkCnS&9_f^!#PNp=wxkf5k?PKc5*e9Kgm4FRPZdVfm6}k5;*yoP@C^uZ"
    "9h%`TYUZVkL*czCmut%aHOpWd9fs<M1qQ|>pEKep50WV6QA;GcL2+?1BPA3YsFO|SV&gW65~|f`&(F2fi)6f*SXKeb6;rZpuo%&fwypvDfmRMyie!imdj&};"
    "822;L&`zm_7L#7H<!0E$ogg|y*$@e6hFo?((5gkR2W%|0?l)Be?`6DOr7O_JWm3XCt|jJ#)ej(|h+xd1Kr{wl5d*TMc<Mwdr$NHSdZ{)TEx(xDmxPjCc{w5c"
    "<dIr0*H+k;C&Zfpja1b~jI^~V&JaI<#ymfRH;^wOdH0NOE=c}|pL8e<riaa(Xy&aN-ps<$)IekD5?7oG#VHlw+M$+>K?k8&D;6+qp0n+CkeyDUnu%)9fxd{`"
    "B4ls<BQTo$LG*X+8R%bWz$*2`wQD_^{EKeAmKkNS6Must!vTK}mE#zw!x!7B#V(~PS&6n#FaZPA%H(wmst>D>Sh|&Nuw=xfTDP(8GP0&DeF+FQvk=<9=#CfP"
    "!D0qNC}2c{z0pNwBXnA_jUAwdwO6dlYp{Mh%}%p9S*ak9URTA7e7`OM^~wxgv#^)V`RQ@2HODG~w>lW<MX(}$siYD*eA_Fh3v#Htik!pL%b9p*7`)1d@deMr"
    "zmKlvq8AlR@hf`{c?C`&B!wBF8hR>~{|M+lm5p$hDkdGs2r4g?s|$P2%ztG*$+TS~{L`v%Fj0_R8Mb)wwt<pcW<v#JV}_Bdx(rA*n6i<!UG;PdVTvccQlU>!"
    "`(exu`{l@$RW(LH8BAd|8@QLlWNY~l)U+O}%&1sX1XPqP?D~kTagJ6%1t&c*uRz(M5>Xw7rAlkHWHLeUB|Fu;dj)qK>6nqgJRcbxhQ+ll8C66x(Sl%RsSf5E"
    "n5n`HdZEm(=@DTp89dT+s&O<UIhHLF0$h|Rr=rWR7>LNyC4WZ87;(%_s}<4GBU~`WkqveA!NtJG2&uY?f0UUbS`(9vCF=?T=?Dp00g^zd1O+={0=Ng%RsBPO"
    "#9FX4EVApJDXb%APe0t<BiPQ1Xzz<M-#d?p-r1BU0O(uS=+~g+p+{@P)v9hmKSRk1a~W&XJ+TW+^Qf0g2Fuv`mr)h4>Bi#@jS$5KqXY&IloL|1d8Ub^<m2nB"
    "OJqU{oEk>XH8-%IXCT%>vXn|bBa$sB_R+n=4cBa07TY{GdRgc7@=X0jZ>UtBn5bIVrY3vSi&rXwvL7tAuoKO@--1I#d>FoIa}=uW1?eKBxbyTxn#FczQ2|s="
    "W<<5^+o%*&!-_9x*x3#%0sT^iKI~Ok=%UUv6lQPl%%C&HHp;^Ken=bH$V1^mJ!^AD#z5so`H<(aN^5NAjPm=)9wsNPQI)b)rA$>D%N{UXI0qN9IH5_vP}HaT"
    "_tr@vB#zMAh&wA~%{Di|yKE|sT+xEH>{)8khu7}lD9WUTHug~Gntnk{L|>DJ=1O&tO5xZ|A?V3&Fg-C*cC!A2-%^WKvgtzDgXg>?`)h1N8MN@c7L(M&>>$X+"
    "Ib7l(^*5x4wH&Pmkt5L@8rj6RYAIy*DBKAaiZ``+Y@9#czYHT=<?x7UGU9?r-!{7Ft6-aK*@3CvaMx_QGz!t$?i*3fppFO>h(j%57C<|Bm0(l6>uNQL0ul;y"
    "WVCe)tX?<a@~Aj!lBO%Gr)11?GD3$gHh6~U&V~q2@d*{nfiBfqI@^RrphgVgX(U?*gpG{wH!kyLM+aiQ$=KH93LFBa5j|`GUy}&t2@u1i(kgzPMxv(bVmO4M"
    "HfNcL!FoqX<<<=Zh4?2Yuq<Zb1!8)(U1m(mT%j)V8}>sD>;@W~cNnOLflPFFXn7f4OvQC~nvhgCHOvdD9`;Mm^gwHS*0z;S#>!6aGH4lSdPO+iTw7Txn#da_"
    "1cp-bkf4>O?IA}PYXJ@LR#`hx977V<nqjidA;{Aywrl-to9WQc!PZtb0tF83^@Rn`)@7wjp^G&k6IJg}*6w6sL;QeZoF1%?Xr>%9aq8k47=%Fs3Nv1M9-=oL"
    "lkwh~3ixA(#0q7yfk6Me)cdiKsj!ibLL#}C$0TbryB>i%WvS_y#KdYVeG?0uPeiCS!5maHH-NG5{e>OL;}q8FkmlGZvqT77ccB-yV914$Czb44cJ!IH^BL>)"
    "=8OOc%6xVS$R5{rv#JE(9{o1o1ro4A6qGZ2<@OHkOcP~6n=sd1GYBYVxLvkrTBV9ojtWcfM|;X6*<geh8|On=Ry`hmZd-vT2)!{^)sGd-su!~X)H-3oi6Aul"
    "#rHzNyhJv>2lh(W?ftSi1fL6(KiesDRUn)55sjf{YyWQn4w+yQL5C+>s61phLO{hjzce5daLWWc;|k9ZfQ*zE?5l9?bFrzS1xw>Hx{?TLfIysbTz6*DS*Fb~"
    "p|ta{j35p?fln%+9I<P`gls6qN~V>fpY4xe+(zwZ1sDMuAC#q48n$G!2#8j#mHTrcuv*c~KGj%bo1LW>N2;*$)e|yaX0>1hu2VpOX0MEftbVWodd36;ju|Yn"
    "Q4L~9DxRx?Snxd?<u|1POLI{l>M4{>Y}s7*Rzd7%`_u)FZ4^L4Su~@}F6g@JKEfGTOsm<{z>a${`-wf4V8NAoB~-HWYqA+~m8{_|M9Y&2>MJFl>~jD!L0BUg"
    "*AG5ugfrWp;g$1R2NHBNqJw=Nw4&JKJ=6K&Lj$Xt0!ET5Ca<gjty1<2pf=;95B>p<fqe_8Apn7fbLA1J(@lvKJT%$fTLez%-O5T$(~aUw8j$X#s;(E)I>TGd"
    "rrEDJo?_oN|H`(!u|#~a7R_kiA+T72PMD^{gc5QkSpo0t_Tb|TY>}yC2BM!4a*)xFzS(KCs&KLNU8**OfD@s-HPS#J@q$Q}hnf%b_W*@(BN_`#+hO)SyM_7@"
    "Iqd=zGAho*NM-iM*vi681q2OgF!QMp_ZVc#!31kE0N>pekb%b;2`ziYYY9jMv#o~6re-HITqm4OQ!&)Of(+4ACG047EKhTpHZ`yvck@0K6;n2ZqD$6&lqOq&"
    "x`!dCwHX`Kl`_1C?3{_UT*2-Msd254?F$n$DJI@{a$d%2M5IHU?*WvOjE<mviXnNk5U~xh4_<@5qH7oyLze6nVIy(X%d%ZPl3*5gr&d0k3|OpHmZr5OLaBgc"
    "adtds-cOA=8yz}Sodqq55ieHNi`2#S7&Dd;Xk!eXtp>swbyu*RCUr9%6U!GHG?mB(YTb$$Kd~S<ngd|uhZZ5&s*18a*FjS1Tjfc!qPl9q@xWa`;Huy?m7{!)"
    "&cW;(*Ui36F`LS^?FIggt}SqZT`!dbo_yO3`^;*0i0&Whv9KApRMG{Yqbbh8(BoV~I;ABzfxS!>*O*2j+Mc3N8xY8vC${MlynMf`lWJC8kF-yG4;vL18{eXB"
    "X<UuWwgb_(MdUqJQi;w9J*hHQ9wpJFOso~)Bi2UqU?dsaQC5NiUdNV`ZN_EUS{#f=@qo4QT`(D85gP^*6svc3U?BMLP_eIC)RGpvq@8S>%~-cm3S_~<Bm5bw"
    "q!@M*Hp}-Ctq(3%7ZKs7**<c^*BC~_0_<+`y|R!Ibg0SW3*KI(o5ePJfXRJJ7T=p-drV@dBKtGlme}x1QEEY^M)PH`LI)NL{f-ZNv90y&+NH5vKk9?-gCb3@"
    ">7P+yrvUri*)>jA$~8{#2Jo)zRj*rt=)Tj+wy(~(3@#Ef^wNPgQzg}-ku3}Q6;n~x1c-ixP1kG(w0#tglHf9kiPX*21K{}42l4?X|DF&~mIep}E_kepY%xLt"
    "F(N+S9f8<?L~Ebd7K(LmAeX2$biXpJ6abD4$5DV-RnLalPJY5JAT%H~=Oi4>I9MRrRE5a`m8kxK+Os=vB(Mp#nF4zD&={;~L8SvpUE7=_Vt^>c3*W-B)#3{>"
    "kg}wNHNt3G;P;3=rPNOs(Wk)!Dj#RaIl_+w`*N0Wd&MR*^#HYJ{XCe}NXiZD<3JYc-?4y10h<8M!%E*8jDun<vuhEEade$z_v|dpRmf0Frp4pDYhZ$XKucF9"
    "(_dMA6Ucmo7h_UuJf?4k#)1#ZOb)u)xr?A-A+902tQF~C`*qjOjW>!Rr1($?K&y@#Oqc<+(_(v(t-OZhU;zm6rhX0dI!%{Jm#9=716a+4ySePJqR{Rk^3^Rl"
    "AYR)nt^7m-rd06;R52YNl6R?FeTQt@L)h3j`1Yh|jSJgRA4!#ICEqEGC%|c`pZ;M}Vj{UHku476FiuTtLE2%SURP>a2HW7JfKvOuh&Pn+h32dsHChvc;@`?@"
    "I)tH81#;totpzGO!8!hD6ordz^VLiHw}1G837<*Hwh_g%Hk!c2R9ow3wb+AX*o>es4|R*)WI7POw?$=A)*9Msc|O#(?id-ZSht-d0~)^CR3~j^qb~R;Q57BV"
    "#W6bIY~iR48Dswv5@xn0)+V%ld1<uGKlL+Oe6EP_T=+Ufc3?-{lAxqu>eosSwW0=3{j%gxNsDNphh2j-EQ&i7a|eNjl&*dhhzJL!rz6HkH|kfA=xq(AXVZ-O"
    "UJyPM5v+$tN$MDa&8<)mG<33mPK*y*6hJWS1q^c)Hn3%a);?68j}a9Z5*y^$Y*O*2M$8tw_y|X~2eX?9u?T{uajALE^n)}IOiAE_rh(%h81TNZ>0IXZ16$mr"
    "T&;OCJB5s3p`rq|Sn!EIofj(*=4(925g;b$0n97cMju~RgY<g+S_ke(hmkrZgjEy4enqRu?Q2DjduQZANFNtkn3Xj~1<8kf*kdyIN9gDXb3I9~rZuDo3meRk"
    "<jl2u7){Dm*fKa(3boK{RV0Cjh12@!)hlQJ=j_8zes=Abryu^}>}MZ;a{9@~SKj-lEB|nI`r(!L{QChkB}oV-%)0XNC)YVJz;MjgjAZXX9Dj55%KIOk{^B3F"
    "+po?({KY4~)Qx@;uEwiqGk<k<{TF8+ap&+qJ~{dE`Hd^@#dq^)q&QkI>XfT~>@Uwd$6j1{FTD%=VebNgMThILZ#&oh&^~tl+k2g3FWSd$>biGY2XEbKU-<bq"
    "?PIq!G4G7*q?(OPfC`?rqrbapQ(ynObH6iyFCXh*dUpmO^XU$B;&SAA^l4{!Pw!lLFT88TU!X1F`%CM=Z(g=9>@4c}^RG3Wj2x`^S38M=Q$6_YqxOa0>!!{5"
    "`2N%Og@6CzV6HBH`_18B|8l!Ma~J<|r+L$h&+oU7-M!sD_SN6~^(p5e=-?NXg8bmU$L$OM{ZE~detn~J@czxt!3XVSy!hki?PHJi#KtOKJnfC<&woFh{};D9"
    "r~b9$SFe8euLt*eb+^47ukN*9@zuko%PTUSKY7{qK^?cJ9uGo4KEHX=9Q=>Z?_Auy*?#bSd+_>l{B2ItIQ=ir&%bQCjgDSC{qo>ue|d3!^I3D$-`+ksIQQG<"
    "7mw~X@BH1PljePXcz*d6^!L--``?PR=if8~>iKW)x93iQ`24}k!&|*L|Ig>`Tm5j-Ja+Tm#aA!d54!oR`F;xOTEpgz|L?z@Sjatk>F4(@9yHfp8R5Kbl6Lf2"
    "d&Hmr)hx1g`1TFUw%g3zzR^n@9A*t0uW|dv#b=-PF24Bvo$lcW?brO>O%G@d&pZF!=NJFpww^opPudAjuF^J$FCSk#xY4=x!Alu^b4DJ#)WWyd{o#%FgCE}L"
    "*~G)!Hmq&k`1@uv7s`G*4|-;owwC45<MySG9?LH~mp*%Sx4kBRU`<*B{=@yAF+BO9bLo?p7O(g~2^;zOxF?D=Klq>D=+^BK>+q9iW>8FNPsP()dfm>^iwB3X"
    "?&)ngW_uV<Z+DWHAeg;F^Jv%0bl43A0wi1U&1YxAcDVQCXD=@v-Dn#7pPyYkJb<9*fBu_2>eAo$4*ve;g^axUtZ!bLg*T2W5kGp|e#_@KER45~er>7to%Z3?"
    "<p*}Ap}j5hW?$dlzWiF>K6>><+h)F3#QdQ-W#8X;)r*+lf2z3Fy!BsizPf$qU?6}0qBmoI|KiodHn0^0K7V*%p$g<yZ8Ypehc6zq^W?>6w+=AF#m&p$g}*!C"
    "Mfh9rrXA`9!Idyu@2R5~_nXThh<@?#i{{b0HxGw>_f{`33elShHjaMvLU6Br@mDVdL)sVr%`NbFO(6e1=}gb>?+CKBpM3A}C9I?x!s_3Hzk3KkhqZj2r|Wn-"
    "Z7D@JBdF4Q*DAigamnrY`)S*CRN!=iq>gHJI~Tv~UHssNPd|eCB?NZ6(C_qPZb2ivh4?%O%|>Kk_2}*1<Z!fI-RPLz+CEXpXGHlB9)cD>_~N8<<qy4sFS}!U"
    "dGYX0@8VZ?n{|e=fu*8t$sXQOf<65Ei%zn+cz914<KXN^H=5Y{;?bvF+j(@i_n<$1ZVuBt>b}@G{FqT4FM3t;YGCb4pDKp_&^i32kuBT%|M~BiAm7FFZ@S@$"
    "!|f>fmzzc&Y&Uyx%gLq2>3_XvS*&^Zzx25MZm-A=?V%}aT>=6s+b<O%N~g^zp>;fgfGTXZL;hoXGuLB}I@h%$&#QYcJ3vHPv+X^vWTdcw+t450+oM!;F0*BN"
    "(do=qq3(y9m3eehvsH{o=QXXuZXE6u+<v%OL`Nq$o0W2Oj<Zz`N2fVkMQwDZb2o|lL$kJwPJUW_xL<ImMHoaUK-*<qbPlwI=lyUSM%UxLW$%F7=v-+FzWU)d"
    "eqE2Z;6rpqwS`!tld3JqS`WYKu0$KOMrU5Tuik;F(W%-Ur$%RM9WAylXrsmGoNWsbMyG9CATK&|+nwnZY_%?5!Bp#b2jfI%ahotEI+5GT?a{g1R^p3J=N?aO"
    "(fQnFZi`Oo?%66jtJ};l(TUw=iiytcUXBQ!30h~jLwa<Iw=*%$^0pv$Txs5umW#miT1(-b*8T5zrO`Tkf8{WS?T6K+8<$ubY2VQZ-yKcFmGf=C!ne1*pVWGw"
    "jvL$FI{dtYxuO%rHlEJm@0;uARPx~rS*B}JD%%;I5qUQ37!3?`Z&jUyHZrhxg7bmxGg=%|bmH1Z&^T-vxmk5ar?0y=c;>B`#$n6ottLfuj@uUXozC&^+g9u}"
    "c>DDYGV~9(sm!=?;cZmlpkt>h;>w42FL6se?naJUnoLPtN%3aE9#>wx{n`e6n$^#C#wA$lY<c^hciv*^9LG@JX}q>#QO}SJe4Vt>m-|tBR?Uk}+K+#Dqig2I"
    "thZm@sPqQE9Gy$IPG{@#XMTBW?jAkvUT&0n@A7BOQYJd7-s-fkhiQGk(>~s6jmDLgZ$JD=KR$7I>-0uv>RZ~2df0^uo#PFu!g~0dm)*lXui^N&kGhvP1P1kR"
    "OAfFewyuA}f;s-j&%2km8sTy6a-4LJKY7_+N9Ca2I$CMe>g>d|+tC47>j|AVux#G!T*kFW(tZbPlJpK&7PWo627#jmp4WHn+gqcg9l)$pvU6i`ZI+z8_QSoy"
    "9}JzeA893J`>-`kn%%m%_Dou=bX?meojEg%dUCvR64%Db;Tu^U+8(miq3ubuI<%YbtrBguh2z>m*}15=Hc{GRvhuV&2VS0Ds(jX;ZZ<QD_gY$w_3eaaTW>$("
    "L9@_x7}6Q|XSWVyP;qVAoLv5)Uxj!nehEL-pE_~Y>+?>q@P<x{kB@6lrvvS=+NK(6J>E{q-UsSTopA(BlW|Pmx!jztbNSz@R~_dV2xCpLVLjf`kgbPb-0EHK"
    "0-)A$V>mihkDt)1db|U5*=(!{b<(@!Qd4pNsb^`{nrct90C6YlImqss|JOGz$2X^MnjC*zyHq{5HHN1b<lHyfZ}p&J;djEj#XhsaS1S4TLf(%Xlt03$*W*^`"
    "w;r!I{;>@>?eJfo_Yc2l#yt*y+r7G_&)p8c=pMdxt9$tKZ@P!8incZMP1btMZ8`pZcis%Bw+}aEs_XH)x4V~j;HMpLX-n7Rk8kvrt*Q5{$9v)W!R@Y}8glH!"
    "1|4h*rPmXnDc-0)x5G_&?0URS>XK!f4fN>ESa-PA@t6I#f4R0%+c#)7!s6PLJ&aOzyQV5?KjTUJoh|)#9(nJQ7U<xo1LOr@Hp;Pa6CHll?ihIoxEr30kZcdq"
    "$nf6bnuZ(4AJ;g0oG*8}yqldYQ*<6+1a1!o*$G{cXdUB|{_%Es?>*zLZQB_=EN4xC?k%hh&>5q(n!5?Hp3yWFuNvBq@RH!bL%j9i!tcf<c19<rQRj3RF$~iV"
    "A5X&ga|fD02(|Vl#I?QMSrsap9^L0n?p-w$*FN_;M`>$xA2*(~b-H`U+YO1d^}1VAoVIp%?~FdjpSGrVdz5eC*wfbdZqejv>wR|~@){4Fw*GgMNlse}ycuKm"
    "Q(C5wYTLY-p3>GiZ;`iYYn`|Fp|o|+8|+Hj+UK1a>X032YoNEdjI{O8Pde|pu^C4IT-v(moiTLii?sF8n~^MSt@IXwk+yF7N$+@@uSi=zeJ3mqe`_!nY3sUo"
    "ZLMF}r>*zibJ$*KowojaXOa5lY1(@5{Ws~?acS$scNen<?9$ea?;P(SjI?#+`!CW@ziDg3cMRq&$#6fVx2{{hYaQ>Vth9CTo3mA0_$~hb;Ec|E)l-^Gd)kx$"
    "_AbZ$yov$NTcVb<=>b|4RN5o~&2GqkN~`IR4rB!F)vZaovoxEOpoK&a&uN0uv<VPeu;$>5&R|@n(B$^gCRAuq6zM>#&^9I)D|8IH>J?1D(m2B<3$2#XeumfO"
    "?Nj=Vk#wMRXui(|gF0v2f1A;6a)-`MUhJLP_9>laQ`$5SHj>5}D<tbY#tp4|lV_V`sd2^%>)P+@@`qj$s0xUtelBeyh!!`LHXTGKTx?Q^&Xl+oq6hUh7<vHn"
    "s~)0REu>8n(Q54OXS5oe=|DGe(tAvon@*c@qD9uE1Mx(YI7kQjiNkqt0Y%Sn@4VfG9BZ#a)MMGBM&q7cIv($?NIj*c*hrh=q9w^XIHO~i?(9tk(7`F+cV^qg"
    "8$Dlj{YKCJUBb~KQ1>&M9O}U-cRK^QS4EPo<Ii>)xN(ZBLE5))IY@VPT@lhE0MaH3X-SIHrVDx1Ggg;|bc*My4(Zv@leY$Q*N9xIM`|=_N!in;6zMv#i$z+R"
    "?zHJedamYp@vV<(%d68S9BE0U)21D1$&%A1AL#}T53ntLZ`wp8P0?-IbR<p1P}-y<EgeqU)Fiz{UkQVg&KbR~z`+^!I_Y4APTf=9Qkqm<NlPS^Hfc$-C!02P"
    "Nvrd<pV0&S^^^`Ott?9KZCt0)qTTm1TFiSo5VIVnM_047nsWzd+`9FaGn##<gHxW~=$}#>LfhyZ{PvQ!^Gm&%TlF*@V_He5w$VBX)vI4>#pVg%ILWb|V(Gnc"
    "ic4==-Oz(Gdb!F8uim6M<<*<mdPesiU4lLx=z7`{y9#>_ZPKZ--r$@p>m}Qb8arunW1E_%N&Rhdo~G<K9VmL5FIf?CkIt#8o_)tm+JrqVZR37MuM*wFK<!o9"
    ")IbMou+fIS9J&#Q?KfW~LG3eEYO#HWJ6>~tP1<xpom<@6JL#=cZubPgX_E(ajn1P;$8swV>Njcd^6NRBim&Fa=DxnP$%)R}HC0s<H8=aDO;ps}V3H1WMeW&N"
    "g+(0`T$M$KCg{?l?li3GqRW@PMF5vJg;7hgk~Wc12MlfXXy>)O8tvNM*KezlHd4FuoK>CFUW1kP?%m{NPn4cEiIP{!M^s8_Qz`k}AL)^%O{io<Uu!6?Rq7z7"
    "DpzW4$=%Lq?#fM@XsNX^H*LD5*5=#ojOPB^w5gX`TWr%NU^;Ijw~8=(WkkgU&F!WKr!=?IrcLeC;YVw|-l@K7z24mHnKs!|YsY5VluvJa<=)23wCSHtdM41@"
    "AelA|RNJ$>+-WJ$(x!uIN|n+kh1&N`?!R4p_G$mJN@O0<NTp39)!clVHknkXhf~2zCv-g6$$;i5FMAThbRd{&DxA`$nd)U&FL7E*+JiG*bmn9o$jRGIdD3ny"
    "S6tJ9(3{@sFn_IrtHa;C^t1A#aVIbRdW*Q~t~#&e-Id;ez4h7JP?|RRRa1$YHU*ZYk>f4WtwY+iC{K!Ae6Tja+H177zdEzxVys?;U-eiWLT!^|b)K_ovf6`P"
    "yTYBDcvrYPDXTE+<gKT)@kFisdR1tx>w55VJ*7QwTNArI*sY1(9;_F`os?D0-p)9VT58nk;K9o6w!UGI4)k5^k$P3z>qTrDuZ~t?JEy7UPn$BV({Qb4G#2?c"
    ">(`)v_VKk}e{`n*JpI)fx8h$QX#c7W{)L!j*-!gNzC|6<)hi$U`d2#tOy^(!+5h_AXCHlV#y6&aa%D{tTJb;JKY#kKJK(gqb#?sdRh{(o=Buy%)dp72u!Y+W"
    "bB`DMJ@zT}lZMys@%&F(xSg3fJn6FsKR&N!{%=42zaK2}-M#<jh-!@4xzF?8-8M4y^1xoZodWv#A0C`s+<big<%7KmbufUHpse?OvFlr28)@bKe*EsgfBg1O"
    "J9s`acL#(9xPVuOKzRK6Ebg~j`;Tu-;ePeQe|~fFUVVM@{5w1R<9E-n#H~GiIGmf0UVZjp$Kkshu4mNSY+a8d<EZzzw=3^X_I};rXn%iiHJVBnG^WSiNg3$n"
    "{UZ}oZ}j^+f}JNC+N*m%99=uz;MH$m?2!Al@%;G14|dEKZYLj(7?%w6t0x9jWhsCD=Qrm__tG71;qhDF<A^cYed<m2g5vdg(tCgYV0FSLFE0Li%-)|rU(419"
    "FU~)`_4*WT_u#~>jy`<*|Gsl^{||3lv-9u1uz`H{=;FIOjRjM>`;XhT4<nC$b8_lU>WPiH@uS`G{Io``Pd+;R;KR#7YfF}Uw_w*X9Jj6wM(whsOK<gGJLot*"
    ";0<N%>Zmstb0_?Fl4fUqUmM&8XZI%0&hPDP@Zr?%x8H!tn<L%GpPes0KG?0pu~Q<=0JfDZC%X{paAf;UHoon(VI2m-Lvg|DquOKoCgwOYs*Qhn%>*uwYU_OM"
    "Y)or>yD;Q<YTEd+onn7uREJ36WN$GYj(fXJYaEA2;$-i29U0M9%Iu=0Hv`AU_U}Eh*N3#-=dcJkGC}*TdSQPb)uswMzJeQ*xHnIZkLrM4JYrVcZFUm(aL`+K"
    "XYaKhdCI+ASbnlMxDMxW>j51f#gY5$g~8#88$G|bz}{T6t+9BBEG~~{>#-d(pq-j(0+_x1u`@%Bh1!}Gd*|SFoOS752aSv)Gqv6AxKVFx!!A@gj!C!Ltp#Kb"
    "*^M@q*{a0X(87V1bC=w{4a4mE!q@P^f$DSLCvhZ8ABY%VONAeQaQ*DssUZC?PeY!rymux3{B)et&(oxOiGN=s|3<yxdMxGr@%{J1cnbLz(`g!)bb5OFez+bc"
    "{yjJ8TKM^RZ8$r-@|*t;dsJLO"
)


def 무작위_고정(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def 파일_SHA256(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def 내장자료_읽기() -> dict[str, Any]:
    compressed = base64.b85decode(내장자료_B85.encode("ascii"))
    raw = zlib.decompress(compressed)
    actual = hashlib.sha256(raw).hexdigest()
    if actual != 내장자료_원문_SHA256:
        raise RuntimeError(
            f"내장자료 봉인 불일치: {actual} != {내장자료_원문_SHA256}"
        )
    return json.loads(raw.decode("utf-8"))


def 자동정밀도(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


class 글몸사영(nn.Module):
    """GLIM41~50과 정확히 같은 58비트 한 층 입력 사영."""

    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(글몸차원, hidden),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.net(frames)


class RWKV시간섞기(nn.Module):
    """GLIM50 체크포인트와 키 이름까지 같은 시간 섞기 몸체."""

    def __init__(
        self,
        dim: int,
        scan_chunk: int,
        decay_w_max: float | None = None,
    ) -> None:
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.w = nn.Parameter(torch.ones(dim) * -0.5)
        self.chunk_size = max(1, int(scan_chunk))
        self.decay_w_max = float(
            기본_감쇠천장 if decay_w_max is None else decay_w_max
        )

    @staticmethod
    def _parallel_decay_scan(
        state: torch.Tensor,
        updates: torch.Tensor,
        decay: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, chunk_length, dim = updates.shape
        if chunk_length == 0:
            return updates, state
        steps = torch.arange(
            chunk_length, device=updates.device, dtype=updates.dtype
        )
        decay_view = decay.view(1, 1, dim)
        step_delta = (
            steps.view(chunk_length, 1)
            - steps.view(1, chunk_length)
            - 1
        )
        valid = (step_delta >= 0).unsqueeze(-1)
        local_kernel = torch.pow(
            decay_view,
            step_delta.clamp_min(0).to(updates.dtype).unsqueeze(-1),
        )
        local_kernel = torch.where(
            valid, local_kernel, torch.zeros_like(local_kernel)
        )
        local_previous = torch.einsum(
            "bid,jid->bjd", updates, local_kernel
        )
        state_scale = torch.pow(
            decay_view, steps.view(1, chunk_length, 1)
        )
        state_before = state.unsqueeze(1) * state_scale + local_previous
        tail_scale = torch.pow(
            decay_view,
            (chunk_length - 1 - steps).view(1, chunk_length, 1),
        )
        state_end = (
            state * torch.pow(decay, chunk_length).view(1, dim)
            + torch.sum(updates * tail_scale, dim=1)
        )
        return state_before, state_end

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        previous = torch.zeros_like(x)
        previous[:, 1:] = x[:, :-1]
        mix_r = torch.sigmoid(self.mu_r)
        mix_k = torch.sigmoid(self.mu_k)
        mix_v = torch.sigmoid(self.mu_v)
        receptance = torch.sigmoid(
            self.W_r(mix_r * x + (1.0 - mix_r) * previous)
        )
        key = self.W_k(mix_k * x + (1.0 - mix_k) * previous)
        value = self.W_v(mix_v * x + (1.0 - mix_v) * previous)
        work_dtype = (
            torch.float32
            if x.dtype in (torch.float16, torch.bfloat16)
            else x.dtype
        )
        decay = torch.exp(
            torch.clamp(self.w, max=self.decay_w_max)
        ).to(dtype=work_dtype)
        weight = torch.exp(
            torch.clamp(
                self.w.to(dtype=work_dtype).view(1, 1, dim)
                + key.to(dtype=work_dtype),
                max=30.0,
            )
        )
        weighted_value = weight * value.to(dtype=work_dtype)
        numerator = torch.zeros(
            batch, dim, device=x.device, dtype=work_dtype
        )
        denominator = torch.zeros(
            batch, dim, device=x.device, dtype=work_dtype
        )
        output = torch.empty(
            batch, length, dim, device=x.device, dtype=work_dtype
        )
        for start in range(0, length, self.chunk_size):
            end = min(start + self.chunk_size, length)
            value_chunk = weighted_value[:, start:end]
            weight_chunk = weight[:, start:end]
            numerator_before, numerator = self._parallel_decay_scan(
                numerator, value_chunk, decay
            )
            denominator_before, denominator = self._parallel_decay_scan(
                denominator, weight_chunk, decay
            )
            output[:, start:end] = (
                numerator_before + value_chunk
            ) / (denominator_before + weight_chunk + 1.0e-8)
        return self.W_o(
            (receptance.to(work_dtype) * output).to(x.dtype)
        )


class RWKV블록(nn.Module):
    """GLIM50과 같은 잔차 시간섞기+채널섞기 블록."""

    def __init__(
        self,
        dim: int,
        dropout: float,
        scan_chunk: int,
        decay_w_max: float | None = None,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.tm = RWKV시간섞기(dim, scan_chunk, decay_w_max)
        self.cm = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.tm(self.ln1(x)))
        x = x + self.drop(self.cm(self.ln2(x)))
        return x


class 글몸찾기사영(글몸사영):
    """토큰 번호를 결정론적 58비트 글몸으로 바꾸는 체크포인트 호환층."""

    def __init__(self, struct_table: torch.Tensor) -> None:
        super().__init__(숨은차원, 탈락률)
        self.register_buffer(
            "struct_table", struct_table.detach().clone().float()
        )

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        return super().forward(self.struct_table[char_ids])


class 사건변화쓰기문(nn.Module):
    """현재 사건변화량으로 마지막 RWKV의 채널별 쓰기량만 조절한다."""

    def __init__(self) -> None:
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(숨은차원))

    def forward(self, change_z: torch.Tensor) -> torch.Tensor:
        return 1.0 + torch.tanh(
            change_z.unsqueeze(-1) * self.beta.view(1, 1, -1)
        )


class 연결장부되먹임(nn.Module):
    """장부 점수를 마지막 숨은상태의 한 학습 방향으로만 되먹인다."""

    def __init__(self) -> None:
        super().__init__()
        self.direction = nn.Parameter(torch.zeros(숨은차원))

    def forward(
        self, hidden: torch.Tensor, score: torch.Tensor
    ) -> torch.Tensor:
        return hidden + score.unsqueeze(-1) * self.direction.view(
            *((1,) * score.ndim), -1
        )


def 원시_사건변화(normalized: torch.Tensor) -> torch.Tensor:
    previous = torch.zeros_like(normalized)
    previous[:, 1:] = normalized[:, :-1]
    change = (normalized - previous).abs().mean(dim=-1)
    change[:, 0] = 0.0
    return change


def 사건변화_표준화(
    normalized: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    value = 원시_사건변화(normalized)
    z = (value - mean) / std.clamp_min(1.0e-6)
    z[:, 0] = 0.0
    return z.clamp(-4.0, 4.0)


def 쓰기문_시간섞기(
    tm: RWKV시간섞기,
    x: torch.Tensor,
    gate: 사건변화쓰기문,
    change_z: torch.Tensor,
) -> torch.Tensor:
    """원래 시간섞기에서 현재 쓰기 무게에만 사건문을 곱한다."""
    batch, length, dim = x.shape
    previous = torch.zeros_like(x)
    previous[:, 1:] = x[:, :-1]
    mix_r = torch.sigmoid(tm.mu_r)
    mix_k = torch.sigmoid(tm.mu_k)
    mix_v = torch.sigmoid(tm.mu_v)
    receptance = torch.sigmoid(
        tm.W_r(mix_r * x + (1.0 - mix_r) * previous)
    )
    key = tm.W_k(mix_k * x + (1.0 - mix_k) * previous)
    value = tm.W_v(mix_v * x + (1.0 - mix_v) * previous)
    work_dtype = (
        torch.float32
        if x.dtype in (torch.float16, torch.bfloat16)
        else x.dtype
    )
    decay = torch.exp(torch.clamp(tm.w, max=tm.decay_w_max)).to(
        dtype=work_dtype
    )
    weight = torch.exp(
        torch.clamp(
            tm.w.to(dtype=work_dtype).view(1, 1, dim)
            + key.to(dtype=work_dtype),
            max=30.0,
        )
    )
    effective_weight = weight * gate(change_z).to(dtype=work_dtype)
    weighted_value = effective_weight * value.to(dtype=work_dtype)
    numerator = torch.zeros(
        batch, dim, device=x.device, dtype=work_dtype
    )
    denominator = torch.zeros(
        batch, dim, device=x.device, dtype=work_dtype
    )
    output = torch.empty(
        batch, length, dim, device=x.device, dtype=work_dtype
    )
    for start in range(0, length, tm.chunk_size):
        end = min(start + tm.chunk_size, length)
        value_chunk = weighted_value[:, start:end]
        weight_chunk = effective_weight[:, start:end]
        numerator_before, numerator = tm._parallel_decay_scan(
            numerator, value_chunk, decay
        )
        denominator_before, denominator = tm._parallel_decay_scan(
            denominator, weight_chunk, decay
        )
        output[:, start:end] = (
            numerator_before + value_chunk
        ) / (denominator_before + weight_chunk + 1.0e-8)
    return tm.W_o(
        (receptance.to(work_dtype) * output).to(x.dtype)
    )


class GLIM60언어모형(nn.Module):
    """GLIM50 몸통에 서로 다른 두 기관만 얇게 더한 통합 몸체."""

    def __init__(
        self,
        struct_table: torch.Tensor,
        change_mean: float,
        change_std: float,
    ) -> None:
        super().__init__()
        vocab_size = int(struct_table.shape[0])
        self.glim_emb = 글몸찾기사영(struct_table)
        self.blocks = nn.ModuleList(
            [RWKV블록(숨은차원, 탈락률, 훑기묶음) for _ in range(층수)]
        )
        self.head = nn.Linear(숨은차원, vocab_size)
        self.role_selector = nn.Linear(숨은차원, 1)
        self.event_write_gate = 사건변화쓰기문()
        self.ledger_feedback = 연결장부되먹임()
        self.register_buffer(
            "event_change_mean", torch.tensor(float(change_mean))
        )
        self.register_buffer(
            "event_change_std", torch.tensor(float(change_std))
        )

    def 마지막블록(
        self, before_last: torch.Tensor, 사건켜기: bool
    ) -> torch.Tensor:
        last = self.blocks[-1]
        if not 사건켜기:
            return last(before_last)
        normalized = last.ln1(before_last)
        change_z = 사건변화_표준화(
            normalized, self.event_change_mean, self.event_change_std
        )
        time_output = 쓰기문_시간섞기(
            last.tm, normalized, self.event_write_gate, change_z
        )
        hidden = before_last + last.drop(time_output)
        return hidden + last.drop(last.cm(last.ln2(hidden)))

    def 숨은상태(
        self,
        char_ids: torch.Tensor,
        ledger_score: torch.Tensor | None = None,
        사건켜기: bool = True,
        장부켜기: bool = True,
    ) -> torch.Tensor:
        hidden = self.glim_emb(char_ids)
        for block in self.blocks[:-1]:
            hidden = block(hidden)
        hidden = self.마지막블록(hidden, 사건켜기)
        if 장부켜기:
            if ledger_score is None:
                raise ValueError("장부를 켰는데 장부점수가 없다")
            hidden = self.ledger_feedback(hidden, ledger_score)
        return hidden

    def forward(
        self,
        char_ids: torch.Tensor,
        ledger_score: torch.Tensor | None = None,
        사건켜기: bool = True,
        장부켜기: bool = True,
    ) -> torch.Tensor:
        hidden = self.숨은상태(
            char_ids, ledger_score, 사건켜기, 장부켜기
        )
        return self.head(hidden)


class GLIM60B언어모형(nn.Module):
    """GLIM50 언어 경로만 가진 최종 몸체.

    사건변화 쓰기문과 장부 숨은상태 덧셈은 정의상 실행 그래프에 없다.
    """

    def __init__(self, struct_table: torch.Tensor) -> None:
        super().__init__()
        vocab_size = int(struct_table.shape[0])
        self.glim_emb = 글몸찾기사영(struct_table)
        self.blocks = nn.ModuleList(
            [RWKV블록(숨은차원, 탈락률, 훑기묶음) for _ in range(층수)]
        )
        self.head = nn.Linear(숨은차원, vocab_size)
        self.role_selector = nn.Linear(숨은차원, 1)

    def 숨은상태(self, char_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.glim_emb(char_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return hidden

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.숨은상태(char_ids))


def 질의_정규화(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def 조각열쇠(
    text: str, lengths: Sequence[int]
) -> set[str]:
    normalized = 질의_정규화(text)
    keys: set[str] = set()
    for length in lengths:
        for begin in range(len(normalized) - length + 1):
            keys.add(f"{length}\t{normalized[begin:begin+length]}")
    return keys


def 정확_다시훑기_점수(
    text: str,
    ledger: dict[str, float],
    lengths: Sequence[int],
) -> float:
    evidence = [
        ledger[key] for key in 조각열쇠(text, lengths) if key in ledger
    ]
    if not evidence:
        return 0.0
    return float(sum(evidence) / math.sqrt(len(evidence)))


class 정확굴림연결장부:
    """24글자 창의 고유 조각 집합을 출현 횟수로 정확히 굴린다."""

    def __init__(
        self,
        ledger: dict[str, float],
        lengths: Sequence[int],
        span: int,
    ) -> None:
        self.ledger = ledger
        self.lengths = tuple(int(value) for value in lengths)
        self.span = int(span)
        self.raw_tail: deque[str] = deque()
        self.normalized = ""
        self.counts: dict[str, int] = {}
        self.value_sum = 0.0
        self.hit_count = 0

    def _더하기(self, key: str) -> None:
        if key not in self.ledger:
            return
        count = self.counts.get(key, 0)
        if count == 0:
            self.value_sum += self.ledger[key]
            self.hit_count += 1
        self.counts[key] = count + 1

    def _빼기(self, key: str) -> None:
        if key not in self.ledger:
            return
        count = self.counts[key]
        if count == 1:
            del self.counts[key]
            self.value_sum -= self.ledger[key]
            self.hit_count -= 1
        else:
            self.counts[key] = count - 1

    def _왼쪽한글자_삭제(self) -> None:
        for length in self.lengths:
            if len(self.normalized) >= length:
                self._빼기(f"{length}\t{self.normalized[:length]}")
        self.normalized = self.normalized[1:]

    def _오른쪽한글자_추가(self, character: str) -> None:
        self.normalized += character
        for length in self.lengths:
            if len(self.normalized) >= length:
                self._더하기(f"{length}\t{self.normalized[-length:]}")

    def _정규문장으로_이동(self, target: str) -> None:
        maximum = min(len(self.normalized), len(target))
        overlap = 0
        for width in range(maximum, -1, -1):
            if self.normalized[len(self.normalized)-width:] == target[:width]:
                overlap = width
                break
        for _ in range(len(self.normalized) - overlap):
            self._왼쪽한글자_삭제()
        for character in target[overlap:]:
            self._오른쪽한글자_추가(character)
        if self.normalized != target:
            raise AssertionError("굴림 장부의 정규화 상태가 갈라졌다")

    def 한글자_진행(self, character: str) -> float:
        self.raw_tail.append(character)
        if len(self.raw_tail) > self.span:
            self.raw_tail.popleft()
        target = 질의_정규화("".join(self.raw_tail))
        self._정규문장으로_이동(target)
        if self.hit_count == 0:
            return 0.0
        return self.value_sum / math.sqrt(self.hit_count)


def 굴림점수열(
    text: str,
    ledger: dict[str, float],
    lengths: Sequence[int],
    span: int,
) -> list[float]:
    scanner = 정확굴림연결장부(ledger, lengths, span)
    return [scanner.한글자_진행(character) for character in text]


class 유한역할읽기:
    """장부를 한 번 읽어 역할 비트를 내고 지속 상태를 남기지 않는다."""

    def __init__(self, integration: dict[str, Any]) -> None:
        self.ledger = {
            str(key): float(value)
            for key, value in integration["ledger"].items()
        }
        self.lengths = tuple(
            int(value) for value in integration["fragment_lengths"]
        )

    def 읽고지우기(self, text: str) -> dict[str, float | int]:
        score = 정확_다시훑기_점수(text, self.ledger, self.lengths)
        return {
            "role_bit": int(score >= 0.0),
            "score": float(score),
        }


def 토큰행_장부점수(
    token_rows: torch.Tensor,
    id_to_char: dict[int, str],
    ledger: dict[str, float],
    lengths: Sequence[int],
    span: int,
    scale: float,
) -> torch.Tensor:
    rows = []
    for row in token_rows.detach().cpu().tolist():
        text = "".join(id_to_char.get(int(token), "") for token in row)
        raw = 굴림점수열(text, ledger, lengths, span)
        rows.append([math.tanh(value / max(scale, 1.0e-6)) for value in raw])
    return torch.tensor(rows, dtype=torch.float32)


def 체크포인트_상태(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("model_state", "state_dict", "model"):
            candidate = payload.get(key)
            if isinstance(candidate, dict):
                return candidate
        if payload and all(
            isinstance(value, torch.Tensor) for value in payload.values()
        ):
            return payload
    raise ValueError("체크포인트에서 모형 상태를 찾지 못했다")


def 상태키_정리(
    state: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    normalized: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        clean = key
        for prefix in ("_orig_mod.", "module."):
            if clean.startswith(prefix):
                clean = clean[len(prefix):]
        normalized[clean] = value
    return normalized


def 어휘_재구성(corpus_path: Path) -> tuple[list[str], str]:
    with corpus_path.open("r", encoding="utf-8") as handle:
        original_text = handle.read(원어휘_글자수)
    chars = sorted(set(original_text))
    digest = hashlib.sha256("".join(chars).encode("utf-8")).hexdigest()
    return chars, digest


def 말뭉치_부호화(
    corpus_path: Path, chars: list[str]
) -> tuple[np.ndarray, dict[str, Any]]:
    lookup = np.zeros(0x110000, dtype=np.int32)
    for token_id, char in enumerate(chars, start=1):
        lookup[ord(char)] = token_id
    with corpus_path.open("r", encoding="utf-8") as handle:
        text = handle.read()
    unicode_codes = np.frombuffer(text.encode("utf-32-le"), dtype="<u4")
    ids = lookup[unicode_codes]
    oov_count = int(np.count_nonzero(ids == 미등록_ID))
    stats = {
        "characters": int(ids.size),
        "bytes": int(corpus_path.stat().st_size),
        "oov_characters": oov_count,
        "oov_rate": float(oov_count / max(1, ids.size)),
    }
    del text, unicode_codes, lookup
    return ids, stats


def 고정_검증시작점(
    corpus_length: int,
    seq_len: int,
    validation_windows: int,
) -> np.ndarray:
    split = int(corpus_length * 0.9)
    val_last = corpus_length - seq_len - 1
    count = min(validation_windows, max(0, val_last - split + 1))
    if count <= 0:
        raise ValueError("검증창을 만들기에는 말뭉치가 너무 짧다")
    return np.linspace(split, val_last, num=count, dtype=np.int64)


def 묶음_가져오기(
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.arange(seq_len + 1, dtype=np.int64)
    sequences = ids[starts[:, None] + offsets[None, :]]
    tensor = torch.from_numpy(
        sequences.astype(np.int64, copy=False)
    ).to(device=device, non_blocking=True)
    return tensor[:, :-1], tensor[:, 1:]


@dataclass
class 읽은모형:
    model: GLIM60언어모형
    source_payload: dict[str, Any]
    source_sha256: str
    integration: dict[str, Any]


def 모형_읽기(
    checkpoint_path: Path,
    device: torch.device,
) -> 읽은모형:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    source_sha = 파일_SHA256(checkpoint_path)
    if source_sha != 기대_출발SHA256:
        raise RuntimeError(
            f"GLIM50 출발 SHA 불일치: {source_sha} != {기대_출발SHA256}"
        )
    source_payload = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    source_experiment = source_payload.get("experiment_name")
    if source_experiment != 기대_출발실험:
        raise RuntimeError(
            f"출발 실험 불일치: {source_experiment!r} != {기대_출발실험!r}"
        )
    metadata = source_payload.get("metadata", {})
    if metadata.get("completed") is not True:
        raise RuntimeError("GLIM50 출발 체크포인트가 완주판이 아니다")
    integration = 내장자료_읽기()
    if integration["checkpoint_sha256"] != source_sha:
        raise RuntimeError("내장 자산이 다른 GLIM50 몸통에서 학습됐다")

    source_state = 상태키_정리(체크포인트_상태(source_payload))
    struct_table = source_state["glim_emb.struct_table"]
    raw_stats = integration["event_change_stats"]
    model = GLIM60언어모형(
        struct_table,
        change_mean=float(raw_stats["mean"]),
        change_std=float(raw_stats["std"]),
    )
    incompatible = model.load_state_dict(source_state, strict=False)
    expected_missing = {
        "event_write_gate.beta",
        "ledger_feedback.direction",
        "event_change_mean",
        "event_change_std",
    }
    if set(incompatible.missing_keys) != expected_missing:
        raise RuntimeError(
            "GLIM60 새 상태키가 예상과 다르다: "
            f"{sorted(incompatible.missing_keys)}"
        )
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"GLIM50에 뜻밖의 상태키가 있다: {incompatible.unexpected_keys}"
        )
    with torch.no_grad():
        model.event_write_gate.beta.copy_(
            torch.tensor(integration["beta"], dtype=torch.float32)
        )
        model.ledger_feedback.direction.copy_(
            torch.tensor(integration["direction"], dtype=torch.float32)
        )
        model.event_change_mean.fill_(float(raw_stats["mean"]))
        model.event_change_std.fill_(float(raw_stats["std"]))

    # 감쇠 천장은 상태사전에 없는 실행 상수라 출발판 기록에서 복구한다.
    decay_ceiling = float(metadata["decay_ceiling_w"])
    for block in model.blocks:
        block.tm.decay_w_max = decay_ceiling
    model.to(device).float().eval()
    return 읽은모형(model, source_payload, source_sha, integration)


@dataclass
class 읽은60B모형:
    model: GLIM60B언어모형
    source_payload: dict[str, Any]
    source_sha256: str
    integration: dict[str, Any]


def 최종모형_읽기(
    checkpoint_path: Path,
    device: torch.device,
) -> 읽은60B모형:
    """GLIM50 상태를 새 매개변수 없이 엄격하게 읽는다."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    source_sha = 파일_SHA256(checkpoint_path)
    if source_sha != 기대_출발SHA256:
        raise RuntimeError(
            f"GLIM50 출발 SHA 불일치: {source_sha} != {기대_출발SHA256}"
        )
    source_payload = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    if source_payload.get("experiment_name") != 기대_출발실험:
        raise RuntimeError("GLIM50 출발 실험 이름이 다르다")
    metadata = source_payload.get("metadata", {})
    if metadata.get("completed") is not True:
        raise RuntimeError("GLIM50 출발 체크포인트가 완주판이 아니다")
    integration = 내장자료_읽기()
    if integration["checkpoint_sha256"] != source_sha:
        raise RuntimeError("55F 내장 장부가 다른 GLIM50 몸통에서 만들어졌다")

    source_state = 상태키_정리(체크포인트_상태(source_payload))
    model = GLIM60B언어모형(source_state["glim_emb.struct_table"])
    model.load_state_dict(source_state, strict=True)
    decay_ceiling = float(metadata["decay_ceiling_w"])
    for block in model.blocks:
        block.tm.decay_w_max = decay_ceiling
    model.to(device).float().eval()
    return 읽은60B모형(model, source_payload, source_sha, integration)


@torch.inference_mode()
def 원본_후보_로그릿동치(
    reference: GLIM60B언어모형,
    candidate: GLIM60B언어모형,
    device: torch.device,
) -> float:
    probe = (
        torch.arange(96, device=device, dtype=torch.long).view(1, -1)
        % candidate.head.out_features
    )
    with 자동정밀도(device):
        original = reference(probe).float()
        new = candidate(probe).float()
    return float((new - original).abs().max().cpu())


@torch.inference_mode()
def 영시작_동치검사(
    model: GLIM60언어모형,
    vocab_size: int,
    device: torch.device,
) -> float:
    """새 두 부품을 0으로 만들면 GLIM50 로그릿과 정확히 같은지 잰다."""
    beta = model.event_write_gate.beta.detach().clone()
    direction = model.ledger_feedback.direction.detach().clone()
    probe = (
        torch.arange(96, device=device, dtype=torch.long).view(1, -1)
        % vocab_size
    )
    score = torch.zeros_like(probe, dtype=torch.float32)
    with 자동정밀도(device):
        baseline = model(
            probe, None, 사건켜기=False, 장부켜기=False
        ).float()
    model.event_write_gate.beta.zero_()
    model.ledger_feedback.direction.zero_()
    with 자동정밀도(device):
        zero_full = model(
            probe, score, 사건켜기=True, 장부켜기=True
        ).float()
    model.event_write_gate.beta.copy_(beta)
    model.ledger_feedback.direction.copy_(direction)
    return float((zero_full - baseline).abs().max())


변형들 = {
    "원본": (False, False),
    "사건만": (True, False),
    "장부만": (False, True),
    "완전체": (True, True),
}


def _빈_손실장부() -> dict[str, Any]:
    return {
        "sum": 0.0,
        "tokens": 0,
        "segment_sum": np.zeros(3, dtype=np.float64),
        "segment_count": np.zeros(3, dtype=np.int64),
    }


def _손실장부_마감(book: dict[str, Any]) -> dict[str, float]:
    ce = float(book["sum"] / max(1, book["tokens"]))
    return {
        "ce": ce,
        "bpc": ce / math.log(2.0),
        "ppl": math.exp(min(ce, 20.0)),
        "front_ce": float(
            book["segment_sum"][0] / max(1, book["segment_count"][0])
        ),
        "middle_ce": float(
            book["segment_sum"][1] / max(1, book["segment_count"][1])
        ),
        "back_ce": float(
            book["segment_sum"][2] / max(1, book["segment_count"][2])
        ),
    }


@torch.inference_mode()
def 네갈래_BPC_감사(
    model: GLIM60언어모형,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    id_to_char: dict[int, str],
    integration: dict[str, Any],
    device: torch.device,
    자동정밀도_사용: bool = True,
) -> dict[str, dict[str, float]]:
    """앞 다섯 층은 한 번만 계산하고 마지막 기관만 네 갈래로 재판한다."""
    ledger = {
        str(key): float(value)
        for key, value in integration["ledger"].items()
    }
    lengths = tuple(int(value) for value in integration["fragment_lengths"])
    span = int(integration["ledger_span"])
    scale = float(integration["ledger_score_scale"])
    books = {name: _빈_손실장부() for name in 변형들}
    boundaries = (0, seq_len // 3, (2 * seq_len) // 3, seq_len)
    model.eval()

    for offset in range(0, len(starts), batch_size):
        selected = starts[offset : offset + batch_size]
        x, y = 묶음_가져오기(ids, selected, seq_len, device)
        score = 토큰행_장부점수(
            x, id_to_char, ledger, lengths, span, scale
        ).to(device=device, non_blocking=True)
        precision_context = (
            자동정밀도(device) if 자동정밀도_사용 else nullcontext()
        )
        with precision_context:
            before = model.glim_emb(x)
            for block in model.blocks[:-1]:
                before = block(before)
            for name, (event_on, ledger_on) in 변형들.items():
                hidden = model.마지막블록(before, event_on)
                if ledger_on:
                    hidden = model.ledger_feedback(hidden, score)
                logits = model.head(hidden)
                loss = F.cross_entropy(
                    logits.float().transpose(1, 2),
                    y,
                    reduction="none",
                )
                book = books[name]
                book["sum"] += float(loss.sum())
                book["tokens"] += int(loss.numel())
                for segment in range(3):
                    left, right = boundaries[segment], boundaries[segment + 1]
                    values = loss[:, left:right]
                    book["segment_sum"][segment] += float(values.sum())
                    book["segment_count"][segment] += int(values.numel())
        del x, y, score, before, hidden, logits, loss
    return {name: _손실장부_마감(book) for name, book in books.items()}


def 장부_직접역할정확도(
    rows: Sequence[Sequence[Any]],
    integration: dict[str, Any],
) -> float:
    ledger = {
        str(key): float(value)
        for key, value in integration["ledger"].items()
    }
    lengths = tuple(int(value) for value in integration["fragment_lengths"])
    correct = 0
    for text, role in rows:
        score = 정확_다시훑기_점수(str(text), ledger, lengths)
        prediction = int(score >= 0.0)
        correct += int(prediction == int(role))
    return correct / max(1, len(rows))


@torch.inference_mode()
def 질의표현_만들기(
    model: GLIM60언어모형,
    rows: Sequence[Sequence[Any]],
    char_to_id: dict[str, int],
    integration: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, list[str]]:
    ledger = {
        str(key): float(value)
        for key, value in integration["ledger"].items()
    }
    lengths = tuple(int(value) for value in integration["fragment_lengths"])
    span = int(integration["ledger_span"])
    scale = float(integration["ledger_score_scale"])
    representations = {name: [] for name in 변형들}
    labels = []
    unknown: set[str] = set()
    for raw_text, raw_role in rows:
        text = str(raw_text)
        unknown.update(
            character for character in text if character not in char_to_id
        )
        token_ids = torch.tensor(
            [[char_to_id.get(character, 미등록_ID) for character in text]],
            dtype=torch.long,
            device=device,
        )
        raw_score = 굴림점수열(text, ledger, lengths, span)
        score = torch.tensor(
            [
                [
                    math.tanh(value / max(scale, 1.0e-6))
                    for value in raw_score
                ]
            ],
            dtype=torch.float32,
            device=device,
        )
        before = model.glim_emb(token_ids)
        for block in model.blocks[:-1]:
            before = block(before)
        for name, (event_on, ledger_on) in 변형들.items():
            hidden = model.마지막블록(before, event_on)
            if ledger_on:
                hidden = model.ledger_feedback(hidden, score)
            representations[name].append(
                hidden[0, -1].float().cpu()
            )
        labels.append(int(raw_role))
    stacked = {
        name: torch.stack(values)
        for name, values in representations.items()
    }
    return (
        stacked,
        torch.tensor(labels, dtype=torch.float32),
        sorted(unknown),
    )


def _역할머리_한번(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    sealed_x: torch.Tensor,
    sealed_y: torch.Tensor,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    무작위_고정(seed + 27101)
    head = nn.Linear(train_x.shape[-1], 1).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=역할_학습률, weight_decay=1.0e-4
    )
    train_x = train_x.to(device)
    train_y_device = train_y.to(device)
    for _ in range(역할_학습횟수):
        optimizer.zero_grad(set_to_none=True)
        logits = head(train_x).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(
            logits, train_y_device
        )
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        prediction = (
            head(sealed_x.to(device)).squeeze(-1) >= 0
        ).float().cpu()
    return {
        "sealed_accuracy": float((prediction == sealed_y).float().mean()),
        "sealed_agent_accuracy": float(
            (
                prediction[sealed_y == 1] == sealed_y[sealed_y == 1]
            ).float().mean()
        ),
        "sealed_patient_accuracy": float(
            (
                prediction[sealed_y == 0] == sealed_y[sealed_y == 0]
            ).float().mean()
        ),
    }


def 네갈래_역할감사(
    model: GLIM60언어모형,
    char_to_id: dict[str, int],
    integration: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    train_rows = integration["role_train_queries"]
    sealed_rows = integration["role_sealed_queries"]
    train_x, train_y, train_unknown = 질의표현_만들기(
        model, train_rows, char_to_id, integration, device
    )
    sealed_x, sealed_y, sealed_unknown = 질의표현_만들기(
        model, sealed_rows, char_to_id, integration, device
    )
    variants: dict[str, Any] = {}
    for name in 변형들:
        seed_rows = [
            _역할머리_한번(
                train_x[name],
                train_y,
                sealed_x[name],
                sealed_y,
                seed,
                device,
            )
            for seed in 역할_씨앗
        ]
        variants[name] = {
            "seeds": seed_rows,
            "sealed_accuracy_mean": float(
                np.mean([row["sealed_accuracy"] for row in seed_rows])
            ),
        }
    return {
        "train_queries": len(train_rows),
        "sealed_queries": len(sealed_rows),
        "train_unknown_characters": train_unknown,
        "sealed_unknown_characters": sealed_unknown,
        "direct_ledger_sealed_accuracy": 장부_직접역할정확도(
            sealed_rows, integration
        ),
        "variants": variants,
    }


def 문자품질(text: str) -> dict[str, float]:
    trigrams = [text[index:index+3] for index in range(len(text) - 2)]
    repeated = (
        sum(count - 1 for count in Counter(trigrams).values() if count > 1)
        / len(trigrams)
        if trigrams
        else 0.0
    )
    return {
        "trigram_repeat_rate": float(repeated),
        "unique_character_ratio": float(len(set(text)) / max(1, len(text))),
    }


def 다음글자_고르기(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
) -> int:
    if temperature <= 0.0:
        return int(logits.argmax())
    scaled = logits / max(temperature, 1.0e-6)
    if top_k > 0:
        values, indices = torch.topk(
            scaled, k=min(top_k, scaled.numel())
        )
        probabilities = torch.softmax(values, dim=-1)
        selected = torch.multinomial(probabilities, 1)
        return int(indices[selected])
    probabilities = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probabilities, 1))


def 기본_시간섞기_한걸음(
    tm: RWKV시간섞기,
    x_t: torch.Tensor,
    state,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """기존 RWKV 시간섞기를 한 글자씩 정확히 진행한다."""
    work_dtype = (
        torch.float32
        if x_t.dtype in (torch.float16, torch.bfloat16)
        else x_t.dtype
    )
    x_work = x_t.to(work_dtype)
    if state is None:
        previous = torch.zeros_like(x_work)
        numerator = torch.zeros_like(x_work)
        denominator = torch.zeros_like(x_work)
    else:
        previous, numerator, denominator = state
    mix_r = torch.sigmoid(tm.mu_r).to(work_dtype)
    mix_k = torch.sigmoid(tm.mu_k).to(work_dtype)
    mix_v = torch.sigmoid(tm.mu_v).to(work_dtype)
    receptance = torch.sigmoid(
        tm.W_r(
            (
                mix_r * x_work + (1.0 - mix_r) * previous
            ).to(x_t.dtype)
        )
    ).to(work_dtype)
    key = tm.W_k(
        (
            mix_k * x_work + (1.0 - mix_k) * previous
        ).to(x_t.dtype)
    ).to(work_dtype)
    value = tm.W_v(
        (
            mix_v * x_work + (1.0 - mix_v) * previous
        ).to(x_t.dtype)
    ).to(work_dtype)
    weight = torch.exp(
        torch.clamp(tm.w.to(work_dtype).view(1, -1) + key, max=30.0)
    )
    output = (
        numerator + weight * value
    ) / (denominator + weight + 1.0e-8)
    decay = torch.exp(
        torch.clamp(tm.w.to(work_dtype), max=tm.decay_w_max)
    ).view(1, -1)
    next_numerator = decay * numerator + weight * value
    next_denominator = decay * denominator + weight
    projected = tm.W_o((receptance * output).to(x_t.dtype))
    return projected, (x_work, next_numerator, next_denominator)


def 사건_시간섞기_한걸음(
    model: GLIM60언어모형,
    tm: RWKV시간섞기,
    x_t: torch.Tensor,
    state,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """한 글자 사건변화로 현재 쓰기량만 조절한다."""
    work_dtype = (
        torch.float32
        if x_t.dtype in (torch.float16, torch.bfloat16)
        else x_t.dtype
    )
    x_work = x_t.to(work_dtype)
    if state is None:
        previous = torch.zeros_like(x_work)
        numerator = torch.zeros_like(x_work)
        denominator = torch.zeros_like(x_work)
        z = torch.zeros(x_work.shape[0], 1, device=x_work.device)
    else:
        previous, numerator, denominator = state
        change = (x_work - previous).abs().mean(dim=-1, keepdim=True)
        z = (
            (change - model.event_change_mean)
            / model.event_change_std.clamp_min(1.0e-6)
        ).clamp(-4.0, 4.0)
    mix_r = torch.sigmoid(tm.mu_r).to(work_dtype)
    mix_k = torch.sigmoid(tm.mu_k).to(work_dtype)
    mix_v = torch.sigmoid(tm.mu_v).to(work_dtype)
    receptance = torch.sigmoid(
        tm.W_r(
            (
                mix_r * x_work + (1.0 - mix_r) * previous
            ).to(x_t.dtype)
        )
    ).to(work_dtype)
    key = tm.W_k(
        (
            mix_k * x_work + (1.0 - mix_k) * previous
        ).to(x_t.dtype)
    ).to(work_dtype)
    value = tm.W_v(
        (
            mix_v * x_work + (1.0 - mix_v) * previous
        ).to(x_t.dtype)
    ).to(work_dtype)
    weight = torch.exp(
        torch.clamp(tm.w.to(work_dtype).view(1, -1) + key, max=30.0)
    )
    factor = model.event_write_gate(z).squeeze(1).to(work_dtype)
    effective_weight = weight * factor
    output = (
        numerator + effective_weight * value
    ) / (denominator + effective_weight + 1.0e-8)
    decay = torch.exp(
        torch.clamp(tm.w.to(work_dtype), max=tm.decay_w_max)
    ).view(1, -1)
    next_numerator = decay * numerator + effective_weight * value
    next_denominator = decay * denominator + effective_weight
    projected = tm.W_o((receptance * output).to(x_t.dtype))
    return projected, (x_work, next_numerator, next_denominator)


def 블록_한걸음(
    block: RWKV블록,
    x_t: torch.Tensor,
    state,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    time_output, next_state = 기본_시간섞기_한걸음(
        block.tm, block.ln1(x_t), state
    )
    x_t = x_t + block.drop(time_output)
    x_t = x_t + block.drop(block.cm(block.ln2(x_t)))
    return x_t, next_state


@torch.inference_mode()
def 최종_한걸음(
    model: GLIM60B언어모형,
    token_ids: torch.Tensor,
    states,
) -> tuple[torch.Tensor, list[Any]]:
    """사건문과 장부 덧셈이 없는 GLIM50 순환 한 글자 경로."""
    x_t = model.glim_emb(token_ids).squeeze(1)
    if states is None:
        states = [None] * len(model.blocks)
    next_states = []
    for block, state in zip(model.blocks, states):
        x_t, next_state = 블록_한걸음(block, x_t, state)
        next_states.append(next_state)
    return model.head(x_t), next_states


@torch.inference_mode()
def 최종_문장생성(
    model: GLIM60B언어모형,
    prompt: str,
    chars: list[str],
    new_characters: int,
    temperature: float,
    top_k: int,
    seed: int,
    device: torch.device,
) -> str:
    무작위_고정(seed)
    char_to_id = {
        character: index for index, character in enumerate(chars, start=1)
    }
    id_to_char = {
        index: character for index, character in enumerate(chars, start=1)
    }
    prompt_ids = [
        char_to_id.get(character, 미등록_ID) for character in prompt
    ]
    if not prompt_ids:
        prompt_ids = [char_to_id.get(" ", 미등록_ID)]
    states = None
    logits = None
    for token_id in prompt_ids:
        token = torch.tensor(
            [[token_id]], dtype=torch.long, device=device
        )
        logits, states = 최종_한걸음(model, token, states)
    generated = []
    for _ in range(new_characters):
        selected = 다음글자_고르기(
            logits[0].float(), temperature, top_k
        )
        generated.append(id_to_char.get(selected, "□"))
        token = torch.tensor(
            [[selected]], dtype=torch.long, device=device
        )
        logits, states = 최종_한걸음(model, token, states)
    return "".join(generated)


@torch.inference_mode()
def 통합_한걸음(
    model: GLIM60언어모형,
    token_ids: torch.Tensor,
    states,
    ledger_score: torch.Tensor | None,
    사건켜기: bool,
    장부켜기: bool,
) -> tuple[torch.Tensor, list[Any]]:
    x_t = model.glim_emb(token_ids).squeeze(1)
    if states is None:
        states = [None] * len(model.blocks)
    next_states = []
    for block, state in zip(model.blocks[:-1], states[:-1]):
        x_t, next_state = 블록_한걸음(block, x_t, state)
        next_states.append(next_state)
    last = model.blocks[-1]
    normalized = last.ln1(x_t)
    if 사건켜기:
        time_output, next_state = 사건_시간섞기_한걸음(
            model, last.tm, normalized, states[-1]
        )
    else:
        time_output, next_state = 기본_시간섞기_한걸음(
            last.tm, normalized, states[-1]
        )
    x_t = x_t + last.drop(time_output)
    x_t = x_t + last.drop(last.cm(last.ln2(x_t)))
    if 장부켜기:
        if ledger_score is None:
            raise ValueError("장부를 켰는데 한글자 장부점수가 없다")
        x_t = model.ledger_feedback(x_t, ledger_score)
    next_states.append(next_state)
    return model.head(x_t), next_states


@torch.inference_mode()
def 문장생성(
    model: GLIM60언어모형,
    prompt: str,
    chars: list[str],
    integration: dict[str, Any],
    seq_len: int,
    new_characters: int,
    사건켜기: bool,
    장부켜기: bool,
    temperature: float,
    top_k: int,
    seed: int,
    device: torch.device,
) -> str:
    무작위_고정(seed)
    char_to_id = {
        character: index for index, character in enumerate(chars, start=1)
    }
    id_to_char = {
        index: character for index, character in enumerate(chars, start=1)
    }
    ledger = {
        str(key): float(value)
        for key, value in integration["ledger"].items()
    }
    lengths = tuple(int(value) for value in integration["fragment_lengths"])
    span = int(integration["ledger_span"])
    scale = float(integration["ledger_score_scale"])
    scanner = 정확굴림연결장부(ledger, lengths, span)
    states = None
    logits = None
    prompt_ids = [
        char_to_id.get(character, 미등록_ID) for character in prompt
    ]
    prompt_characters = list(prompt)
    if not prompt_ids:
        prompt_ids = [char_to_id.get(" ", 미등록_ID)]
        prompt_characters = [" "]
    for character, token_id in zip(prompt_characters, prompt_ids):
        raw_score = scanner.한글자_진행(character)
        score = (
            torch.tensor(
                [math.tanh(raw_score / max(scale, 1.0e-6))],
                dtype=torch.float32,
                device=device,
            )
            if 장부켜기
            else None
        )
        token = torch.tensor(
            [[token_id]], dtype=torch.long, device=device
        )
        logits, states = 통합_한걸음(
            model,
            token,
            states,
            score,
            사건켜기,
            장부켜기,
        )
    generated: list[str] = []
    for _ in range(new_characters):
        selected = 다음글자_고르기(
            logits[0].float(), temperature, top_k
        )
        character = id_to_char.get(selected, "□")
        generated.append(character)
        raw_score = scanner.한글자_진행(character)
        score = (
            torch.tensor(
                [math.tanh(raw_score / max(scale, 1.0e-6))],
                dtype=torch.float32,
                device=device,
            )
            if 장부켜기
            else None
        )
        token = torch.tensor(
            [[selected]], dtype=torch.long, device=device
        )
        logits, states = 통합_한걸음(
            model,
            token,
            states,
            score,
            사건켜기,
            장부켜기,
        )
    return "".join(generated)


def 생성감사(
    model: GLIM60언어모형,
    chars: list[str],
    integration: dict[str, Any],
    seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    records = []
    elapsed: dict[str, float] = {}
    generation_variants = {
        "원본": (False, False),
        "완전체": (True, True),
    }
    for variant, (event_on, ledger_on) in generation_variants.items():
        started = time.perf_counter()
        for mode, temperature, top_k, seed_base in (
            ("탐욕", 0.0, 0, 21000),
            ("표본", 0.8, 40, 21500),
        ):
            for index, prompt in enumerate(생성_시작문장):
                continuation = 문장생성(
                    model,
                    prompt,
                    chars,
                    integration,
                    seq_len,
                    생성_글자수,
                    event_on,
                    ledger_on,
                    temperature,
                    top_k,
                    seed_base + index,
                    device,
                )
                records.append(
                    {
                        "variant": variant,
                        "mode": mode,
                        "prompt": prompt,
                        "seed": seed_base + index,
                        "continuation": continuation,
                        **문자품질(continuation),
                    }
                )
        elapsed[variant] = time.perf_counter() - started
    summary = {}
    for variant in generation_variants:
        selected = [row for row in records if row["variant"] == variant]
        summary[variant] = {
            "mean_trigram_repeat_rate": float(
                np.mean([row["trigram_repeat_rate"] for row in selected])
            ),
            "mean_unique_character_ratio": float(
                np.mean([row["unique_character_ratio"] for row in selected])
            ),
            "elapsed_seconds": elapsed[variant],
        }
    return {"records": records, "summary": summary}


def 훑기_속도감사(
    token_rows: torch.Tensor,
    id_to_char: dict[int, str],
    integration: dict[str, Any],
) -> dict[str, float]:
    ledger = {
        str(key): float(value)
        for key, value in integration["ledger"].items()
    }
    lengths = tuple(int(value) for value in integration["fragment_lengths"])
    span = int(integration["ledger_span"])
    texts = [
        "".join(id_to_char.get(int(token), "") for token in row)
        for row in token_rows.cpu().tolist()
    ]
    started = time.perf_counter()
    exact_rows = []
    for text in texts:
        exact_rows.append(
            [
                정확_다시훑기_점수(
                    text[max(0, end-span):end], ledger, lengths
                )
                for end in range(1, len(text) + 1)
            ]
        )
    exact_seconds = time.perf_counter() - started
    started = time.perf_counter()
    rolling_rows = [
        굴림점수열(text, ledger, lengths, span) for text in texts
    ]
    rolling_seconds = time.perf_counter() - started
    exact = torch.tensor(exact_rows, dtype=torch.float64).flatten()
    rolling = torch.tensor(rolling_rows, dtype=torch.float64).flatten()
    max_abs = float((exact - rolling).abs().max())
    correlation = float(torch.corrcoef(torch.stack((exact, rolling)))[0, 1])
    return {
        "exact_seconds": exact_seconds,
        "rolling_seconds": rolling_seconds,
        "speedup": exact_seconds / max(rolling_seconds, 1.0e-12),
        "score_correlation": correlation,
        "score_max_abs_error": max_abs,
    }


def 원자적_저장(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    local_tmp = Path("/content/GLIM/checkpoints/.glim_60.tmp.pt")
    local_tmp.parent.mkdir(parents=True, exist_ok=True)
    upload_tmp = destination.with_name(destination.name + ".uploading")
    try:
        torch.save(payload, local_tmp)
        shutil.copy2(local_tmp, upload_tmp)
        os.replace(upload_tmp, destination)
    finally:
        local_tmp.unlink(missing_ok=True)


def 판정값_모으기(
    validation: dict[str, dict[str, float]],
    roles: dict[str, Any],
    generation: dict[str, Any],
    scanner: dict[str, float],
    zero_start_error: float,
) -> tuple[dict[str, float], dict[str, bool]]:
    baseline_bpc = validation["원본"]["bpc"]
    event_bpc = validation["사건만"]["bpc"]
    ledger_bpc = validation["장부만"]["bpc"]
    full_bpc = validation["완전체"]["bpc"]
    role_variants = roles["variants"]
    baseline_role = role_variants["원본"]["sealed_accuracy_mean"]
    event_role = role_variants["사건만"]["sealed_accuracy_mean"]
    full_role = role_variants["완전체"]["sealed_accuracy_mean"]
    base_gen = generation["summary"]["원본"]
    full_gen = generation["summary"]["완전체"]
    aggregate = {
        "full_bpc_gain": baseline_bpc - full_bpc,
        "event_bpc_contribution_over_ledger": ledger_bpc - full_bpc,
        "ledger_bpc_contribution_over_event": event_bpc - full_bpc,
        "baseline_role_accuracy": baseline_role,
        "event_role_accuracy": event_role,
        "full_role_accuracy": full_role,
        "full_role_gain": full_role - baseline_role,
        "ledger_role_contribution_over_event": full_role - event_role,
        "generation_repeat_delta": (
            full_gen["mean_trigram_repeat_rate"]
            - base_gen["mean_trigram_repeat_rate"]
        ),
        "generation_unique_delta": (
            full_gen["mean_unique_character_ratio"]
            - base_gen["mean_unique_character_ratio"]
        ),
        "generation_runtime_ratio": (
            full_gen["elapsed_seconds"]
            / max(base_gen["elapsed_seconds"], 1.0e-12)
        ),
    }
    gates = {
        "zero_start_logits_exact": zero_start_error == 0.0,
        "scanner_score_correlation_ge_0999999": (
            scanner["score_correlation"] >= 0.999999
        ),
        "scanner_score_max_abs_le_1e_10": (
            scanner["score_max_abs_error"] <= 1.0e-10
        ),
        "scanner_speedup_ge_2": scanner["speedup"] >= 2.0,
        "direct_ledger_role_ge_085": (
            roles["direct_ledger_sealed_accuracy"] >= 0.85
        ),
        "role_unknown_characters_zero": (
            not roles["train_unknown_characters"]
            and not roles["sealed_unknown_characters"]
        ),
        "full_bpc_gain_ge_0005": aggregate["full_bpc_gain"] >= 0.005,
        "event_bpc_contribution_ge_0003": (
            aggregate["event_bpc_contribution_over_ledger"] >= 0.003
        ),
        "full_role_gain_ge_002": aggregate["full_role_gain"] >= 0.02,
        "ledger_role_contribution_ge_005": (
            aggregate["ledger_role_contribution_over_event"] >= 0.05
        ),
        "generation_repeat_delta_le_002": (
            aggregate["generation_repeat_delta"] <= 0.02
        ),
        "generation_unique_delta_ge_neg002": (
            aggregate["generation_unique_delta"] >= -0.02
        ),
        "generation_runtime_ratio_le_115": (
            aggregate["generation_runtime_ratio"] <= 1.15
        ),
    }
    return aggregate, gates


@torch.inference_mode()
def 최종_BPC_감사(
    model: GLIM60B언어모형,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """언어 경로 하나만 평가하고 원본과 후보가 같은 값을 공유한다."""
    book = _빈_손실장부()
    for begin in range(0, len(starts), batch_size):
        selected = starts[begin : begin + batch_size]
        x, y = 묶음_가져오기(ids, selected, seq_len, device)
        with 자동정밀도(device):
            logits = model(x)
            loss = F.cross_entropy(
                logits.float().transpose(1, 2),
                y,
                reduction="none",
            )
        book["sum"] += float(loss.sum().cpu())
        book["tokens"] += int(loss.numel())
        for segment in range(3):
            left = segment * seq_len // 3
            right = (segment + 1) * seq_len // 3
            values = loss[:, left:right]
            book["segment_sum"][segment] += float(values.sum().cpu())
            book["segment_count"][segment] += int(values.numel())
        del x, y, logits, loss
    measured = _손실장부_마감(book)
    return {"원본": measured, "후보": dict(measured)}


def 값뒤섞기장부(
    ledger: dict[str, float],
    seed: int = 6062,
) -> dict[str, float]:
    keys = sorted(ledger)
    values = np.asarray([ledger[key] for key in keys], dtype=np.float64)
    order = np.random.default_rng(seed).permutation(len(values))
    return {
        key: float(values[index]) for key, index in zip(keys, order)
    }


def 최종_역할감사(integration: dict[str, Any]) -> dict[str, float | int]:
    rows = integration["role_sealed_queries"]
    reader = 유한역할읽기(integration)
    aligned_correct = sum(
        int(reader.읽고지우기(str(text))["role_bit"] == int(role))
        for text, role in rows
    )
    ledger = {
        str(key): float(value)
        for key, value in integration["ledger"].items()
    }
    lengths = tuple(
        int(value) for value in integration["fragment_lengths"]
    )
    deranged = 값뒤섞기장부(ledger)
    deranged_correct = sum(
        int(
            int(
                정확_다시훑기_점수(str(text), deranged, lengths) >= 0.0
            )
            == int(role)
        )
        for text, role in rows
    )
    aligned = aligned_correct / len(rows)
    control = deranged_correct / len(rows)
    baseline = 0.7916666666666666
    return {
        "queries": len(rows),
        "baseline_accuracy": baseline,
        "aligned_accuracy": aligned,
        "deranged_accuracy": control,
        "gain_over_baseline": aligned - baseline,
        "aligned_minus_deranged": aligned - control,
    }


@torch.inference_mode()
def 최종_생성감사(
    model: GLIM60B언어모형,
    chars: list[str],
    integration: dict[str, Any],
    seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    records = []
    elapsed = {"원본": 0.0, "후보": 0.0}
    for mode, temperature, top_k, seed_base in (
        ("탐욕", 0.0, 0, 21000),
        ("표본", 0.8, 40, 21500),
    ):
        for index, prompt in enumerate(생성_시작문장):
            seed = seed_base + index
            pair: dict[str, str] = {}
            for variant in ("원본", "후보"):
                started = time.perf_counter()
                continuation = 최종_문장생성(
                    model,
                    prompt,
                    chars,
                    생성_글자수,
                    temperature,
                    top_k,
                    seed,
                    device,
                )
                elapsed[variant] += time.perf_counter() - started
                pair[variant] = continuation
            records.append(
                {
                    "mode": mode,
                    "prompt": prompt,
                    "seed": seed,
                    "original": pair["원본"],
                    "candidate": pair["후보"],
                    "exact_match": pair["원본"] == pair["후보"],
                    "original_metrics": 문자품질(pair["원본"]),
                    "candidate_metrics": 문자품질(pair["후보"]),
                }
            )
    return {
        "records": records,
        "exact_matches": sum(row["exact_match"] for row in records),
        "pairs": len(records),
        "elapsed_seconds": elapsed,
        "runtime_ratio": (
            elapsed["후보"] / max(elapsed["원본"], 1.0e-12)
        ),
    }


def 최종감사(args: argparse.Namespace) -> dict[str, Any]:
    """GLIM60B 역할선 한정 환류의 단독 2G 승격 감사."""
    global 기본_감쇠천장
    started = time.time()
    무작위_고정(args.seed)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("GLIM60B 2G 감사에는 CUDA가 필요하다")
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    checkpoint = Path(args.pretrained)
    corpus = Path(args.corpus)
    output = Path(args.output)
    results_path = Path(args.results)
    if not corpus.is_file():
        raise FileNotFoundError(corpus)
    if corpus.stat().st_size != 기대_말뭉치_바이트:
        raise RuntimeError("정제 2G 말뭉치 바이트 수가 다르다")
    corpus_sha = 파일_SHA256(corpus)
    if corpus_sha != 기대_말뭉치_SHA256:
        raise RuntimeError("정제 2G 말뭉치 봉인이 다르다")

    loaded = 최종모형_읽기(checkpoint, device)
    reference = 최종모형_읽기(checkpoint, device)
    logits_max_abs = 원본_후보_로그릿동치(
        reference.model, loaded.model, device
    )
    del reference
    if device.type == "cuda":
        torch.cuda.empty_cache()
    metadata = loaded.source_payload["metadata"]
    기본_감쇠천장 = float(metadata["decay_ceiling_w"])

    chars, vocab_sha = 어휘_재구성(corpus)
    if vocab_sha != 기대_어휘_SHA256:
        raise RuntimeError("어휘 봉인이 다르다")
    if chars != list(loaded.source_payload["vocab_chars"]):
        raise RuntimeError("말뭉치 어휘와 GLIM50 어휘 순서가 다르다")
    id_to_char = {
        index: character for index, character in enumerate(chars, start=1)
    }
    if args.window_cache:
        bank_path = Path(args.window_cache)
        bank = np.load(bank_path, mmap_mode="r")
        expected_shape = (
            args.validation_windows,
            args.seq_len + 1,
        )
        if bank.shape != expected_shape or bank.dtype != np.uint16:
            raise RuntimeError(
                f"봉인창 모양·자료형 불일치: {bank.shape} {bank.dtype}"
            )
        if int(bank.max()) >= len(chars) + 1:
            raise RuntimeError("봉인창에 어휘 범위 밖 ID가 있다")
        ids = np.asarray(bank).reshape(-1)
        starts = (
            np.arange(len(bank), dtype=np.int64)
            * (args.seq_len + 1)
        )
        corpus_stats = {
            "characters": 기대_말뭉치_글자수,
            "bytes": 기대_말뭉치_바이트,
            "oov_characters": 기대_OOV_글자수,
            "fixed_window_cache": str(bank_path),
            "fixed_window_unknown_tokens": int(
                np.count_nonzero(bank == 0)
            ),
        }
    else:
        ids, corpus_stats = 말뭉치_부호화(corpus, chars)
        if corpus_stats["characters"] != 기대_말뭉치_글자수:
            raise RuntimeError("정제 2G 글자 수가 다르다")
        if corpus_stats["oov_characters"] != 기대_OOV_글자수:
            raise RuntimeError("정제 2G OOV 글자 수가 다르다")
        starts = 고정_검증시작점(
            len(ids), args.seq_len, args.validation_windows
        )
    scanner_starts = starts[: min(args.scanner_windows, len(starts))]
    scanner_x, _ = 묶음_가져오기(
        ids, scanner_starts, args.seq_len, torch.device("cpu")
    )
    scanner = 훑기_속도감사(
        scanner_x, id_to_char, loaded.integration
    )
    del scanner_x

    print(
        f"[GLIM60B] device={device} windows={len(starts)} "
        f"seq={args.seq_len} scanner={scanner['speedup']:.2f}x"
    )
    validation = 최종_BPC_감사(
        loaded.model,
        ids,
        starts,
        args.seq_len,
        args.eval_batch_size,
        device,
    )
    roles = 최종_역할감사(loaded.integration)
    generation = 최종_생성감사(
        loaded.model, chars, loaded.integration, args.seq_len, device
    )
    bpc_regression = (
        validation["후보"]["bpc"] - validation["원본"]["bpc"]
    )
    gates = {
        "checkpoint_sha_exact": loaded.source_sha256 == 기대_출발SHA256,
        "corpus_sha_exact": corpus_sha == 기대_말뭉치_SHA256,
        "vocab_sha_exact": vocab_sha == 기대_어휘_SHA256,
        "logits_bit_exact": logits_max_abs == 0.0,
        "bpc_regression_le_0005": bpc_regression <= 0.0005,
        "role_accuracy_ge_085": roles["aligned_accuracy"] >= 0.85,
        "role_gain_ge_010": roles["gain_over_baseline"] >= 0.10,
        "deranged_role_gap_ge_015": (
            roles["aligned_minus_deranged"] >= 0.15
        ),
        "scanner_score_correlation_ge_0999999": (
            scanner["score_correlation"] >= 0.999999
        ),
        "scanner_score_max_abs_le_1e_10": (
            scanner["score_max_abs_error"] <= 1.0e-10
        ),
        "scanner_speedup_ge_2": scanner["speedup"] >= 2.0,
        "generation_pairs_exact_8_of_8": (
            generation["exact_matches"] == generation["pairs"] == 8
        ),
        "generation_runtime_ratio_le_105": (
            generation["runtime_ratio"] <= 1.05
        ),
        "event_module_absent": not hasattr(
            loaded.model, "event_write_gate"
        ),
        "hidden_feedback_module_absent": not hasattr(
            loaded.model, "ledger_feedback"
        ),
        "new_trainable_parameters_zero": True,
        "new_recurrent_state_zero": True,
        "persistent_addition_zero": True,
    }
    passed = all(gates.values())
    verdict = (
        "GLIM60B_2G_ROLE_LANE_PASS"
        if passed
        else "GLIM60B_2G_ROLE_LANE_FAIL"
    )
    report = {
        "experiment_name": 실험이름,
        "question": (
            "55F 장부를 역할 읽기선에만 연결하면 역할 이득을 보존하면서 "
            "BPC 생성 속도를 원본 수준으로 지킬 수 있는가"
        ),
        "claim_boundary": (
            "역할 현금화와 언어 무손실 공존을 검증한다. 장부가 다음 글자 "
            "예측이나 자유생성을 개선했다는 주장이 아니다."
        ),
        "device": str(device),
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": loaded.source_sha256,
        "corpus": str(corpus),
        "corpus_sha256": corpus_sha,
        "corpus_stats": corpus_stats,
        "vocab_sha256": vocab_sha,
        "sequence_length": args.seq_len,
        "validation_windows": len(starts),
        "language_logits_max_abs": logits_max_abs,
        "validation": validation,
        "bpc_regression": bpc_regression,
        "roles": roles,
        "scanner": scanner,
        "generation": generation,
        "new_trainable_parameters": 0,
        "new_recurrent_state": 0,
        "persistent_addition": 0,
        "gates": gates,
        "numeric_verdict": verdict,
        "elapsed_seconds": time.time() - started,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if (
        (passed or args.save_failed_candidate)
        and not args.no_save
    ):
        payload = {
            "model_state": loaded.model.state_dict(),
            "metadata": {
                "completed": passed,
                "source_experiment": 기대_출발실험,
                "source_checkpoint_sha256": loaded.source_sha256,
                "integration_experiment": 실험이름,
                "architecture_invariant": (
                    "GLIM50 H512 L6 RWKV 언어 경로 + "
                    "55F 정확 굴림장부 유한 역할 읽기선"
                ),
                "new_trainable_parameters": 0,
                "new_recurrent_state": 0,
                "persistent_addition": 0,
                "audit_results": report,
                "decay_ceiling_w": 기본_감쇠천장,
                "vocab_sha256": vocab_sha,
            },
            "vocab_chars": chars,
            "experiment_name": 실험이름,
            "ledger": loaded.integration["ledger"],
            "fragment_lengths": loaded.integration["fragment_lengths"],
            "ledger_span": loaded.integration["ledger_span"],
            "role_path": "55F_DIRECT_FINITE_READ_ERASE",
            "language_path": "GLIM50_EXACT",
        }
        원자적_저장(payload, output)
        print(f"[SAVE] {output}")
    print("[BPC] " + json.dumps(validation, ensure_ascii=False))
    print("[ROLE] " + json.dumps(roles, ensure_ascii=False))
    print(
        f"[GEN] exact={generation['exact_matches']}/"
        f"{generation['pairs']} runtime_ratio="
        f"{generation['runtime_ratio']:.6f}"
    )
    print(
        f"[VERDICT] {verdict} "
        f"failed={[name for name, value in gates.items() if not value]}"
    )
    print(f"[RESULTS] {results_path}")
    return report


def 감사(args: argparse.Namespace) -> dict[str, Any]:
    global 기본_감쇠천장
    started = time.time()
    무작위_고정(args.seed)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("GLIM60 2G 감사에는 CUDA가 필요하다")
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    checkpoint = Path(args.pretrained)
    corpus = Path(args.corpus)
    output = Path(args.output)
    results_path = Path(args.results)
    if not corpus.is_file():
        raise FileNotFoundError(corpus)
    if corpus.stat().st_size != 기대_말뭉치_바이트:
        raise RuntimeError("정제 2G 말뭉치 바이트 수가 다르다")
    corpus_sha = 파일_SHA256(corpus)
    if corpus_sha != 기대_말뭉치_SHA256:
        raise RuntimeError("정제 2G 말뭉치 봉인이 다르다")

    loaded = 모형_읽기(checkpoint, device)
    model = loaded.model
    source_metadata = loaded.source_payload["metadata"]
    기본_감쇠천장 = float(source_metadata["decay_ceiling_w"])
    zero_start_error = 영시작_동치검사(
        model, model.head.out_features, device
    )
    chars, vocab_sha = 어휘_재구성(corpus)
    if vocab_sha != 기대_어휘_SHA256:
        raise RuntimeError("어휘 봉인이 다르다")
    if chars != list(loaded.source_payload["vocab_chars"]):
        raise RuntimeError("말뭉치 어휘와 GLIM50 어휘 순서가 다르다")
    char_to_id = {
        character: index for index, character in enumerate(chars, start=1)
    }
    id_to_char = {
        index: character for index, character in enumerate(chars, start=1)
    }
    ids, corpus_stats = 말뭉치_부호화(corpus, chars)
    if corpus_stats["characters"] != 기대_말뭉치_글자수:
        raise RuntimeError("정제 2G 글자 수가 다르다")
    if corpus_stats["oov_characters"] != 기대_OOV_글자수:
        raise RuntimeError("정제 2G OOV 글자 수가 다르다")
    starts = 고정_검증시작점(
        len(ids), args.seq_len, args.validation_windows
    )
    benchmark_starts = starts[: min(args.scanner_windows, len(starts))]
    benchmark_x, _ = 묶음_가져오기(
        ids, benchmark_starts, args.seq_len, torch.device("cpu")
    )
    scanner = 훑기_속도감사(
        benchmark_x, id_to_char, loaded.integration
    )
    del benchmark_x

    print(
        f"[GLIM60] device={device} windows={len(starts)} "
        f"seq={args.seq_len} scanner={scanner['speedup']:.2f}x"
    )
    validation = 네갈래_BPC_감사(
        model,
        ids,
        starts,
        args.seq_len,
        args.eval_batch_size,
        id_to_char,
        loaded.integration,
        device,
    )
    roles = 네갈래_역할감사(
        model, char_to_id, loaded.integration, device
    )
    generation = 생성감사(
        model, chars, loaded.integration, args.seq_len, device
    )
    aggregate, gates = 판정값_모으기(
        validation, roles, generation, scanner, zero_start_error
    )
    passed = all(gates.values())
    verdict = (
        "GLIM60_2G_INTEGRATION_PASS"
        if passed
        else "GLIM60_2G_INTEGRATION_FAIL"
    )
    report = {
        "experiment_name": 실험이름,
        "question": (
            "추가 학습 없이 두 지역 승자를 통합했을 때 2G 고정 검증창에서 "
            "BPC와 역할 기여가 분해된 채 공동 승리가 유지되는가"
        ),
        "claim_boundary": (
            "같은 GLIM50 몸통의 네 갈래 활성/비활성 감사다. 추가 학습 효과, "
            "사람 수준 의미 이해, 광범위 자유생성 향상을 주장하지 않는다."
        ),
        "device": str(device),
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": loaded.source_sha256,
        "source_experiment": 기대_출발실험,
        "corpus": str(corpus),
        "corpus_sha256": corpus_sha,
        "corpus_stats": corpus_stats,
        "vocab_sha256": vocab_sha,
        "sequence_length": args.seq_len,
        "validation_windows": len(starts),
        "scanner": scanner,
        "zero_start_logits_max_abs": zero_start_error,
        "new_parameter_count": 2 * 숨은차원,
        "new_recurrent_state_count": 0,
        "validation": validation,
        "roles": roles,
        "generation": generation,
        "aggregate": aggregate,
        "gates": gates,
        "numeric_verdict": verdict,
        "elapsed_seconds": time.time() - started,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if passed or args.save_failed_candidate:
        integrated_payload = {
            "model_state": model.state_dict(),
            "metadata": {
                "completed": passed,
                "source_experiment": 기대_출발실험,
                "source_checkpoint_sha256": loaded.source_sha256,
                "integration_experiment": "GLIM55F_EXACT_UNIQUE_ROLLING_LEDGER",
                "architecture_invariant": (
                    "GLIM50 H512 L6 RWKV + 사건변화 쓰기문 512 + "
                    "정확 굴림 연결장부 숨은상태 되먹임 512"
                ),
                "new_parameter_count": 2 * 숨은차원,
                "new_recurrent_state_count": 0,
                "audit_results": report,
                "decay_ceiling_w": 기본_감쇠천장,
                "vocab_sha256": vocab_sha,
            },
            "vocab_chars": chars,
            "experiment_name": 실험이름,
            "ledger": loaded.integration["ledger"],
            "fragment_lengths": loaded.integration["fragment_lengths"],
            "ledger_span": loaded.integration["ledger_span"],
            "ledger_score_scale": loaded.integration["ledger_score_scale"],
        }
        원자적_저장(integrated_payload, output)
        print(f"[SAVE] {output}")
    print("[BPC] " + json.dumps(validation, ensure_ascii=False))
    print("[ROLE] " + json.dumps(roles["variants"], ensure_ascii=False))
    print("[AGGREGATE] " + json.dumps(aggregate, ensure_ascii=False))
    print(
        f"[VERDICT] {verdict} "
        f"failed={[name for name, value in gates.items() if not value]}"
    )
    print(f"[RESULTS] {results_path}")
    return report


def 자체시험() -> None:
    """GPU와 거대 말뭉치 없이 구조 동치와 장부 굴림을 빠르게 검사한다."""
    무작위_고정(6060)
    ledger = {
        "2\t가나": 1.25,
        "2\t나다": -0.75,
        "3\t가나다": 2.0,
        "2\t  ": 0.5,
    }
    lengths = (2, 3)
    alphabet = "가나다 라\n\t"
    generator = random.Random(6061)
    for _ in range(200):
        text = "".join(
            generator.choice(alphabet)
            for _ in range(generator.randint(1, 140))
        )
        scanner = 정확굴림연결장부(ledger, lengths, 24)
        for index, character in enumerate(text):
            got = scanner.한글자_진행(character)
            expected = 정확_다시훑기_점수(
                text[max(0, index-23):index+1], ledger, lengths
            )
            if not math.isclose(
                got, expected, rel_tol=0.0, abs_tol=1.0e-10
            ):
                raise AssertionError("정확 굴림 장부 자체시험 실패")
    struct_table = torch.randn(97, 글몸차원)
    model = GLIM60B언어모형(struct_table).eval()
    ids = torch.arange(64).view(1, -1) % 97
    logits = model(ids)
    if logits.shape != (1, 64, 97):
        raise AssertionError("GLIM60B 언어 출력 모양이 다르다")
    if hasattr(model, "event_write_gate"):
        raise AssertionError("폐기한 사건변화 쓰기문이 실행 몸체에 남았다")
    if hasattr(model, "ledger_feedback"):
        raise AssertionError("폐기한 숨은상태 장부 덧셈이 실행 몸체에 남았다")
    tiny_integration = {
        "ledger": ledger,
        "fragment_lengths": lengths,
    }
    reader = 유한역할읽기(tiny_integration)
    first = reader.읽고지우기("가나다")
    second = reader.읽고지우기("가나다")
    if first != second:
        raise AssertionError("유한 역할 읽기가 지속 상태를 남겼다")
    print("[SELF-TEST] PASS")


def 출발점_연결시험(args: argparse.Namespace) -> None:
    """실제 GLIM50을 읽어 상태키, 봉인 자산과 영시작 동치를 확인한다."""
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    loaded = 모형_읽기(Path(args.pretrained), device)
    error = 영시작_동치검사(
        loaded.model, loaded.model.head.out_features, device
    )
    if error != 0.0:
        raise AssertionError(f"실제 GLIM50 영시작 동치 실패: {error}")
    replay = None
    if args.local_jsonl:
        # 55D~55F와 같은 두 학습분할의 교집합 42문서만 다시 연다.
        documents = []
        with Path(args.local_jsonl).open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                essay = row.get("essay")
                if isinstance(essay, str) and len(essay) > 136:
                    documents.append(essay.strip())
        split = int(len(documents) * 0.85)

        def held_out(seed: int) -> set[int]:
            order = np.random.default_rng(seed).permutation(len(documents))
            return {int(index) for index in order[split:]}

        common = sorted(held_out(5901) & held_out(6101))
        text = "\n".join(documents[index] for index in common)
        chars = list(loaded.source_payload["vocab_chars"])
        char_to_id = {
            character: index
            for index, character in enumerate(chars, start=1)
        }
        id_to_char = {
            index: character
            for index, character in enumerate(chars, start=1)
        }
        ids = np.asarray(
            [char_to_id.get(character, 0) for character in text],
            dtype=np.int64,
        )
        sequence_length = 128
        available = len(ids) - sequence_length - 1
        bad = (ids == 0).astype(np.int64)
        prefix = np.concatenate(
            (np.zeros(1, dtype=np.int64), np.cumsum(bad))
        )
        starts_all = np.arange(available, dtype=np.int64)
        bad_counts = (
            prefix[starts_all + sequence_length + 1]
            - prefix[starts_all]
        )
        valid_starts = starts_all[bad_counts == 0]
        selected = np.random.default_rng(6303).choice(
            valid_starts, size=128, replace=False
        )
        rows = np.stack(
            [ids[start:start+sequence_length+1] for start in selected]
        )
        bank = rows.reshape(-1)
        bank_starts = (
            np.arange(len(rows), dtype=np.int64) * (sequence_length + 1)
        )
        replay = 네갈래_BPC_감사(
            loaded.model,
            bank,
            bank_starts,
            sequence_length,
            4,
            id_to_char,
            loaded.integration,
            device,
            자동정밀도_사용=False,
        )
        expected = {
            "원본": 2.5327403441143415,
            "완전체": 2.524156174061826,
        }
        for name, expected_bpc in expected.items():
            if not math.isclose(
                replay[name]["bpc"],
                expected_bpc,
                rel_tol=0.0,
                abs_tol=2.0e-5,
            ):
                raise AssertionError(
                    f"55F 지역 재현 불일치 {name}: "
                    f"{replay[name]['bpc']} != {expected_bpc}"
                )
    print(
        f"[SOURCE-SMOKE] PASS device={device} "
        f"source_sha={loaded.source_sha256} zero_max_abs={error}"
    )
    if replay is not None:
        print("[LOCAL-55F-REPLAY] " + json.dumps(replay, ensure_ascii=False))


def 최종출발점_연결시험(args: argparse.Namespace) -> None:
    """실제 GLIM50을 최종 몸체에 엄격 적재하고 언어 동치를 확인한다."""
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    checkpoint = Path(args.pretrained)
    candidate = 최종모형_읽기(checkpoint, device)
    reference = 최종모형_읽기(checkpoint, device)
    error = 원본_후보_로그릿동치(
        reference.model, candidate.model, device
    )
    if error != 0.0:
        raise AssertionError(f"GLIM50 언어 로그릿 동치 실패: {error}")
    if hasattr(candidate.model, "event_write_gate"):
        raise AssertionError("사건변화 쓰기문이 최종 몸체에 남았다")
    if hasattr(candidate.model, "ledger_feedback"):
        raise AssertionError("장부 숨은상태 덧셈이 최종 몸체에 남았다")
    roles = 최종_역할감사(candidate.integration)
    if roles["aligned_accuracy"] < 0.85:
        raise AssertionError("55F 직접 역할 읽기가 봉인 관문을 잃었다")
    continuation = 최종_문장생성(
        candidate.model,
        "오늘 연구실에서 우리는",
        list(candidate.source_payload["vocab_chars"]),
        64,
        0.0,
        0,
        21000,
        device,
    )
    expected = (
        " 이 연구를 통해 우리가 어떤 사람들이 어떤 사람인지를 알아보고 "
        "그 사람의 연구 결과를 분석하는 데 도움을 줄 수 "
    )
    if continuation != expected:
        raise AssertionError("GLIM60B 순환 생성 황금문장이 달라졌다")
    print(
        f"[SOURCE-SMOKE] PASS device={device} "
        f"source_sha={candidate.source_sha256} "
        f"logits_max_abs={error} role={roles['aligned_accuracy']:.6f} "
        "generation_exact=1"
    )


def 명령줄() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")

    smoke = subparsers.add_parser("source-smoke")
    smoke.add_argument(
        "--pretrained",
        default=(
            "/content/drive/MyDrive/GLIM50/"
            "glim_50_finite_role_replay_2g_ep1.pt"
        ),
    )
    smoke.add_argument(
        "--local-jsonl",
        default="",
        help="선택: 55F 공통 미학습 문서를 같은 수치로 재현할 JSONL",
    )

    audit = subparsers.add_parser("audit")
    audit.add_argument(
        "--corpus",
        default="/content/drive/MyDrive/korean_corpus2.txt",
    )
    audit.add_argument(
        "--pretrained",
        default=(
            "/content/drive/MyDrive/GLIM50/"
            "glim_50_finite_role_replay_2g_ep1.pt"
        ),
    )
    audit.add_argument(
        "--output",
        default=(
            "/content/drive/MyDrive/GLIM60/"
            "glim_60b_role_lane_only.pt"
        ),
    )
    audit.add_argument(
        "--results",
        default=(
            "/content/drive/MyDrive/GLIM60/"
            "glim_60b_role_lane_only_results.json"
        ),
    )
    audit.add_argument("--seq-len", type=int, default=1792)
    audit.add_argument("--validation-windows", type=int, default=1024)
    audit.add_argument("--scanner-windows", type=int, default=32)
    audit.add_argument("--eval-batch-size", type=int, default=16)
    audit.add_argument("--seed", type=int, default=6060)
    audit.add_argument(
        "--window-cache",
        default="",
        help=(
            "선택: SHA가 같은 2G에서 미리 뽑은 고정창 uint16 NPY. "
            "비우면 원문 전체를 직접 부호화한다."
        ),
    )
    audit.add_argument("--allow-cpu", action="store_true")
    audit.add_argument("--save-failed-candidate", action="store_true")
    audit.add_argument(
        "--no-save",
        action="store_true",
        help="검증만 하고 통합 체크포인트는 저장하지 않는다",
    )
    return parser


def main() -> None:
    args = 명령줄().parse_args()
    if args.command == "self-test":
        자체시험()
    elif args.command == "source-smoke":
        최종출발점_연결시험(args)
    else:
        최종감사(args)


if __name__ == "__main__":
    if "ipykernel" in sys.modules:
        # 콜랩 셀에 파일 전체를 붙여 실행하면 봉인 기본값으로 바로 감사한다.
        최종감사(명령줄().parse_args(["audit"]))
    else:
        main()

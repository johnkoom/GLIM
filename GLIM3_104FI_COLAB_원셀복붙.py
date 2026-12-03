# GLIM3 104F + 104I Colab one-cell locked confirmation
# 이 파일 전체를 Colab 코드 셀 하나에 복붙해서 실행하면 된다.
# 기본 코퍼스 위치: /content/drive/MyDrive/korean_corpus.txt
# GPU는 필요 없다. CPU 런타임으로 약 4~8분 예상.
#
# Experiment card
# Question: local 104F strongest-control PASS와 104I lossless scaling
# compression PASS가 독립 Colab 런타임에서 동일하게 재현되는가?
# Invariant: exact corpus hash, source code, seeds, 20k vocabulary,
# splits, 32 permutation controls, all registered gates and metrics.
# Branch: Colab Python/NumPy runtime.
# Control: 104F coverage-matched permutations and 104I materialized rows.
# Gate: F와 I 모든 gate PASS + 잠근 핵심 지표 일치.
# Claim boundary: PASS여도 BPC, 생성 품질, 인간 의미 이해 증명은 아니다.

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np


for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


CORPUS_NAME = "korean_corpus.txt"
F_CODE = "GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL.py"
I_CODE = "GLIM3_104I_ONDEMAND_POINTER_COMPRESSION_LOCAL.py"
F_RESULT_NAME = "glim3_104f_coverage_matched_permutation_results.json"
I_RESULT_NAME = "glim3_104i_ondemand_pointer_compression_results.json"
OUTPUT_FOLDER = "GLIM3_104FI"
SELFTEST_ONLY = os.environ.get("GLIM104FI_BUNDLE_SELFTEST") == "1"

EXPECTED_CORPUS_SHA256 = '7cdac3789c601da16d613b6999df7ca852e6aa261c43fc2df25afb20c00d54cf'
EXPECTED_FILE_SHA256 = {'glim_encoder.py': 'dd788f85586260daa309e48ef9a0df70f5dbd9689b1115f74972f73300e091c3', 'GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL.py': 'e96e1ed608202a4581ff0917278875bf00c6d951d055cbdaf6d2913b88806a0c', 'GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL.py': '60447869b6c5d9b1082120a057b9c2eb4229de331286b4601beddc14a58015f6', 'GLIM3_104E_BOUNDED_CONTEXT_KNN_LOCAL.py': 'b1e9e6e2c0ee1dda62d8556f222a1c5360207be36555ff1605e188b01ca0dfa7', 'GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL.py': '638053cbb1203a6b6f32215997c9d2040184ea57b6105fa2567eaf24a8d01a63', 'GLIM3_104G_LOSSLESS_MULTIATOM_COMPRESSION_LOCAL.py': '8c81daab4b126194a24fafa6d8e4c92319d169ab5b1d26fd0dab2ff634f9bf9a', 'GLIM3_104I_ONDEMAND_POINTER_COMPRESSION_LOCAL.py': 'd5228bedd027fdea063d0767cc57fdbe46658c7d7584c087af90ca13a3ebdc4a', 'glim3_104e_bounded_context_knn_results.json': 'fa7fef25d6f96a2bf75c7e0913e0cef03a2e6996af8a19a48b06c3a2975e344a', 'glim3_104h_variable_multiatom_compression_results.json': '3b8a6328fc71ba89ccb2a5375da2ce9a87056b98078ab550cad8e90b641898c4'}
LOCKED_REFERENCE = {'f': {'verdict': 'COVERAGE_MATCHED_CONTEXT_TRANSFER_PASS', 'tail': {'pairs': 78766, 'exact_top16_recall': 0.2716146560698779, 'borrowed_fixed32_recall': 0.146065561282787, 'exact_plus_borrowed_fixed32_recall': 0.2971967600233603, 'hybrid_minus_exact': 0.025582103953482427}, 'neighbor_control_p95': 0.015438133204682224, 'hybrid_control_p95': 0.27629941853083817, 'gains': {'tail_ordered_neighbor_minus_control_p95': 0.13062742807810476, 'tail_ordered_hybrid_minus_control_p95': 0.020897341492522148, 'tail_ordered_hybrid_minus_exact': 0.025582103953482427}, 'covered_sources': 10164, 'candidate_budget_checksum': 325248, 'minimum_nonself': 0.9999598119197846}, 'i': {'verdict': 'ONDEMAND_POINTER_SCALING_COMPRESSION_PASS', 'scale_curve': [{'train_chars': 4999947, 'covered_sources': 2825, 'pointer_references': 6460, 'materialized_output_entries': 61573, 'transfer_layer_compression_ratio': 0.10112007559611542, 'total_system_compression_ratio': 0.8486955394190872, 'materialized_outputs_identical': True}, {'train_chars': 9999906, 'covered_sources': 5977, 'pointer_references': 14767, 'materialized_output_entries': 136602, 'transfer_layer_compression_ratio': 0.07658418412314259, 'total_system_compression_ratio': 0.765431019303183, 'materialized_outputs_identical': True}, {'train_chars': 14999751, 'covered_sources': 8353, 'pointer_references': 21105, 'materialized_output_entries': 198759, 'transfer_layer_compression_ratio': 0.06871034197239875, 'total_system_compression_ratio': 0.7146858924474718, 'materialized_outputs_identical': True}, {'train_chars': 24999893, 'covered_sources': 10164, 'pointer_references': 24883, 'materialized_output_entries': 244583, 'transfer_layer_compression_ratio': 0.06362966538442405, 'total_system_compression_ratio': 0.6861253255140847, 'materialized_outputs_identical': True}], 'scale_gains': {'first_to_final_layer_ratio_improvement': 0.037490410211691375, 'first_to_final_total_system_ratio_improvement': 0.16257021390500248, 'nonincreasing_layer_intervals': 3, 'total_intervals': 3, 'final_materialized_bytes_avoided': 1392849}, 'transfer_max_difference': 0.0, 'tail': {'pairs': 78766, 'exact_top16_recall': 0.2716146560698779, 'borrowed_fixed32_recall': 0.146065561282787, 'exact_plus_borrowed_fixed32_recall': 0.2971967600233603, 'hybrid_minus_exact': 0.025582103953482427}}}
BUNDLE_SHA256 = '5c893b9f7a56866a6b2e760a4baca0125a8ad6208184774b3eb5b626ac2d3f9e'
PAYLOAD_B85 = (
    'P)h>@6aWAK2mk;8^<0{T)LOg^002TS000jF003ufX>DI+Zewp`WpXZXd97M)ZyU!E{?1>qxuP%`uVs<2V}q~^xV93jl|{pn;{*&r'
    'oXDkk&gqW5J4&Ki0!eDMZknV`+qCJ6(=;gx^jniSuYLP5{gycYp))&sd%Jf>T1qUyCU1A<nc3Odd0C$0IF)DC*RHYEpcnQ<R9P|p'
    'DwWG_5C&e)^_e8P>IOSwp9!K}s#LayUd#rbFW5L1eU^kw9E`$Puw*D$==a%PojC*FO%f5n{I-|GN#q4P4q?DI&i031Z^(M#*zZ?*'
    'q3?Tr!L~)u1w_^xhNo|jgPqg2!(fMv+=(B$1jF`41oL6ga{(Lv_1V6c48w7PD)?T{ODfypIOw~PC*mcxmM~B?2>01|v=g~~(iYW}'
    'GGi|cP7NX<*j|GT!f4k`nw1KJzc%R5^+nJ;+mT;mKTMkSr#fxaOHQ0o-)UwUo<cQqR(+?L^Bpi)n7DqEojp&B7>Ot~YCQ3MciR`z'
    'ssg9kUf6TD$G#g)7!V78fJ+z$y&-Uj{t~-2bQ7kYa0*uwi^y|*?~a?midZ!EMYFOm<ig`51d|QC1E5BYK)gSW87R7w4B03WI2Cgi'
    'lU>psLgae0&LXiVqSyl!D<OPiuJ5yYo!8Gb@=J)9Dh~Kn<vF&(ocgj;d0u|0JCzoGfq}|**t*zpdlLrU;z?D}rDFD?7$s<bc-$Sq'
    '8n!*(OD1w_(VswUBw+I*5OKY=*}Z&~5CIY&zkhS%8TnjS&n<dJ9V%DWZgg*6Ps#D=O6%4}N{-L#t50vG<oJAJ?U}1vsp@bTS{s|K'
    'jY}I_-S4e!ZNm6eI*9YXyB|1B_8dFOp6BVvhv^9Xvu7T_j2zV?pPICK^s^j7k>c~b40HDI<y1~#<`p%gk@d`v^E2vuk@7I5)FVGJ'
    'c<q^=!c0p)-7~b#XntmnnvyletGV@LGe1|nmYok@%iB-Syq=e(XWlSmfW|Z2^J~{zH#e?GS1RoLM?i0TMO%792lxx)V6%?iyN^pb'
    'AI#yrXK;RUEY3F!&M!(iKQHIRRcOwC9)}Y=FXQ~zu{d8bIRAYtPSdvkITq(@2Iqf|#rb;1dHB+?IE`I7yj#YJmYBaz@XKdgw^rBl'
    '{&@Hc<-a<3X(_+V&sb;W&9d22oL@bP(!%|<L5;yxPy8k~VR5}xGFb-l+r@Mi=I_**rzD_<-?oP5uKM>2$t*#CD3I!@Kjx=O6#A1v'
    'gXu|6+|NzSGs-)Q=`4l*TtcfS-z`p-D)two(@*c^GvVR;xJwjEueLTJL3h{JHZiNVv+T(!Wpc`ooRT7^EXXO<ams0&5*Vj!Wuzlc'
    'Ifzrj;go4Or4~;4gHy8LlpQ#w0#0$CSD-k<@}W#aI9Hqw5vS9_=_qjWaZVo1$#*%qCMU1s<Yk5@aq<#Q9>HnTIc+hg9ptn*oVJ0J'
    'l{uN0lTAtAR;j*ZGTW*jS;qaCK0dKbO*V!sVT657F`QFC<`i8yg-T9wuViEH(#K)8?9z=n!j6E;bT`*qy5g!oB{#_)Tb72f$IcV)'
    '`szkHbe1@cku$_+(NwltTbFcTtxEk(AUSZ7S$e543*H<n5VlGPtrb*i71@<_pKjf_c4@2o?COopwHDT@4X8u=V!-+W3uNfDx@pl}'
    'g+?H%HI)lEo6rL#%*~hP%nP9HvD&I7tksbVD{v4IMt#C!r`YnrrOV69a@HFV!3DO=WPJ|bFG2%QKUXKA_!o&}90hD63<N<ALqL?Y'
    'r%$tLqt2dWjq^1*hYFyL<?MH}$r_S2&J#^2X%vYXR6@*ff}L51GwT4$rVIyL)*v8ulo3lz7;>o>my%Z;Co||}A}%rMAPRTqnG_mE'
    'uYUkbFtuIsg1$IFX_+MynY98%htoA}j+C%fLKvom%0#_kRHZEh7fW>kBa@|JOiNCmm4KSE(2hvD&|}A8;08$-Th{7rcQ?$ea)Sh6'
    'zbJ1Aux(A-bZp~XrrDY5>aZzimX*M@5EXngSMd}aD_0O9SEmS(FWF0A@+1b7>BE^7_QHMPe=`e6R=rpSpA~RR08f}o930VZ5|XSv'
    '*B=WG{ck@Rn!Xr72M)(OKw_~2Z84l`mwNkCl340Nmo289C0=@l>ER-r!8*He!4e`hbv^L+XOU<%io&QmaEN0nKW3~S3cON*h8<*q'
    '<);#1Ca*Re%Ms~DC0)(HSyrUmPP%C1!BxY0s`$NRvBr|*a`oc#woNfOYt(Sj@~TDnu$W~fZRGalrHmrOuie<YBaChJc819*paZ$-'
    'cFJ3bJ0c2Wlt1u%AMa%(w`pTv1hfQ*j~aQQS&@q2rOLn$_nQc?GSw(E1+y~MU^CmgNVeqP9>+;llW@FeNsUVvcJoq&{G|K8c?qNB'
    'o=iIXUW1)Ie+u`7c6f>I%+}pWI8L%9Kh`@mQ|m~?V?Tj#I4>Wjd!h)vSf1<hgq22YGX(%NvFdOxooS^kGTQOnpfh8K9n0r~$yhGK'
    '8fqb(7q8UPOq?pB7KEoclUiJ5(dE1V4x`tnsJZKoMtG_)UQN+%=wPOYRW+0uoX|y6O={e#lWLmbWOmq6T5i`*CT$*GFRI4v0;^Pj'
    'rslcIYoUnH5Yc+1h%gh;DvGEX^_h9%?2vXvsKb^!MEZi;?Y&3`uW%mA1I-gFEGt|W?z=b`i5}jTPcsIJ*qrS^6f)vY>I30m5DPqH'
    '%lZ%i5j^K(cAF@his7W?5uKU|c5<ayR;Q6cA(x_Qb9YM6vidnYhDX%Y@~wiZ#nN5}t9i=W{+HJ_*B4{~;i&4i7OGolFmwc+t8U9y'
    '*9<gLrxhw0GMmD{0!P#FMY(iS7s%=F4Lvu&(qUW3jOx_#5--|YY6-uXGoYLdvq@_)$I{aJF@%YOo)CS?@C>tRdL)cQka}&qsWk5t'
    'a)5T0b~9Z<r;r2m76DP15~&!x*QG{kT9znkO?F#G?%T5ZHTsO1W>>w|G@p%ZUaR>qm?;lV9j6Jwi^ek^tGlW<J7#Vr-gc?h9b9uU'
    'p`lLztXlKJP&N);48r|DHkruV#N0(Nv&^5ejWD2b@JQIwa0*-_ndo5|dU#ay&_E9jbgPNW7dFZ^?R2rw<ECqBYaP=;w7-V#<O;$>'
    '93)lzFH23T4#eO3CMC5XBqXF~;~47&mA;k=<ygC;y#&h%WJI>iC}2A0%YVG&unQ|h0iVv-@4WA1BpKimlqVwSS7k}Z%d6R1maVZ^'
    'Isy!qNHwdDR+XOJki?VS?a=pnxfFf_kf80#w|sG$wo^7%KR8{VobG#(ERnUTXg<zt<>>^wKg1u@J?PSOF18FO1Gv}05DYcGy;236'
    'E>-pb=Ddgbp>CK8@L-J9%cbGp$OYY1+VGl4-00Yt14TnWo!Z=GO4Sc?T1hoBjQUY9CJQl^kD|xT#SlkP<4T!*8w*^~*Z}2q4s(`n'
    'hh9)s*y$Oij%r@hb{)8r$*B=^!-;Iqpo)}f%9p*Dx_T&7jdXVUu%D%;C=F{V**EEz=C)!-FD8}v$5&4-0(=Z5<vjRrQ&ld+d>n=4'
    'Tmj#rwp@srFE5oZwY75%9L63#xcBhx2Qrh-)J;fwdC=(3*pJjzNV>N(^&5j`|LdEQ9W9yi>q`a`K%2UN@ZKRIpf|%II<b1~`quL&'
    'G+0;$7S02EaNlaQzWV&`*ROu2h|+6lH*o#Q9g$1Kc;D<s**yy;8C9LSJFXYR32U5@UE|HblQ|pT?{Rk)ob@c-%lRGO+fA#_c)VN9'
    '+DQx^T~7CAkh*m=pxi^;W0GnDG|n7}vlotoM6uM5#GyPzE6gqFoDh{Yp>XjAlP(baa4Z55$5o@aIT*U*IPvy`KT(9%t4;K>(Iek('
    '(m7nnLp7bLWvTlyBdM!vfPw4zW2i1@A}ft>*RW>9H@MVAJ!i`YSI%8JV<h3;P_`M7{G}vIH_GtEIIbeC3gxL`QCT|`WeV%cNL_~l'
    'X<HSM0Jo^J%1EV-nPggdU*&_sRfwr!O8NvM*zh^~85JB)*~oQjcFjE1C{BWJ+(G9;X4SuGW#`l(S8?P4ui}Dg#-uh<S2~%Z%1md{'
    '+S*zSxrLNUh=DeHn2U>Kxe=nBRq(yKRrU5Gc(CWjLhgMJzOWFggowqx$Qyx2xIVr}H^KKdv$y?3)L?<Ti@zCEa(>mt!`CSKTP3%>'
    'nl3jEy1`a=y8th`U0GmtySos_x?NRf$x^23tT^mRcCJw~#~3r;QFU^2#TPi!mmp!iRduzNy}hUktC|g?#hQaJ1a0=Tq-Gt9Jj+ya'
    'd)d@1K4y^cWImi)6~wHFAd{6su&RL!!cOQV7&2X@7_D-Q)*~<;-2eKmzc-6lf=<yKo9^xiVxYDM#<5tAp`*2BQ^&Eldzn7u3mjj5'
    'Azumj>Vf>gHqW>wNcDIjm=e&8ow~@T`M5@NwV6?Hqio*`q~v_HtjKe%j1+||I$Vsx2y;<M*2u41WrK(B-hFuQZT97dFFpL*{Svp3'
    '@g_?aBp7T<qS`0q{E1F+7f7~#?KaLc(tH`GJ^(7U<~egQtPFxqD^meQ;TRBQp^b3TmO)V#0%nKq4&9)yNlN2nCwHZ&E#LY<Qx`#n'
    'SCNm9tZAus>eAr1F5TELqb^o_wk=|ihH+|%tpzdOoy%}ZOF{7e15ir?1QY-O00;m80QFozsAUj>9RL7jX8-^#0000-Oi4{MUokK='
    'L0?5!K|@quS5HzzUsFX<RYguiMPEl!K~P9vOix2WOfGPF<vm?*9LaI-{1tt3FtmFbu1HE0l)YQoJc*|hq!SgAl5K1jjoIB^?i^=l'
    '_GV`JaWsKTkhdT}@(=?-94A0t@{j;VVgr6~eofx)&hTGIRrSYo_slGL=d=9~LZWtOx~i+ItE#K2t6T5Bb8l7T_r`I0Po!sTd0Ec0'
    '^!`Q=1kYYR|KvW~-g>atXX9*@PQ{doi)d1Ao@e=#;cHfi&sHLx2zHW3%Q-ub0eV%kSL_1*7G;)4C!)8paXgO;fL)3_UWl}0(@YdB'
    '%}O>&qIkg;B1+@*q{rCvl10U7!OrKRoQs@6M<R!Q%REYpxQw&3*cglQT!@tA;!Na4JWd2df;MM)v=A(sPIFNdfPa#uWfZ4uE|Tdc'
    'QdPt!X_T<BxXjWii#8TfIhh0URT=~Ni_K!bn#~e;P?Wid7C=M{xUrW@Aa*KfK!7+Z*&-`S_JWD&i70x=tc{IXo-G*XvsJmu1?MbY'
    'EVCSjlfpP7N%@9;mY*!6yb${PJSyf%Jl0=7EwWU91{&x3b5`h2z>R6PFyDmie3B)Jm{3=`_a`uKrO4&`X;enQaAJ;nZyw1OOXv*<'
    '(QjX4=k%hyT*3tD=X>d82va5U2$-)v0c*_o($!*l2@}cErFnLe#0w6h0({Kz6@K5?*m!dAbf3T7KRkMV@QMwX6grMV$M=7<_vD!W'
    '@Zj(%KidEEH~X)i?DJ=bd#^v{FAtvVy$m*<?tirR=H)Sea&Y+i%@IH&y`A8<|M0UffAybV|MZvatH1rl*Z=&>-~RP4f-bwqf>W5i'
    'DCLtZU#^N?c~Mp<4)>4Xp9%+3M`T2tM4qFBaV_nfq@9B-tdg?m;d}+%jidejr+@%}`0n=BHc0*9-t$-d$;W$#h<In0Z*6Vi-;K9>'
    'FU{lX=_h+XlB3nHwjXYM0tn=@gEy~^;n^c<_7)iMA>x#f#|N+Z3kg8&IJAMUoo)8P2k@}VHre*Zn^(_)d!O*5y-!}h+~*&@`RJql'
    'L&WiLhi^Z4u<`of==k}oXN2hCgN@_8!)N=F{YZ;s>#x5ELRK*tzkL1EU#m}F{l~Ar{`ud@2LJfwujtcP|NZx0{}X-s^1uG)>wo<j'
    'u!+VbSp&ac9X&sWsi)y;KENB~ko$JWeMubP#|JO=fx`zNKzq;jq19GzSGEC`Z1ZQ>$=f4-^f3(fCC$!OZ)<C}-a;`)HQ3P&UbLXt'
    'QJqL09ld$|`ruH`&IZla!6E+;CgSPd;g8{IE_#z}u>@n%$%EmSzxZPFw?F^4(cPa6d+&Vzf4}&v-~Hw<fA^bz`HOUP7r3Lrj1YkO'
    'eJ;{Ml%2qBj;!36iWw{B(a!EeK12Mdz<rWonDobJ$od-$ex@-PsuIvCQ`3_`oi4pavrW3+%a$VT1o;>g26VK@R{2Co4AhPc;yB4B'
    'r>s9vuX~_W)6OII9!%iQ1NBe00;;<2t(IVKM28T_o^t`#GS%<r;zEAv=&^xWS;P~L8pfw!RbYUZNfu4}05U0uFuoA2(I{lz$X{it'
    'BAmtr<`&kS-r{r`=N<W_7#!y-uwLRKE=r!A(pO1UDbQv`VD<+R92vw5SRLXEVsTG?W_MZ8D;LYa1M8jVaVdByF3OJK1CF7GV<_|>'
    'pzpN6#Ud&uaXk1aN(!JShJ`jQ2RmJS4dxQ;?jTr|v&}~V;gWr21@L{DL=(|5-AX1Hu~;T?2{!5k*Mkny(r3gkSW9EDf^%4b`p{b$'
    'va=|$z7zk-)iM#1zwm1$SsBk*0`h^ly6giR5pbeHVulRw3&9Ry34&#RKhLwg<A}v9khYjfDp{FjAkDB^^x2i^s2^TKUsr9Nh1Y?>'
    'siuKi3RvO?3^DZb8Su0dfXaky%Nc)H537Rt09nwndwUNw{?B$TiFP`u8q#|t4Bqe()_8#mw}{h@8B1uv-eueNK)N<~6XgzM=yhZU'
    'q7i&Br~oR;EA%e7t&7<4uy24twdjdUcwZwJDQPRSQvt8fP_ZguBT>@s0ZJ4532CO1C-9qo9D{cz-AXhsr6`sl)0;_rD%i(Sda_Db'
    'zDkSt35<ak8G#7{@3Vl8$nhl46m<@rFcPXPXXM$zL^9tR_mH8`ORi+Anp317rwbu_CwaD7cDB0ab*x4>+!`TT*Gjv#?vh4?<eJAK'
    '(VBxex;Q!RV&8;;+FB?I;kJ60J<Z66CPfFnBpG;U<eGy7XKWUoqBs00uoFCPd=8#!3!!oj$;X-H(#eU1KabKRD31~+a}-MR0l(CQ'
    'PVgmI5xWsERejZ~4U&TED1B4&2i=)RID;ff$m*J4S(64_RqYDP;Oid?^Ih;R*055NJtSNsw{b<Vd93tA0)_HzX!WMJY59#RCh6dp'
    'il5_4kalBOaVBZ<VDKm^__@m-vxmF8_ji4h`Zh{d%Af{u3aS_z9YPcUe^SoXsx*dG0J=o?9sKK{_h|+e3H{ri^u~E{nI!1QchC+2'
    '4guuh6qv6#4MdK;2vlgh?45x{@_Xdk_l^&a!A<+{`SFoY{2l}#IYudJ07SA3-X!5*GYir~H3F~*rvi;uy6oX+=(?yD5_pIq3Mn;G'
    '#Rf3U?SO`WUx9dw){sphmJtJhT7ld?>V^gpw4!ix5P&|Fi3sGYZm-N}sydF#Vg?MaxqQC^Zmt6Df|ZnHgEai0in8c8+sCQ;Apk!|'
    'wMd0>(nyl}ECGLnG>0CVcviiju12Okhu&ky9YSriA)OWkt=dqd9}q<gh_<t-^b|pK$E!G*b|wk5EChy>V#<BuNQ8shNCL}S^dMjY'
    'ha>a0d0cLr_5nh>t7{)u+eqEUC>P2~`lEBSULghG7ESIt&6jx$hzBk$Jy=^i>WSMNv`9k4G7&<{8$|VzYeRZBLd7DR;efVkQmqvY'
    'H;{&b(lvTam??-000c+N?(m)bnw=H$8GH_E7`rvY2%}_``WN*EMK4-HR55MfnUMkAq>)vX6b$hrPN(X)37KlCzBM)0_B)Z&2ts1$'
    '2(8XS7h_lH%QA-;DK9ULvglUQ27pA(NHsw4`hJ(iYC*oB9wy16o)amKvz{Ra9eHUlK9t$F<81jtEv3ePIwE)JC^|#?J{Qs1B?B)C'
    'S`;#>gD3?|=L-_8A_6L+k`g(9<OD3cT*SzCB8;3DNmdq|Q^-Gw0DD|sV*HLaEKp3qVRIg*U{*PeIApr1j3BC!(~$H_K#I<_{@Qh0'
    'VGl}qjawmA*L11^NZBP={6!V8xa<F9m1B$t;0876BEmRcoo;BUp{s2Meu%Im<<XloOK32FTkOiMoOHW0oO^>0BPfSEH}$){4m%JP'
    'FIEeVjYIQ|rdN?%F#_AbY8J9naXCn$#dsRQVio6o`aRqpRpXe7#G=IRWK^HLHV(Pe5TDG9E^~o14yMRa9Tg`yt{(ZiMo=1<;X2*w'
    '*&@2Q)zCX?>>=BvPg|pI7k*Wg=1~gEc||3yTGA&r;yS9UJVdh!>P8AS4GD$<V*-vSVT=~w8Rj01{=drDTXq3|qa?{DlxOa<EKM$1'
    'HipIF471skrlAaWL3Y5)Uo#Ow$YV@EgL0SIlAkteHoZ}5O`koTrcQ08uA4G%c_uKa=Q1K_R(_S5k^zVeVq0y2>_^)IB8iNF#NnC)'
    ')wVI9s1Vgh(W%(ct?M!MIh6h3coim}M4ceBWBM9TC=O}UABQom%5-avSbEjK9g3t3?G`1LeydHG;x^MZ&a&j&6KN6WI8-VV6Pp&K'
    'hmCq&=iUuU{!M8dj&5Y5BB#~eAeFtHn_-Vvg><^-)F${0qe-wy*0e?BS@I-KMU-=jZ54;kz{-qy5q~b)^bJNx$fa?4Y(YS5SgDC;'
    '!5c$ExvMBHCPLuu<3Z=`i!O0MhTDOoyHR@CFzm;+p}GYRZbKGr1{$iQiv=BQz6dOzZ8e+W*5w<yxp)*UK!|iUzQKP|nG=XhF^!N%'
    'ml%7Asc&^b9>&o)hA>lROq2r`6&TfaFcwa-sC@XK+X8WK;6CV~uy~fn@5A}-Hq9xk0Nu(R$sUX>S|ufi=N%;9!#pOYNC>f5mY1C^'
    'D<FrF-rw;cve~SlJgT)26vWFG9njLJ03Q!3uS@pcZSb=UU3yTx$vlfEq8?HiWDZlTEP}xc@;+$XbE~&inS8k+QG2@_)H`%rb*=d)'
    'CZaqoFXfIx!*XOXRX->BR|~ntlA+ap)I2p#x=dLh!lv?IluVF2rYdVw?M29hl1_ru^CGf=G$0KcLT}ZsJvZ6{qoA!=Op|X|nM==w'
    '3VomIHV@ogC$$o&A_a~$1_K|aLz}Z*r(v9~Z>I|pZpLU@-iT7#AM{-s4O7Qva_BHsCE;>$7H2EDMWj3mz-C--H>(?`oDiA^S$4+9'
    'xrk1`^E9s}%qB+vp!X4{tLmYb%GHl#5<?4OuSx>YVoseqOO1y4#spbxsHK@}#2O|#O(}DvdT5PWEs@ktr3MN$_1#8@IMo2ES!lZR'
    'EQuC9v(=?!tf%aAOY=sOJY+4P6>VPoCK|12uroj?b<(W>sq0vL3N03d4!NOCfhCuOrq|>u;VR)sQ_*#j$KSl$kX@O6DPvv)eYN#a'
    'J=X%mbp!ptY9kv+b(>^o0xPtvmh2uy%qlUqZ7pm8%C4z^kwOfBl|<W3)sU>REo@p7N*kt{QU|C(ZWPqD-e|$q1|I)jYmB0;Uo-iR'
    'nQeKk3dndB0?7zRu0HOX(f=;2Ddq>N*P5?1owQN1<t`5X3o||0a=YHzd8&uzJhb3X8{tp?UmN-F(vZuUuB{b%1}cdILexV$62HN8'
    'JK*~1&G5d!-Iac015wtvT1fD4G?CVd#F686A_jxzCC`=kH3YOFaFj#A*KI*7xT8ic`8|_2sW02@gE;jEaXU0EE9F$A*&<G{bb|^b'
    'E+|DxtAf3j{mIuQk;Erh1<Z-OKxVO<RwE0oFTwZh(Kang7Hmy)+kkEH<k4iZ%A?7p)j5gHjXnF&uGF@H+oEYhJ0g1v!cTcFCQ*{O'
    'WS`!OYzx+v(gt9&m`_gx&$Dy2jMI|dvg#^XRZA^Cxp9?G;zeBQAaQ#~Ezp$YYmDr4+Rlvcie#MR()R9#(hVJjET9Mq8qmM)uCw-4'
    '<vs|khth#m89%L;!#+_d_g8dz73wjpmta*gs`G4N0Qg8JS)87<a4b$I$n~bzm8U{^PRb%_CPe4`+N&yQk0VP(d@>)yTvlV#r1-<L'
    't3l3(8j!umc1E)NYTiq-lkKHU<8{|{p@(z(E-)w1-c6e23;nYAEC(~XT6AP$<UN%jK}zH&=pV3Gc|%hiLs%ZOEr$wZ*G%C4tLQ5P'
    '_hd`NsNRGwYPC~zZA&6NchV}$tib(TTU*dkZkd1iK2C3*|AuWE<+!R2Z@s6Z%PlC9v~sV8R+WHNqwPBy(=h3FcDD{hfRdY-WwfT='
    '^{V73Ft@43(<?-&l9wGb9Sz$&rb^yhhTmm-=8#OfT8#1R$_x{GfD4b9sLdN#YH3%lz|bU1aSL9i$<@gj52xPL15%?DY`5+~(~p+R'
    'E$TzAaVbH7y@NZkk3y<6MZZAH{Z0oLQ(`49rub8@F;Sg(>45GnW)<S}KhC70KL3Fy_K(C+rQe!rrQ|sK3D?G7k6eeiw48ib3xIrm'
    '!}@tk?QdFach^M2CWGWJb7qL48ChrsAsIJ`(rHY}1zv_Annsk!FFTc}YU#lkRBk$Mc#~pF42FXW!U+g<)7D_EqQzvm)Rfa+lt*uG'
    '8W)o&pH`z(soF^<gLPF2N1Ij}inOH~vgN}Q#~OHOTDS9%dWG3aqFh$#;KJvOOs|3psm-Dg55#m^)-gFWt<nai!&a+jXW6WHq07TM'
    'RnxHILf2+n4+}0jZM79!vSiuz+*HlQsM{9Qn0`1O;(^W!nV6!jMl%z3Kys2~V^CX)TUJ2sC5L%V0Yskgs2UoDhId0}+--iQvKi9R'
    'l=D2via4dX1Q~E$GhXyKtg;!Y;*{fO;?KzS#Bq;@mvk7XO>eOf7o?@Jm>5rqQ5kIWTRckU*Ao|1NxZ%N@TQ7kc@&K;Rz=Ci0wH91'
    'BjTvAQpZ!_c8pDi{oO|+>WhfPitF~ayN~*+Es}f_Wkg0*&|I)67i27|!>XD<HL<|Inz8N40^DKSnLBmTZsah~NQzswh@{`YiR|Js'
    'E$5<)C-n+ZMXpSl*SDB<DkEDJT6DHUCjacviJR?O(p;IxEnNg+b<&tnzhBKNwXsrETT*J6&g+}HgPog3t-UGQy0?xPljv`v=(AY_'
    ')=t+M7%r)8GV5f+l`QS|j%(Vb#`by2>t=kKD_67NtH1eonCmM%3wCi0y1l)%#Wv|^*acygpNv;>f2XT)s)}a0mkl2+Gt}`r3^Au7'
    '8w|G9X%{@DO(oHCVsMa^F_e<sGAgp=UJt5b_wm4Ejj}XqPEkSpetU6Itj4&E>mhY-nopewqT^&mDG!cIp*)WYCeC8w3>|2$xDvD('
    'eyMz%6q%E0=~tF2thICMfK}6m%5kmJT^ogE9s10z0tjrDDxKsy$*^U$qcRjubuL__Fi8_Jtz)ZLqZ!S?L~)n_uJ}`ju@*91Ejc*7'
    'd3?cDa6%B)%4V$}p7=@sr{Rc@C5PHyG^d=c6isyy(aiL~S~tm|RzXGOU}$Oeqm82Gl<3N=y0lUqS#`ptc6>{vYHZ5Z`yp<PC&InU'
    '4rOGhC6?;2*(}Z>!ee{n|Df-Q`$Vb*6}Qa=1`SI(oli!1E)>2LoCDny+z)WGU<74yDfIvwGO({njFBoJJx5IVu$nM*bZ4t1>1h)`'
    'k#4Esn8NNFf8Qi1ZllMj6JTJnn=Qh~UeIKRSix0E#|;+1G(^&i1xTnsmPB%7Mrt&RMHzIhv2j@xgEmL??VD7^gS!?FP$U|JjY3A<'
    'p)F!$Inm(3`>I<x`eDBsDwunV2_xG^X@ZoZ<*T#<0|K4W_e%6$q3?kw16o}-dGMCwfnlaDJwO~i`Mlc$Ta_he!kl@cn-1#D)eFBp'
    'ShIK*%W`B@Ri#`>8Aj$9JI{h4-t(||wEyy>&Ex%};}N^E0k11pj`}iKY6Xv1fei=d$U&o$m{gyJ^(-B%4pJFEQ@CcmP$T|q70WP;'
    'I(LsB(<5_q7qbxN7Ki%yp6(s*jToMiM<u<|nDJb*1g8b*%9;^9ayr3bJ=e$cgZk0%#`F3ZA29cvzV6*VDvizLfnp6%J31cLxDa|w'
    'kO=X-0JfJ}RUIYO$CuUqjr`&q{j488HMF^E$o1ZMeSxvSZ|!8eXqEU{wNSEHF)FCytO|;UR$t1=vHc=9Y#X^njt?IY8rfIVej%ln'
    'Y$AHVYfLb8ZT+dNjuJFlFGn_~2Upe?6gZ>;o|0v;n1!zb3!i3+Z0S|95FVMbkiN{|%ECp4{*HWc2TlF8zP3OnsJ=zziyT9=n&RQk'
    'hI&F@k~O`dGm#e0>A<WuPL1Uws#Oi4L%vILeIl(MX&df@ln280JWKF=mEDt~XV|i7ID+NCZq>3oIBM)tQTBUw*}S9Z^?3S?2Wd75'
    '*A201WOdi31$!??atnBHW#PNyZWG@b`7%#CqKYsVvXMW4pm+a!p4upqUGV0)YJyiRcEKC@-UJN|UfehU&B<>^z6af?**cACRMqTJ'
    'wdlTA$=VLzUXy2KkqiH7nEF<f@1?p&me-dFxrbP9suEHpnRBaG&RhHmq~R)7OS~luTo>PzN_TRrp~BphRmd>5mR`gkHyv0jOj=Lh'
    'I@%<N+gVTxm0NBE@W7fPXFr=Is@$i?iW(d0RrJQ*U`zxpsv-kNB+Z7F?%eOmsx6{|nMPE&V%-{3ZEFXIzi!jV{?WbEUf82*eF=2d'
    '-o?&tPZN|@M(+TEH$1CE<_|GG#}Kr?{bnPq8KBl7R!Ze9LHMJWA!%UlQDX3V#FP>_u9DOt+XhPnD5Zm|AxPEm4mP<XeM|UWZK){W'
    '%C;lW9f%-zM-3R&zR5R6TAL*3;g0=<y0b4}s`9vKz`sp>wQ?m&ykCeixpF(o&h0ui+_EzTHWyirxiSSTO$y$oWZ`>{bsj*-wqvgv'
    '+Q?yy?-}4K39mAwC+cXbl`0fzwmO+}<%Bx*%a-#xY^;l}Heggvq;@x6SnH@-pS|8}2g<99tM%jEv1cdzD)d(F&nkhlyJ;-kYwWD)'
    '&c3#Cxv_}Kf@`@zKKdSXjcrXg{;fx^Tq_5=dbSq3I@Z-zG1o-<=}olPuNt(_D<Pdn1=ok^t5w;PV2#qbo6w-bq@kARTA->fzOclN'
    '^4EHOj?+)^deJk{vPSD2r@??VgpC$j@E}#R#WBSJd^zB6UjSBk;aXE$>py5j3+gPdzicoHm0hwoT{GUC&~{vh>q^y!!4kKmrU80L'
    'NFhD7PR(LVkb87Horou}ZZL(v`-l5aErsK+_l}M#(}`PKZg1uloe#bN*++ZNU)uKr%EX*&rD%7PHX0~NW?#K(i}JXd<=_}M!SrRk'
    '^6*C)M+vj;lp&9L&8@qn8v5>CeL=9fHyG>bs)X}rt7wWhluXRs!GR-<`T}8&brV3J=dS|JLS+Dhr+CHi4|$0RQ26KWwoJ3#bZIc^'
    'E{mAH8kmURoC>Vgx`gjaf4?8pe9*Hfk0aWY362n@bF*O)Dvptvj6XNI2^w}NcOdl+#d$m}=OJmT+z^z{{VvB~_$PDh??B)5psWzA'
    'my-z$C(C^pMSex3y1S$rKcyV?g~*x<)y2pfalw`ej8113kp6AIvxNYyn&7Gw7-67>YP?Lwk~nO+YJ}F&?y$ZSUHBcKz94pr+|j%i'
    'VEndvyWd+@6eAb$;SM}h)V|LsQbquH1ux!L2g~u=j2g%Af@+<q#ONZ}W2m5534>*Pn&pYOK(9l|c}N+4b*(ktpeYs$`h<7%Z7Qz{'
    'Q^G|iTcGU{Dc+NaNhu`Fmi%jbJCKsOb=jBl7SNfej+Ha^U32wH-v3IK+12f_YrueBu)5$wEx?GN0AaA}wSlmRyd78v#bPX`n4hk-'
    'w8sLBn8hcnT&L~5Az@A)o?=$s>&ePPtF_3=7JF??hFZ1MX+6Ik?!3?<s2jU`e12<{RW)0&?rv5CZqj#!mOLSUOtf<g7LH@>BrZm{'
    'tkq_Zc1?ARz5URi0vWsTQ+R1A8vQnOFCD)~vz&_yF<Hqi+%4a}K(q4*M+iz<xDD({T(kAkxQASyXDdf-9A@tbiPf&!H872<M}C;C'
    'EF-79w-Nw5@$JX0dNaUo-|EK@i0dNh6h_T8lGo9#1GVg2W4{jU<~j$=7e0^)y|W^V5$bhi_2jjm+i|gIsrNT3nh<rH<%Xut4Uif`'
    '5GUNQtL)I=*M-S(^Fd2j>!XO4yo?3CCP-)pK5gv!w54m;CgS1g3%qr$!62&Bx3Ku&IxOvLa3JrM#mM$WH`G_Y`77B}EEDu$WMHiP'
    'D+vyZpWoVdk*oH;olw<|*y=nkgtm%ysiY5LWd&qR?i~)MXDu*z39$zPi)9mponkOB&T-<kP*z9w0rVyq6VDh3E8pO?&7*TU1L_iR'
    'X&FFm@9#(*+QwD6Ig!z@s(`^KZ&vn2%Lh@?Y(sRg)S{6x31mXb!qGNq*iO7t+bZsnh95s!??6g{4`508LI6I{ad7@~@P1Jp@Uo|l'
    '7x8o*JxIW+=<RC1#0Y=a?uM5!Pv}%Dcm)R#?mT_|L{%Cfxq7SJv^d&(yFbER`U=OjTOuZ3xyNv@>LQngvZe@QFF#pfu=1K->dWZy'
    'vn(oTYSn>IW0J>9v~>f{r`d$_t_6vfo<|C#6KrlOw=ZPsjKcukKleYz=&nVe2HJu_{l6INQIG}Slx|Z<Tg(GG8K4nb{}0AmJYeS6'
    'U@`w`##$VvbQ5qywEheN`fpo!39-F9krIWP$OVj{<K1S3l{M}J_vi!mDDTVKi18+;6t_J%T|CS=BH~<C3QMdT{|8V@0|XQR000O8'
    '008w|NgweMXCwdsn2Z1bD*ylhM@&ggGhZ<<G(%rRMM6nIQ$<8yLP<_RQdwU^Pfk=tSX5t3PeVaWE^vA6eO+@KNs`z*enl-D;{irZ'
    'h@>>SF=rqjL_sqQebFQ}yAuptM-yn0eFD0%-3>_`ogDtSH~Zln;XB9K>x=XIUBrdY=hzqjq1oC0;QXlXt_DEO_~IUn2#G*fRaRDJ'
    'R%TXKR`oyo#obj^-o423yJ`MLEN|-TBEQ$^cDr9cJ9>Uk?Cst^JP@<=B1@`tCZJwY-iT?D*Xg@jEX$%U>YHU+iQ-LKiu7GFtp&Ce'
    'Z;Ns!lG&_Gt17Jqoen@6iL|Pdi+NUE1FZTwsRh(ZOZY)8cc@WaCV7?BS&>)NQIh52I-SpUid8MD>?%*@1BCWSTqfBZkxHk@s!Bzf'
    'ycL&a`s-DiPjAE`nWbV;RJB5yn${~oNX(1kwMgdK>vTXP?7U9XWhGJ=!;Kt-L|r5~bWp7F8Dd;4cb<xLc9lk4YknijbPA<45Fm$N'
    'K)ovMOrcRWOX`&BRuNQM0DUSbPQ@zEuF7Nq0G8>rPH>#!ZB}24U$2t9&c26!mIaRgO)8F`A4MI+02=0^N|SPW4PY*dQdHMT8DL0K'
    '*J%laBZ!H(%-%tzXQ$tYixr?!10P-#;#=_!{vjt)V1T%q7Z=G~yeX#1#cEEZf)R)e20x#}!#bS}#7I=D=@ck(xtfb|1vnS0`K(i2'
    '7jG3V5{VVSs_JqzMOr)byGW+5i_6PM<V7v6SBoUynFGz|Vv#0!mR}7}?mC^zvRH^XzFZ-II2PGrS(Lz$9GVfms!m5eE3cMG2_%=l'
    'uaoL}o?WP)e_R#0`o2i&YxTXTxD((}GMy(Vp{f`Ch-&~r5uhqPMj%uGQV$rb=cD{a<CL!!%NvnYB46rfG?`+Y0`d4)qr<cKmoHBq'
    '$EV|e^=ka$a2$VqGCKYye)jTk^b8v&olfWQ<>PVu?fB&M=;aGB6kQGBFn&CKbTm30KaL+Ay%?Q*7azWSaW?+d8Mp6t9*>`lUOhXD'
    'PsXS4=M)+v*1hi4JX;WiX{_dR%;FPE&cz_{t9e}wkZ#?6=k(>P6TptpZiSY_G!<f;yK%*{FO5OOm)8w=<MCqv0FB~5*xTLfbWV@H'
    'ela?Gbuxyb5bXWWAJ`ASI~(IuuiD+a;)~AnqZg8t<Hui*fd;Q$oFM=zIEIN6KN(XS1aQAYPfou%IePIFe&3V7fnH;5G}z?_&qu$C'
    'e>pz-`Wpnb_j#uSGbesDdhr;6+}qbb6}n&WlUIjN$7k{3=y-H^boL!Keb7NrhfwwC@dySHACFIn=TK;1ekKCVJI}`_Frd?;=SR;*'
    'Ck$_Q@CW+@@%ZHB*~_!<j>qxy@$*L@9gLTG{PNY=@vF1=DL+3O9X+E#ot=zcoF1KlEMbcW_d7(U)3ec|qi4_sp@t=U@$T-fSN8Sj'
    '=mp`hdyk8t?)U`6PgkMR2eRSe%WuXgwDIZa`SG){;;K_*K<;xR8uR1$$q6u&1s=*iXI|>Dos6K2iexJq-tp+@#6_JR<D@uw`ONA{'
    '!lTk}zI$|X^w=%zJUOBHc*YY7|7!k0rCvwCr~Bi-`<vhW)qm_p`q%IOtN!)7zxnNtfBhR>_NTx7;qU)c|N0NV`Qh*MuiyXqZ+`fP'
    'ztv@b{pY{?-~UGc`uG3+hrj!`7R=xO<$u;?|K)F?OZDrAfB3T>fAc?d*<bwj$G`YrHZFhlXQscugvz??@Bh<}|4sk;;eY-g#<~w`'
    'XO>=yq%IcOG{#9A&p?^=mdVY$NM_&%WYhW_bbEvfZxWGqJRpV87dsEdiy}`C2q+c|Kr^R#Jy^V+Wo3_lRKv4!Mb<N`>bQ7KKl{|A'
    'PEl2&^%-(=G+}YIx&#~6qX+z5+!5VDy;yd=W`nn7R;MxQF=iEha0~++L!|}*ediV0m86<x+3-m+uK=G6>{DJ3_xo5pEoPwFhuu|u'
    'x${MrU~ykXH7L{NJej6F-7OPAkq#^&2zz`9eo4<G4v>v$Gt0mys9}`SSPi&QkNY6QO~WmgY2NFW7u`PEgsNDTQ%PN_cMW}r3$V|x'
    '#lcV(1A57<_XQ}Hz1{u$@=xD1GTjeWOLS0r1b}-kQ?R$WD!)$O@wXn1?GKGvr2oYjb^f99b58SQ37$aBJ%JIYVqtqm=(8-r9;9>d'
    'dcYTW+57fsUwEF<fb2h!dR1Q)z=Z<=-eP@Df|unra;lz8s7eNmTCA_4pv2&%0;3PWBoFdgQkKb$1EQ_mazzgiEaUcv;Px)lvgSI-'
    'c0#@fW4k0)Lrp_-N!Dt$=*@wlW%0I8#DFhQQDCEi!c&QnCJPwUy6TZJJrK#@l$@QjV)^uId_<j@af4s-JqUM7KPQs|o2&0NK2nfO'
    '?H;iyEeFWszOF}3Ce@9EtbzCvE`z+70k>ejEh;IuA0+B9FY24Pk^<2qr!ua<ttA2y#_ME9q8qMa=CvZ&@cjJ;!Zb$QfLm9o)n$JY'
    '=@yFB+qdw9X9%+KeOeZkRXq|jT>W4X4DP}GezU)iYi$YMa5s`FhzZOS*HD-W)vtpV$}tGVdXyHHZ}6Yf+IpbJtR=8IXqT|aokUx<'
    '@l1t6ec;jioUxsVJ7C-0njUS>c^ILZ_F7VxW|wl{C;@>H51^>0M8DU!^e4{QVH0D8s$EYbHN;;8lAlCkw+}W<qrz<wl>i}~cI!}4'
    'ZB@4pDvFW@6*W4Eik!OS$IAt6yiCAqOB4GJWCYE=<Toxc(-IXDN!u^M^FNXgxeCiTtAAUmN+IJle+=XcC^ffEmbX@^uE8IeZ-ApK'
    'Z3YCoHl4}2Kr&jdmh<$yWkR(~w23x>C+I2M=l}<<gJB6e#mI+33Tc`qi|R{}W9Wg^EG&-m9ZLexBpRBc-T*$LB~g4B;L5A&+hl_p'
    't$Mic&}DPYqJTP{L9#d~D`oAKvRrl<0A%w})(Swfm?$eH3t&wNHIu<3D8qhUaa`q;i+Z*QMh=S^1o$FvvSP({UHl0tB!Gv1I?DV3'
    'Q*u%g$)GM?r+G{dsvb@VYbwGdmNhF&uc?pf$Of)HxbDvKm3c^u=nT2ya2FIEJf)dSJ@xIrRhysQI{?%50UAbWnh<^aBiS73rjf!Z'
    '0@;CoS>I`|nJIPfP;qm>e|!D4-Kpkwe;!D90R2{0zZMlFZc6(~>>We#i=l>SKeu#ml2xe~RTVgaP%<vdqU?1gsJnV<Nlhw;AQo9g'
    '3P3Jg$iI@KLK!oJQ~+EN)2g1FP4UoH2%mw3p1nMdpSr9H<H_+&g<Se>3Ufj^<XuOylKjT_tPfQmj`!-D!v5_sKu{VB3bA&b1xbT0'
    '(p<^d)n!USU6|_NlJ>T+Py&2+SQZ|LiyP3dtm=)4()#;RGEed;pfpRNA=p+}WMos|;yX}0g|wF7-6V_D#JRr&&75HTH7|5fQz>vD'
    'C=!!<M|$o(@I~s|WWGuzksdu8Jss~$WRrRJJ%@@HD_A>TW;L|t0cc`js0{=hhC&*>*9#bl$cv@*Eg$rvDCV(|O+ATKBpleC=Bq_o'
    ';<{18)kC*9-&o;Z%#+vY{zcD`4cRi1)k%_vUhq#bYsi0e`~E;LPBjII0Ou0z2~%Q~FO%u(i>$8PzM%-CxEEwQdJM}V#R`V^1<(c>'
    'lJpI`^Q^AtY1cv^sjzlW5e^qg%Nvd-IO5BANtx9#{&=}uWQ-Hd0^2D^r`Gxn^CR}3O^f+zkvoswl_v<B88OeZuS6(jYL+`C_bk2|'
    'ie3Au?!QrDV_^#WjkPa7$L*ORh2aPD;%dLg>rT*J)V?q7ik|7}GY5FTuLgxcu&0(js_Sx<zeYzF>U|~$4uJW~9btum9VRW3cfH*R'
    'CU@TR0>Knc0K``LtS6y=CQS6W51&wc<Pj;SLyoJ<g^u2TYQz~(NYVGCKn5<8*yDp)KWo%A`p);R-Ckm_+%c%9DXI-v?$3)vN#VsR'
    'oBOf<+pHr&*|WNB`u17gR#InasEEWiK&^(m+cY&ERUO@Dud=sOc@9|_*7^nez5Rx=42Beps3z0tYO$Ippj7M*T>QeFSSTWLW*TDe'
    'd752aUlgSb)C3K)R*WiY;~MI>2m)1hNJH5l>LF@84z0MGwQwr6uJ;v!{SEE>)xR3O-_Z3V(NU%`9yFlaY`HU3r1%UO^!6HDkDiuy'
    '(^n++BC)gAZvfLw(&2_}xTKfw|KzyjQ+r!3`P}_~&n2aLKAuUA3a~v1Ro?_rwbrq#^=up;VsPb8gv%SJ#&C#L{<+bN8kTW0Eb|bP'
    'yT^({do>0TaMa#q)o?H1wb)RgJz5xYe;6WKU0C1pchHWymF?);C`@e2>8S2rfIveFMYA9ya6|rM9+SlzdaC&0P&D>*qZX!lZKEbW'
    'j#(U%RkVmWK&QRe@4F#aIrw*ZQG!ZeWb>rVYFrv!O218%B(plgO<-As7fFTwNN-Pk^_6dl#Ez6cNy}cZ_pb@6_#=kcNAW-i{Q)qQ'
    '2L;%HN8>_Lb{))h{5rj{#KPdj(JcO7Z<9n~Fc?e%m^wS%4MYiwVRjEYj)dt|JbcIx)fTsgqzB}vMyjf9r`{m%Yc4eWtHU|0gVGYW'
    'e<bqDCG7=y?$9D#T)@&nx>nl1QX)({QaNUoyh$tH|8k3C+kbN_f`(jzNK|^8h%tKSM8wx@AL%qI$>FsdN#qORrjZ<)-ZNr~Xn#)r'
    'J#c3zf%S>k@U>*y0SkWLrZDTD%hi1DI7T~rVZWt~{-}mFF`=zam=mV<#R{;l)h0wk;vFR3fABe|y(^c2`Z1|ij9L|CozBc8X!w0b'
    '`M{JM&XdK(EK!c)f#~g^xm1L1F+F`9OVb)jO&QDMB#exl*g~haT@c^YUM+*6Reh7v)m^%V7kdKiu@|FUT<I{#Hf^>Q##Z~y%o_@2'
    '0x;UtaIhlr)6FnU(vnHDO`r)A-^>;>r@-l0lNIY~uo~Bc?!(B(%(T8ptGX?WtjaCB0mVCe1J{Gs8UQJ6G0=C85C=J>&UKqfpKN3('
    'Jt)8uKj@1e2e}q&7lafLgQ$JBS}3pa0qwcy_-B#^7P1e0+BV1AB)<6(tc(;;Xxf5FWmZ(2GaEhV$OkWd%SB0QQQK=o7;YWOU@Vvn'
    'ph23?dP)y?r1F?)<Y;KiiY@7l{+pwftyI@$hFiACQQECYwu*vk(WXoOkrfrIC1i%wPoOQqs3xnqR8!}Z<|;zYM{d#=Uxl*ynq8Uh'
    '6b&>3bd(EhD8}BE$^8n}37d8wRynvuKwgzgt-`BrEZtcCo-YzZ`8V>#U?~4aZQLJvzuPKW>>sw4n8ubK7+T*g{2T>6^z^mk!B@#5'
    'l^Lpaa*@roLW6}c?hHFVQpD?!gac<zk-af&MX@ZeQ_5vJ&#p4euV!}%7JPY;W4NbBJ+dr=FKl|^M=Gc#HA<!yd`U&n4cE>c!D`Xj'
    '+?N!8%yD}+u?Odt^cxe3o>Sakjs}*A=sj6}gq1I&-9K9WJh*RrEK>XwoX8oW<PqlhQ=~;Zve#(^Sjs55@mVb?j@p^Xo^2Z=qwv1Z'
    '8{B|VUL}pg@+%!f9m(kd3dP$RF_>x>-Py=9dKufI-q?4wL_@2)lLhz3O&8wW3z=9{C}6ZK!8><bO*ZsTEzKMS1RTNgfH{s04-^Sx'
    'hTQOKWToNIA1Ox70CRtmoO6T8mfj6BRcYHsn{{)?3_3J#BpU9-aRlC)xr{~Bm?o&Acuo6D3TdS?Oi$sV#c?$+>MD+LUEZB0&@Z6Y'
    'jYJpM!=T#r5;BgnJgeiFmWGi~ReAYu=tK)gRY-{z{MD_1!0i++xq^VTlI~Bs^V}Q8DrF$VY-V|BUc{YMiAlh;7?Iu3LIB&l7GG9u'
    'O+wJ^&#^5cr<&Yh6x_uDF~gsO8U{{5hcFxa+SCK?7B5zd7#l?T7l(a^w98}&AOpRTy-LK~s{{J~e9!lV5XM6nrkCKG&Mlm6R3=-E'
    '%ibe0kqOYu%az(jZBfP>w~tuql5(|$T~1`#1u9&-wAVb{&^H;JO>JwGwaRjnF-)VP*QG5m7J!6A=bYB*Rxi?nmPvJeSKp}&6dmHn'
    ';A$|I&*0U%*lFjcKQJ09M-SBqCdA0IR3Dq6$J&iN#SMFXGK*`S{k77;5Y>YKhrMjPb<pgbuy$}J_gSAuVEXcY1F9=c?rt)lcMrt-'
    'F3zY5zU_hrrLoKJascv|LO}k!zPTtf`tiXyJKZ|TeomMihWh_WX&;%C#;L2<S#2`BkVKZ0n~hKf&DDmk4CC~7g__hrb24akprQ6X'
    'E$d3N7&hdaAO~i~M$ihI#;{$~NymqAYP9rlYc^%Ul?@HmK`t$98ViYP2`es2a-*pj$>|eVh&y>J4$cGuTtsdftV1Vd11wj2keZNS'
    'Kto648bAXG;wR{3;)j#6RsK3+JPFk~mr7&OjBn{0tV*Z`%7-R(GYmo1mA26hEOxXs(JD!|vE`zrkyKo|iIInm*_NCL<sTw5F?cN~'
    '+F&ywo91(t=C~&<^C&P@YZEmRdv*Ydvci}bj#0pmR^Co~w+d6fE|z-_FgKn}iNm71HbP!&#RlU@0i=8T9wfuPb+9yh)&sNnx(*tT'
    'YYFNmR!D}RX@<AJ`e6GiPOcjt^@@{xdR>&#aa70iGkr#c1c5hZ*19de!RHtZeZ?(IY5Za8(+*77R#BDfG?@jqZ(OZ|Z5mpPZYQ8~'
    '8g@>lznI;}{4`u&U}+zJe4(qf?+M|CkVPDdRZe*KM{WI_AMEX`{YJom*HQi`2uB;)b%$D|o#rty;eI9z%k(NkGe-Fayj$GBEE$}Q'
    'PQD(W$-~DXWNg{8+&N@nEO9}1i#x!l7W!RPA(rHdXIXNU7nsGX+sGojnL$0q;~5pH2mMTWYb@gIwZ||~q<r%ON49-IjW$k%ZGHIg'
    '4sWzJT-NF~Z=;>B%3`%-mQ&12j<%_wks$4${P{%i4jS{X)#YT-^E^tk@6obeYi=#@u)}fabwRc*cC_SDG%!Qer@3ymU^R2AtjWmL'
    '4_f@Boo%=8G$QUMiHvEr@8Sgk1+u{i8CzkvYEyL-7%P6lm78_fW|N^9vamEPKYqIGE9xs_x(A}E;F_&4<4&DAK;^L2K7JDng%b@~'
    '0T5=R_QIQ8Apph;pp~SFOs}honF&zY-Wv?mmqk$VJjk6UEp=1Gn2E9#|8%=HF5F6L2ogy?C<<4AkwUke8Tk2GW(R&+X2^%&(@^BR'
    '0_*yqxt#DQVc<#6mvpu~`dO{>)h^?j4pg)m2>4l0`j3};y1xq!_wFwIe;@vRzROdPZ#N?IzotGlkS#8fD&3eUm!}E3{8aakM2{=)'
    '?NbGL5^+hlC#5=Hhj-eXO|)~qgu?tk3Fn0Sx#b%+;h;v5r)%=L8Fb_~(rEQ)cn=?91}7%U?QwD(FP%BR$RkV>@doq_Ip%&Vmax9<'
    'V8GyiQkLgAvMVCqMVddB+;Y|@{ok6`X_ILW#O7Z_;)_Wm<?JWtd(x=cGL!7KB-Qn`Fvg1%d?2f8I@2D<?gZl%&F6a)M^fV|T_zZo'
    'ZUgd*&~xc%%e}pxoShHN#KT~SjUoPSbh$CD056;(?XZK|LEgC5ZF9`YG**B>c9~6MJg69RwpA4?yy$87Kr|4xTyR3$aF7R}45T$C'
    '+if>P)9utCRm<k+t@gHYSQbk@1E0Q2r>mO!CS_r&o6FMZpnSYY>N0y5>kHGM1z#=WtQX2v-UFW*d}DQS+2BR8NGs?(ZB@K)z)J*j'
    '^6|f+t*WVbS)v1S**!;A?VOIEJ=uY^-PuIEw;O)w>f{ncV4$Hi@=M=$?RGE@2TVsQhH|;8V!WnC$P2*;DnIXozg!jbH|i*_yalXT'
    'T^9KDd1oc|nguQ+Th|U+(B(gP=TFrOfTX)}__`qf${%yw%xOoVZln%!soTeS*|lzSQ`cgdfMR?+Iz8?BQ|tsJD_f*yf{lRfGn&Tw'
    'dc@GZh<x>-+Vn*iDPtu?v}9j)dJRG)?(iefsQLljjzu?QHD%`U=xj6*NDfRkdaocKL>~k<rwi}iTTEBdM3)s=&()np-R3n)!Ap#!'
    'b+IomQoYODooG}#DJPZ<k^u$uVqBLOIq!W$4LU>~85ksPk5VcRSsCMLMzS;VGb0gGH{^d?m3jstDRc5ZBW}j1aoo#jh@J(Y?=0@A'
    'eq(h%puN|g3z{3+w;HthB#kx9n&8#Mzk|lIgBvfLusDSGD&QQ&3;xvICP;Vp`M%YH?h#^w@m4cGFypXUuX>I|`?U^3gNZ!|Kw@K8'
    'O0u@>NDa*DhWpkh)g>y{9UCoIt9S#|&oU>_<8$6T{mdrj`N4h5t7@T5<Pk^XOrzQkV@<Ey<7@b_23tj7ox_KJ^dUU-|3gRr4eu`K'
    'woKA(FJGN0%a?yd^P?B)nmKhw>sHOrj>g@9fW*eJZa<0}5GzfBNRK8mm^H-F>?z)=J9ERv*8N$6v~_2W@ZGAXTaU|bv}Io`a&kx}'
    'ZBaeZS)_b@NjSH(mG4oAVAde@0IhsU_2`y8`?QLJ6m-^niv{_aY!OoMQK$9Ztk<MP0L!GRR)Eqf&%gp%cRQ-auy}DIap;B627)}F'
    '&Pj6a*)S}RIEN4I*Z0}7fs0N{4KPTTscY&S0{=`1HArD$)Z|<cB_j=n{(8l0(eGTN=-PE|H}M202+bb-R^S>$jd9tG=VFOQF6wGY'
    'tq=3i)4oVyHH0^<x(K#_^aijUObzM^uM8iyp}o`AyF2MkfIbih2u^FC_L~9t^RVxU0w+MnoH`0n)~85^v5$VD4*D1@0yOZQqOBE@'
    'PYp4&c0POobWl}NV`eu?PfK-E&k?H@as<$5BUu|BZS~h8qU(A>uJPJw;_3>vNwaLr@!Tjx9!)kwTq6(;NSW1${%0`J5kK2_pRVJy'
    'Zgw=vB+3ofG~CLkf$d&nq7ntGX#nS(xHQp4B<p1{SDds=H<X@lN*ys<0Xwq6ru>kJhg&R@cUt=2lpr$E9S2fmR9}wdl^8>^W!CJ0'
    'dPkteU2FMCFgW6;Be?)&Z?Fp(II!gm;mho=<XKKDKAGml>grk=6-)cmf>v&eDcd5i9q{f*w<C@X^O9Ut#e78p$FS|ujV18LP3mjG'
    'U%-N+(yEeTsJ6xPfx9=jM-3|YYTRu4ZKWh-FaCA!ff4AA6sX2P9HrLUgEx#Er%(1K!|+bA!0ot-1D3w1NI2dd^A4ogmcRKtSyna^'
    'S#H%m6z+ZW8VX<ViN}VQc=K8ml5(}>N@+pC1G^Sh@~s)MeHkXc0K`JfNprAIziBA4pTPNPcl_aab~EnHQ(a&B7Sk?h`G&aY#E4`S'
    '&e-VVMu>G?faUi(vlVmj04%1P4e{k8J*RZQBB(5>)T?XeIVm}n;>W5=C0<Hqnl}gp<d&MNUK%pnP~pDZHeN%})`e8V+=EIX_Z4&y'
    'y7d|Zo2CwB8Z>oEJ(`-+wvEPg+&K)`1axI^9D3@uy`|*Q=<w;wCr>ywP7Ptv)Y|Q>Kp&6J&c-JkcGvwp0Ya&Ms`OUyxM_!HH)S#M'
    '{)?T~=tPi}^eY=n=~0*g=jVx8AgwJ=3)Hs0jdr6q`Zy9NOsTb03STBVr0eO8Q{!AU>MVYp8%x(lJ)`#UV!w%ybN@y_y*ZZxgj_Pa'
    '1_9RFK$c#>2u}=*mxjWA$BsQYFa8)f%sC_7Cs{sIFF4}2+tgrjnlD_UJreKzS3BPApdz`%TlDE|P`E5quY%IKFA?pi;CrsV71gg-'
    '+-Y5u$rYW2Wc@$rI{J7C!(ULEV?voXUWPLOuH;5u_i<spWD4(7@?RfiB|HF<=oT)DG9^D_&KDlArGAs*+q-f)AdH79q5Jub=E@H7'
    'Pe|Q}+c3}&4D6e1hA-(VQ{K;#%H&^K!y$~b{0;Ciq0CO+9^)M*P7c3IhhAU=<y~X5?m9=_)9Nn2smombF-?|!Hy0&NK<s1eTt|xz'
    'uTLg*3EEwCqCme>>~&gCuicki6?I)Kc2-Mz?H2hWe%F#R*!Pj4prN09(-vi1Cd+G}b&2+jULTfW)eL-Wg>XbDM#4I&3LR^rvsbet'
    'PoLl>osZ2T1yeso6Uhm2JLaG(MHrb|zk2cVBvMO%F)fR#+L0+r%6p51<%dPQ{9#7$qJYci={q{Z>LPK)`}AEC-n?_~lO+w};qbxk'
    'CtsSb)k62q{wK>Xq4e`ln96$YC=c#SMnO`WV6j0JXi)KDvE9MvpELwxI#04iOzZ>}BT^%Q=E!<^T@`rcnbZWK7oO1@P`(sdEoMc^'
    'N0@Lrr2GyvnAQuFwkgb%Wih{jpZHoiT1pTh%QOM4MoZ>L$A=NUvMtTil3A232o|aUTQk^a)p&oksT+7+aWY2F+Q#iS<dur}JvCU}'
    'ddtn4W^(hK-Vr8u-eq5b?f5MkhY`3XEVX@q;O_08>wW#^`440(*r){<51g}j`pl~XLQhi%Bfu~vX1MX)sA+Qq<mNKFT9qot!eb0>'
    'e!)}RHuZY4wzs9nZS6>Vb@j%#tf>Mgje1&-Vz!6prJJ6MW&GOr9J&YUR&bx>ItvG{Da5h3322@Ql82OebwPPUq}!lf=+5Gn)_!8{'
    'np*>zYm}{Y4c^0RsBK*h9IOW#EY;QU>fcZ;T!o>>b_MHczM)bzv2GN0+s&)%7_Y2BjP=cTEp-$zojdhHb?JVYSYH@$5W1Sir=qif'
    'jF&h9&gI>>faLb5gRQ(;Z0KEu6zI{cyG{6E!@`)U?S&X)VqxQ;xG%%FsKRco`%iI=8#oK-dkdh+--3e`qaowtzQKvTCU?rJMYlIJ'
    'X1$evf(t+^8zodvFCm?wIA!hEymsy2zYD=CS<~Ldf#+>gH@MjF%TPmb%>LP0K>Do=AxQR!+Q8UjYlE>77rT-V#j(0pYQM*6i}D#o'
    '*0P!AJ8sAYmw0?6V1O&Ne#64)H(;!V=x?*E1F3p9-e3T1U=L|4G&chM7)&MAtbAWz1U0m9dhmLp1_3wl+yvQ?5asNKTr&z$2LjV;'
    '2XE08Gg(^$(OZa*1Epohv;`M1$g4Gh>M${yi~c56yj_BDB-E?aYB<RG@}s;Vqh_SjN{QRKeb;l00#&uKc^IqSHe&3%<XSCRagQ)P'
    'f_JC!=v<S3S(GHS((G>xGJDV(VSav}&!!E9HYm8lly^pXqO8}O;Yrnu4Q(Sxp^(yTC20#7&c@bl<s*1W#4QD6L+I>Q5)!_&;^Rf6'
    'bwhl68EJrMTYqtByJ>FdFlUb{3{@`o@w|b2)43_5kVC-dLyt7vry~cA-G-278`!aBkZqd^;bG`-Bp!eU(Z0-5^=d8NNTF{IHFa30'
    'F+hJ~Nrp3B51J`Nuc2@3MB%&W-P07hMaV<5I_UB%t$a_OlLW0}B2I%xjRqjmw7kTH)lXR<0j{frmmlq*aK1au@N-K|jGx<1O@E3>'
    'WbIQit{!Q`?Hl0&ED!q7phi}uexsWO%&pcMQIKzP=9dvjU@V&VohG08IRvJ_f6Y`#uG9`Dzh%oh(&`kn#&^ta7AX(wcT;2Ndd_cm'
    'St+Ad@|#sA-!m3d7%(tZ0GT;ZK^?3xFz7a&t+wgx&Beys!8w2yImdkLqe*7}NS#qqi3t-v`agVcxwm-gM9TZ{eb{+D7~H@7Ai5S@'
    'CGEraEsiQTL6rwp9B1_44i?#O`EJ2lr6Ek3=qb~{z2rQeHh%{PxB>SdyjJ7r1LRRU=4$&vK6`a~Ha-cBvDKx4{_noG-t+9C(|hkY'
    '*aw4qpM2;$m-~kLuwSX*0ral@4YhWwY%_2S0Zr(}MSw`D0-w^4Pbb(tDFpSrne7CXa8wSKnt<GBeKJ=FfRPJ^upzrE1cEKSi+5{2'
    'mjqzb%49pM3z^vTpL;j31m0HUk=Z8oH{;RcyYCV1hY4+c4&UQVL!WxLF)-!39taiQm2I4m@28VyeRYTRd%EQE{8Q}qQ%-fp2l9r-'
    '^G{{HPbcRGUrZ(+tQY-lpv1acW^P9pc|p%dljdg{sy-X|?fB&J(V;v@iuOXC`qMQ|N8gSocwo>d{txciVCRwnnH-A8UQ51bK%asg'
    'l~*g=!8)cwCKp%a^Npcey;)jK%WO#pyW@CPOyjt3wM07|C$dSeyR##=yCNZPb|2zaR5ExxelmLX3@=DJIevB8UkgHQW4SOC1bHlV'
    'JqX@o<$ak*(BV6}IadKp24^QDOndugbaJ{D66pW6aK0Tq+X9L{+zn9VDfuqC#GqcvRqC>nK}dFDen8K=<rfb)yKElN7wnOej5?hR'
    'FDuUR<Vs8qNE{=eIPR(!`5@HJ{{>J>0|XQR000O8008w|>~Gi)Bo_bx%uxUUCjbBdM@&ggGhZ<<G(}%RPgPDtMMPgiPfk=tSX5t2'
    'PEKD;PeVaWE^v9pJpFUqwvxZ=ufSuc7pkEd=kwmVRqrXbl4$DMKHEv#(daOg2+3?HQjesZ_<X*<{dN}s0g#kz=e?QdX=9nhE*ATZ'
    '#X{fx<=Lhzp3Rc%naHl$`lh<dvzI;3^WGnie|^cG@4p%yuvxyzViB`UM1?4;y?LHh;%mjKBFf5zDA<<-;5HSzii((h$>E=sD3(dK'
    '40}C5amW^kfkmvWiac8~7$FKks1R+Ul$FUci>gf_<foL)0AEs-66d<etGv2diyk5tY!M}?h(o0Bh?Q6Q7eH2BMHNsIiwq`)zl25)'
    '53@M`!r}y$kXLMxd<D!QQZ`~qNkbP2&Y6^X8dXW2u?p4+R2T3PM$BNL^Q!~)S%@_ar$vdc(Y#_&{AV;5S=Bo``*m!VQ3k9KRgs8m'
    '!GNw+PWUzj171hP&7R^VaSKT(^3C#!&7<`imU4XYA?QWGu~}XeKzW{}H#l!n)Uqfy^SLNXpisn1QHE?p)MR-qN(QJwSl1vKVpj}e'
    'xWsk9f2aN@_5-p&#C#4@Byj|5?FVZ7CszJ_1K_~hcfezmN4}sX7h;)|6^gA_%YBKkOk{DXxnhZQZzUoUh2$P9A{c`VjexxydV^8`'
    'UF-E0MZRL3FE+?J&RMcr=LPUK19_1^%3e=DE0*i1D24v}&oa;S=e(4dU`^3Hjmi?JQ?Kera>N>lNt2m=dj@~X7ocQBnS4IXZt97%'
    '&1!waqLO9n`WaaXhjkD6==b5_CI9X8{D@zS{_ErD<Z#5_pAXMI@Z;0N;V}Y6EwDp=G<rK8UW|_T+wsZp{11M3dU84X{n7x<d%fP_'
    '>CuRP8l7K^Pfyr@c{TiqzdikUas=QS?w6Aj3G4NaM(>6nk1zT8=mLIS03a^Y_m*k0B51*tHgP32{yEDysO2WD$`Bdr^?MhmAJ1Va'
    'MC?{fa~_LX5|w~T>UWKCE4HKU*kT@os)5o7o<^A{TS!KuBY=XD{6C)WKkxO%z=GfT+mDC8j4t`%@N9TEzWf75ym{68b@)3xIXN01'
    '4KGI*{A_eiGJ==$5X_9fg?ATV5uGRq`eZbI|KaWFIT8x^#wYw@{OkC5cn$+VYP5joZ~mRJ@7SBy;ft5w|HyuR75)`n!75_WEC&w&'
    '77&ASfg^bF`VF`MSWEBX!|)sgclz=2>?6nxu)KWHBmAH}qzNGL;rkK1*biUq)0+>Y<0Amz!;6d4!}0JE^Z}=Ty}$J}e?J_b5Q_bm'
    'a?s^)e9X^=V_MKWbRU@!s8Hvp#}@qlYxDNQA8*gcNAAmBFBS_}W4=n}97V-rFd2Ux-K2RGAAtXzR}+W;0h-k`AR9a&+4tGr&+H`6'
    '#6ge2555S&$ib_ItIu&#`0|f(a9M0b0FD>bgXf>=&pv@v0xb&^52zt<3`xA)EWp$G^gw=QPnj21tF_kv3%?XeB{-_APjB!C*AU_w'
    'O1%h}J1fyeMddt62JfP@1bQI60Cj^GeSAI7V{jk?Z&NMy{^}7fIagkWg;=K$Ec|*}$%MXQ-PbHHI4XyqibZt*cq@n^$?{5mCN9Bm'
    '$)r_Oeul;R&)H8uffz5w?@xx8AJ0dmk}#A#r(qC;HbusK|NjUn`)`S`-)H|uDEc8x2-dpEDj(_in{kx%FFO%19^%j#7Wq|9ovBCV'
    '0ZTy=6Z)sxtWz-|lHs4}bV@_(5Cc=JK#CAyvyxV$7V*`JLgx8wGyg0q4qSx@s-Dw}zd<Ij7DaVKe<9Q6U|$fFI0aI_6zRg{lf{H`'
    'v+`$op860|`xM<VxF+xdpu&1pS{$=YlEz#=<|yT_zVd4a!1A}`=?>)sslshuL3lf?gSyO(2+@x!eUJgW5UYsj02To!7{>l&wc1qC'
    'EEOS!NW+y<SyF@Hfs_UD9`xe&jzGR+M*@QOD#_qwGA9D|AP=Gp4D$iZm*52^KbelyI6JPh$kULpAgd6PCtv|4Qv(PAQBfetnlWIv'
    'KxEuE%ug1Sb?NulQJTaPg>7nvk+#5?B-@DkAx`{R+~7>}a0Ya7_zR@0N$9)ql0mR~#i_6q6-Y9I;Nb&cz$Vka0|2z8BJ<_&KKrRV'
    '47ih+i9!@?7W-;3{oW(21Bjf|XeU!zDW`Qhe54`Dl#BtP%k8kA`tiR^UbZa*?@1ehD){L4zg4IPXSiA8Z(mDyDU?|Ke!t&ALkMZa'
    '9JUWeKn=ND2{8MaZAleeYKkZ+1sg(YSzul|g8aPjJ)M<*J~=V-gO)&QUV)*{g@Cu7nZG4Bc;LGagC>Orx}4|W@sxTsH47DM>hRhS'
    'gd8^#a@JKQt0V>Ws%|I(0TvUDYRLo*?VQxu8g^yt>eGP=MHcg$v;90^9f?)j?&Qj~-T4hPfmvOPTOn+fNLvPJw3@{c1m2`LVE!Kd'
    'p6pXP0w11FEy&uEYxQ@m7JrO@g65)Jj-Vj6lS@H}=$srlIj522)DGuPpz+%T59&`r+b---Jg`0oThw#VP|SLm8>I&rUTtrROI98k'
    'V~a9c@FyElg2e_ZH?o6md4+pVo^Pu41{9A*P`EsBmn>l^f?_15z3-u>@FI)W<yBq<JqpTXCG+q%gs((=nXi9QZcI&sLUrH!joiF%'
    '+%r*Qa)oK_Z%f$R&qbh%B(Ae<Kv^D6(f}kVVkQ!gYrz_@rDHgYn$R^CagBj}F3|ZlK=!&!4f5jWEq$$EuPrJxddLoGLCEJ2C|%}|'
    '<4!bL(-3m!709%0uyR$}ak~hAsHyDRx~&+Y^g^J%pwjB1gRc^I%)xLop>zb2oJ@d0M^YJn1A`r_hjIwOCmFw2Wr%25p3-V~(5XUl'
    'Xn6(OiuC@mq>1hZNHVL+E7(L}!dCOni_+9PV7DH6q!K>u2h1bF)n`SY`b(3b{=B-G6$$-uXDrpLqU4{6Qzn<|0tA?EWPZ;6mv(Tl'
    '68u%0g}4?{ccQS$KMRlmJ}7<4nVqCVjV!H=p#ISl*~n|R*33bauZFQ&D?)ly<?xhp2Aau91~kk+K06?*#{)LZq}mvX@%$=5yRWCt'
    'Y!x*|rm;;O3|d87I2yWZz(d^FxglTcZVO3Mt9M}`-?vT^60%Ra8z_D2@CU#izx9xaArymw0__}w`;smmacM+bSfzh{2CJvq1qRs5'
    '^Wn+GnCd63!5w7dPfOJL2RD%eWylj+N1Ff`Gf}oTZD&OF2x*Zt0+iRU^`zfDTpMi-V5!9xklM0q7+Vdt04e)#(*^3rI_I=(M(LGu'
    '@mR=fmV(T7wN|D;Z_OoJ+W`jRMh?5$r~(L?KHDq~*mFaRoK#81@wE6;dqfA`9U|9T<?H8fcp>J}KRW_@W)swa)(omE34rM3iv}Vi'
    '%3Y{xS?$DS$#@qsxvF)#DY+)G3tKJxEx7LN;4OKrV)vCuW3W*km1RCpsE&VMN=Lg*8riC_s34lH!z_-9BDy)y5F4T6?jp^j%Gv@s'
    '8{tQ0W@;a-p)d`DKMjG8uVk1sj&Due)U2&(>RhYsoH`woWQ*P@wPDl_j?*sBq=?<l*`h{m{Pe1Wj(0VwZO__k|D_ZM#2S?(R$r1H'
    'uow^g2JnKU`sS71D#$F-m;h+0+A7F5rR`tj_Lx3~VK`Nmy(q-rH;{Q!anTH>I@&`M%59avV26rtO#>g|7?(x9SqJLG5M85OZQD1}'
    'Kw`^wgc_-;NJ^}(ZtYB@NCR96n`!0CmaD}dPX=%;fE(~KmM|n>(1u#CR|#JTd9><L!dX|a)MHu1HhcAc2O3gVUe_}`JloDwzq{7e'
    'g`jp606OWkmG+WrU_>lwH{2|ZxwNONA-Az>8>(Hn>bef#YE~rffm#$`31I1MNC*ziGl*_vcb!k~-Q+ghbS<M6w#LfMbSeuVB}LUV'
    '+PXD<;jsY6P5^(a-GaOB+D*5)!G2=<;hWdinM7wH(JY;T*F*ah5$u}k;vvqr<wWx@4?5Dkj{vKBNj)2@q+CVS{K|8@wY6ErqlMLG'
    '#cj3fV2QOCg=CE&Y+G`QUL9ji`H8PZ!IdR#VTA=Ra~wKk;nd;4Wk&=6(^;Y!d7aOr*(SxaYfJ(;thz|Pa!7>WMMV(uxKC|>rHT}r'
    '%m+6Nj#l?2geTETln@HVR;2+ll0`C?ohAcY&D6FUz1zZ@-~s>M#pw9m9<1(i%5H7IJEIXuKv-jG9edq+HXN+OLDN&gtXM-Hh^LYI'
    'Jf5)1=lu}uB2TY{ueE^A<J-g4i{^M))8cat(9u)S4H35?j&?)LVKANB;&E;1J2L}B6w5Q-<~eQOowgH6{6HjF-&WI7xdGXaYT)(J'
    'M!jtvAMapq>NU;t970;M63RHKV+q}VQqZBH?#Pk-NDJAp<29*>JE<67Tn@2E<#>29`e)H_WYM4$g~lO2Nk3%ppI?EYu&447#N7J9'
    'bH2a7kN<br0hsu3%8>ckpL44*9|U(yf>Zm>t)<A?La-IUR`4)~oY?mYuYFwK$BrAxHp2z#AseX2Bz|Ad-nUANl>1>i%oRWs(w37W'
    'kMc~Gyn+@Vf(9ET%2=c{Z!=pB)MOOzaUX%xP%yLx`G%mrlg-lTRyrF}?cI;ig$VGL#uNG$Ql;GVQl(me&Pv;Beoa~los((0Im^__'
    '^Wn{#SA@o%t4#g}tBQEC;DRb0lZ!0{X&JQ!=~_1O)P4TKf>;*O`l=+B$ioNuz^ua-tDZS<7!c@68BH@Vl-P>^BJQ0^Ys~{E(hIYu'
    'k#nnkyw(z32%ttE846)<j~FS&buQKHf1TY<Q}*WR4>mg|2d}IQYzudS2779%X<ZMcx#rp9DK;|ML9b?VeNKhHu$(ccmJK9N^}3l2'
    '2)yu(1ZUK!hrW65^y8)W%h@*}7@z2tr9^xag3Iy9>rfTls3)<Ja=IOSO(m&?RkI?f*Ay7)TB=!>t{yv~27JVfmQp=pI!6^BHP<(+'
    '%?5kmY*GQ$vS>p@oh}_sN}Uo`8IC6P0SKDQ>N^zZ>Ygmu0H&?wz82j<mxL^ynv(RR=5W^*bc)8BrLhofrZc4xEIIkzOAWEH*|+)x'
    'R5wZYXfsT}?g3jRcPzAnhAq6<M#PrkJE_n^m)L_gXz^vQMW(BY<`}*65WgXLM>iW>xCc{Hz8$FQ*7U))lVfds_k|AE+qLvq(bS3^'
    'jW>!a$cpiZND(rTXI#_z9ar6US^|~}gtwD>P7q8HWKWI1=a^vHAdSls|F+rhJ13ad^LCt**mFTrNUjieBGFP<nkK6|PA4aOW~F~p'
    '-<GOZ$|^o+1TJRS;x?vI{Y7qLwOuC2@cISs@Ge-Kc!+VU8M+#@gEqY#6Y&|u@RD06@3vV!U><75Zm)?1tk1ZlnDjZM!ezR@J18Y^'
    't+;I(TiV+swAD+#Z4RY_at7U*(A3UO>{c(jg}lDnP`5pmA}Z!rfYntyx4WrE@YCRt<)t<3hedHsY;iU#Q5?goQr6A;c*bos+rpLQ'
    'yt@YF)T-``DWD+Bl8*UcXOX5pJv9why4Hlde#fl6u1h0yBK{7Rcm_IU&fg)dG$wN+$!=U!Pq5P$>@Us>nY*g(rh4Q%yIjpY?WE|W'
    '16}CWvmXn)VXBSup}t;c3T>aCm~%?I4(7Tf%-A?^y_B^!`|6IZ`m;Y_?a4LzDsN2J&IJ2%CFqJ2RdZzGSl?kY7t2hH+mvFlNm)s2'
    'tP<+shMo3GU13vq%FOLORc>{!>*<?%o}<=lQ6wus%CUbI8;9zbGyo<nRWZ>!j54-avnrSO+pb`iz28qx&o$fX>w<=WWVJ5jwU|Qe'
    'QC+}XXOnS*&BRTPR|YeyLtXow8Y2nhKP}3MxFoxdiX_U=fp{G^^%!ma0`*jFE&~V|00Jf%GrY+c;7y&qSz>WMP(>u&p<t}FNrCL6'
    'm&~bq|J8LsSVz9F8Mc*8JFf^dr&K<e)Tw3|-Xlak5am^##&*ByJX#0TPh%J_?;2up4WlOU7SE26VJ*fRZEVu9!d1>O)_4?ynU2AM'
    'j%W1(nHBv4nIl2!u=h)?-~d9dU+F|ptFqO!+MFMq6;5u2{uldrC2R0{f4?Td4)DZ=r!T)>|0rotoTSHUehfX>q`V)#{(jx!d>SPy'
    'd6N!R0p=bu^p%WsytIg}FT0ur%1-+g#*UKMaJ5;1&a11F0bA$kO(|A40egFPh*wG@STw!C17VS269XDMC@<*bO~{5+g4K62laelF'
    'Ds+3O>(?k0si3ya+s%Tq(%H6pss0}IUHVo*wcpZ3dIi}#*pP<@<nkk5B&pa1s0!9}p->$qsM(x4{w^?G<vyru@RPdo-E8YIaB=r^'
    '@jcVU?djs}(}D0I?!eY#1qO|lij9GdF>CY^pluLs#A+sDEKavZ+Oh(zS|rO&q0e?2BEtd}JjL>7V<xKvtr8ZiYTOuG7pK)oy?<(r'
    'Gam7vGs%%OY3HGj3wNI!*C&jPW8wSG8Mnb&hu9tP4)}eC+K)NPr15Ea#qq|ATy=d|+X`S1*0}1f2TvW%fo_24JkZ@j(KjBLN&(s1'
    'ZvGkd$L)u2hP!C~`3vL;9KEz`F7DLT9mkN?DC{t8E3$R$f%^jM5Tt7yIoL$+-<<R=wBEJVT(vSa5Lnf!9pF}Ls<rE&>-jAr=xH~X'
    'oNTkp30u45)@H_e+o12BO>)zTcU>20&(}4ot&+AnLWau0ooSWawHa&bnRDNy1?#?Uz&?I!zXbvIIapJx$6EraQ?R;UmhSk+33C^$'
    'Q%rfFoSXRmVL>+#K2FjN;BOW6w(96^SvR4&h21f2TjE-6ATDjT7JIt!>!eZo5}7}mx0IrGxJ@jebWd6bt*$ao)3xFIjyj;kxUE{#'
    'y^gw<jYFmdY+58#0-_y0A)!xBinCg$;;W2-t^9^?2@c6N?qg)S<emC-*`#DYuwVMkgk7!!Jupy^EAs)6Pwk;~ouRHBd0W0fr3u+A'
    '<(QfF8zYx#K7;tu0s!Q0&ruBl<Zm#Ibj{5Q^VkmWfZ)$gN4wiP9b8RgQPkM|#E*^`4#ub7;(JU|slKX#&u*j>+Mx7EwO%<OKiCCk'
    '_l1-7{Q;R$rv~Y|9!+HTbviG)jeu%u0JC(RpJ(<H>XY3ICwFn2_LUvFp~?<i-uIVzjBZqc(YV!Yl=2)SOMw^G@Xn#K`q=u454m{?'
    'oW3x-m(A4UR5K4{vQuU%ZZeDwZr!kU5Wf8Wj(HZib)2U`9vt}E*zAk2w+~QLY&Npt8~0>ycbV9o{aqki*rKZXHDe4$6&?=4SBpEA'
    '4Q_YjElnade=JUQVcQlOo9NK74{q&nb?_ANJYacPt)J38Yv2_fMLeNDo=kBPGAjMNeUb!&TJo#eB!PAwlXbxx)<^`q&&|3p$Y|$M'
    'z4fF_A+R~68>7s9CmH@GkWNH(Q&;76T(NC1+0~=r(X(5`dpD&T_}~_=@;qtu-b=oF4HV`Q`RxQJojgHAPh=ApK0q=FT|M&2bb4pd'
    '+_y5lC|PKS-*FNxvmC#l<dN&7Gl!GQfAv!9M#WE~^P};h>eNN=ty>W55f{TxqbYVT8b^8OwpKeG=<*nx`icwLgkHB94~yjnEA(gd'
    'Qh#w0ewNLaU8DS1l=C84V`vy~9_Mq;`xYcdE*>cm-`m?$6~BO~Z&4XwaV!e;H;Wyfo}YcZ=<h_K3u`Wp#&?tLMnSUNlLe@NQMVv{'
    '--SjPg_q~U@d-ctFg(B5i3xn#PCTE6#}B}Qt=4<kY7JOqEotCkeuu3F8{vvmqEO<*3cla?vMcN$cf}mi2b_^k@p`>v!8p&N6@D`w'
    '-jL-S5pnM6Z-PRsz5fSLO9KQH000080002>T&5#!6|x%u0N!E%05AXm07pzoO*3CHFf>MALr+#kQb9*WUrj+&Lr6tLUr<F-O;uDu'
    'R7p=xUrbL!K};@idDT2?bK5wQ-}Ngn+?oxQk?GfDW};oqo?<H#*Cw{lcCs_2Qn4rrvbdp09ZC5y-u(CLZafHpq^!*DhdWgzmPm91'
    'Xf*l_{OOzhO_A?U<8+^=cWnJwF0=Hw<9XgM@6SFQv%`b$-}YHi=2?2ni;~T<JDx|kd~X$%vn8LygA`sSY?0;Ic*M#)N{a>0gHDHj'
    '$E$S?Ky#KyIp4d_@;O`bWWJYeN|y6klq5Yih3|1$usEIbHHZJwGI?aha<f<@0Ev$uI?HIz7E#WU?4IZBe>OaS)WZpApzJf}>w=X_'
    '&Y&Bf1E^@0XZHn*(mB4$ISiF|#Q2LITLZEp+vGFOaBw{bbC0DwzFkgXdb4bkmOb|C`Nb70;#HhPd0akriW%SoM2J6Pi}(S$JwC$u'
    'tzlX-cpT58lEWnDx4aD4S;?k3k3JVHOJSBc+Euh($LTFw<k_kd0a?mC=14PGmneVSLn8BsvKmU65gdPrW+e@KUv@X;OQ04I6UcwA'
    'TE|GxxQsavA?G;b)usgO_i+iWnOaI%xj5Zh<QyoF&K_w(mzN*T_Bsn5l^cKrK8VUFU^mM+FCX{H`^;Q2i8w0bEG>{BRy4?*-^N8r'
    'tC4P!B<P%H>=S!{e`PdHaH-gBl1-z8t)m#$0w~7ff^7;u50DW%9V812!^H*%5r)W8Szf~U(oFW&>8NM<?K;W}u73Zs$Wrwk=DAeg'
    'vqF6XcAW#&sgGHfBzz{uFJI63BHAS7Jf4-J4XkA}OQNFSRU7q4v{*wwNjz0=FR@#CQ9jZt%jd)NQ4c%atkyvAf~9Nyj5c5hd_4?D'
    'zYb4s!hc*`orc$=|Nb~SKN*F;Tn#VZh3_v;hVKzDs)3z^r=vG#!|Ty$_~z_<c=cO&a&dk$`t_y)n$>_t;hT$(=cfRp8vp(LyaM2z'
    'PUqy}bQFFXU0t7DoU;M*H0)b|f#<_tM&XCy&B;4Jayh#C@bPAN15E`IuX8$jJN)?mCcGM5!=G!wfCTcr+az8QnnkGgUMM*;G#D#{'
    'y$0)11h}$Zw{v~*@d~IxLvKaN!zt|DIbf1IDg2z)F^xv20D5@vDm*wmIK+vb-&|e12eg-?A)!4!>Rf!hx%_w&o(#`V&rXLoK(CLd'
    'zl?6g%eT<(<JAc19sc9&^yVEr{;Bf;ew|;OUyt6u1;Sij0$t8WXTQ9Ab8!{Ey@Hh$gggjdzoxdo4B<bdWT-}P`T7+#I5>DkE#Ce1'
    '=IZR!Xh;mAn{+zBwJa*LRXhuEcHtcO%U?&2Nfyof44HWhd%1@^IO!3?_K9X)w)ZnT&r;s+F!<n$0QM7X?qKzK9_POJQ4DVK4Twhm'
    '06RO(KGV-Gfs`CM3WOGnhQLwCgat_Q_`#<K;ye3}c|o~adk$D|4?>lPxJW*|!4J+Mz&R9Z63};ApfrezSsV}EMo9tViAfF(j=K1I'
    'md#<e4ZKac*!#&NT%xb62y(toq8ayfw}J>=Njfb9LlD3|$^AYcFNr+xS5ODU^d?X7w~wMFNV3}_`1asSMRC~eYJ@_7?uw3@blLts'
    't8tV>INij_JS2G>FJfS9P<Iii=oQRg&`r$&q<$a7N|4T@JdYlG;-wr9b=2^_;CxO)>~(06<z}7mvC+!mp^2CRNb8G~@0Hmeu#nbj'
    'aaw=|0^y2+xuWg9qg7DUBa+)Z+pG)8rJ`dT2#yALH35#p-;)V2m?4~fd?D5sO%c?IVT`5&Bf9trPkn<V-ELoVm*{Y;f8)ouewp+X'
    'Jb|lZpc~8nCf#nY4rwet!CAy_1?}ozlK?0QI@Xs>#hV;RJCN!txS~HkuA6wPh(Ex!jhblys|YHI51<8%>-b1O766v;5~K!pSD;kU'
    'WL@#ql;>!uNvZ{RQL^EMZ;&%yFziS+?Xm&L)V?({w}<bbh1CG1bewLueyB~sff_<E%hr#6MI)d_AY1vWb=QE87bQ{)S|P;*Jq~*`'
    'Qr*02k8>rfv!`rBm@x+}4ZEx~I<V&@X+9Pp$e^m>*e7ft^k^hq_O0FXq$4R;fHvlHUt$W%4B6W6cG))rVtv1bn~jlx6$jgF2nI@y'
    '3Uid_S?+t4sL&=m7+GLIfz4{DS1FDwW?zGr<oO+u9&Gh$U+lUcGyw3yb{HW@1qn6$#95W+H?|?^)lO@l#I9S@n#FdY|NJzhW{^mG'
    '>`9{%%NluoVkfaB4Kd<5I}O@7PmH$J;-DhK*;RA{zy_8ufY<9)92$hNLEU8#fM298n{)6ER&fgK4fe_+1{*vte6fjy5@L7RESiQz'
    '{5!7{r`7~o_gqISF8AwRvF0;i_Zj$18=w(5sDu}l4Ubl|22-H?Y$^P<BvIR<(27XdhyAJ};GXeB>Bkgk$@O#iDuq!|qO&((assgB'
    '54-FoJ9v0KI{xv;*KZEt$-%=<uSRc9hClvDAot4{{2*LG(PfwYm9^QKFWGUm)vLbf%S(3n!w=uTI(mhj9vmLOKKTCV=(x-N3?06e'
    '9}QbMrUQxRTZ7D|G_P8sxB!l&+1nBwo&?c+?(4Q)>%EwlQe#dd$=;%kW#1_KUju|d=R#~>5~zK~1LfwPk-VmN<QMnZEEwUJ69s*p'
    'M(bjkm7<YyrbD@}Y%9nxduaW^f%_dyPPyWfb_3{51_Jk<HY>;*;g%OY^n_7^0N(*mpodF7`3${Yp6`j6gNzU;{;O64mI%3nrW~ko'
    '7lL{=Z6vokqpcWM3=3SJ1vupCj92PC1*exMi>6n&Sp+v@Gz2_=qO|p)J21-_K&FvUHq+Q6SInV@?ssh-sv89qc#(#pHW6XePhTuq'
    'tH#wcqBbC-DBjdOGD#&JZW)kO?lR0+J(zTxpbbLS44ejHe>Y%CbC_L&-dEr4Uicld(2TaPGp#+?73d~jpM5xcKfF4-`3?LBaA3c4'
    'MuEgBqa1jyCxTnFs<>qW;M>~_=je=Q5`cHMvg|!;Ibbvb(@Q<T=7z;s^i0B&9t7~qSHn5zqOF9_4Z9}&Od4F;NGk63nLiGaXf>Tj'
    'ax#79@7aCy<Qs#dX3MOA9XXI_$Nd(8J8>Y8SEalc4{W_IwG7a4n^rRwnnOuxJy)G|+0TPEZBSnXiY(gOMq?rYEe6u<Z0YZt9s6rG'
    'G#62fhI*M1Ep%{E#V1L`dB!?CBLs|rDfi@e5>4pV6eO(uF{#e%zDrAh(iiA&Bc3$-I{X351YoAH0jnP3xJ?%W?XWYR02vO<z8!fu'
    'sSG815Iw`lQ<4(BHRwJBYb#288duL5=d;E>suXE{NV;chjPq?$kP&PZ7qlv#rG9OCSw^NK0}QDJ#$8R?8CIbZb6XMAW#JAO7I{Q*'
    '+D3Q{zRxfmQy(FiWJVtpZbaG=#c)U{hz04{&mf9|VzctQ7KkPmNxKkOeD)byNmv4{LxGhUI-P~f=#Gb!GzjJ1=(A~-C3XM;xgwF='
    'FxCT`pf}ROoYfBNR@U}^Rgr4?pM8oFoCXl`GK%v;@Rb~zX%C4Q9m&w9=W$YdNNOZp#-;T}7<V$v9^UERLk#^(!wy4#lyd4xI}hY&'
    '%JV*pggN&Q@LSI0L(zm17vZx;ADML9XWU@w>sdFx!<o|yTr=a1G5x03;0fKu*`^?NVgI6#E4;-&+T!AOTxjGdD6`KX1L;BGBYkWO'
    'OSUYG$gTRQj!fk0Q!}WPQ##N@59m>u!BbMt)RUz=v?Kd(_YTN(dl{OjW0WhU^n?PiO(VHvjZw3zO`NC(H7#l|l(vL`3T2cOW7XxP'
    '2K864eS(|e+57Or@YnF>YIuHqhOzzYmaravG@m$w#dU8QMb&+U$Dp!=Hs!j*@YQ4`DF=qilaFe;vXWtvv?h>zv=t~$Y=}59n&aLG'
    'jpmvrCX9aA0;nSG90QUhn3VvKQzi-1cgfM)*@u$y!*=@wb56<S0|^ep6E*~<`@m4nD{9+JhDt)3q;*?`B1mE>x;B@Yj+g*P=-*?^'
    '?Z9LLy?)}ST$!3Gz>iJD>N)AN0UA^m%C2dusKAI#i^}mLrz={)AXicG8HZ@l0kxplLn6WEF8qd`+yyp9?R&^OUNyluQ6sD51b7`l'
    '{WL1cb3+S2I9A1HrIJDa+uSBSJUJ50YwXW717!e!Jz?P17}WABBo;gDgkkwO&0`H;8^ymY4(slQQ!LUL*MXMCVkD2ckk*Px8M~Dj'
    'LYb`(e+Wgb27u5*r=cDnSu)2*RcrO85%W6P6k$88Ad3Sj9)>VofF(4#B|5(L;J&m5n7~AyVFV`OK-1eLY*mrTP@6x=BJ>-pW_?D_'
    'NC?n3D{Dtjd|+9y+Nrs3$S#4oYhr_~!OLYfA9$j7Pp1kEOI@3lesi#^RUm0IS%jp~?r3t6TsKAfS2~y=oM?oultxweq8_y)w3>uw'
    '_=V!$**!Iwm~=F}jwZ7l(W~cf{Mw$hX_6xa9g=k00hh4;*=-&nq`hl^$}%<EcS#)3ANjT>vvqJq#QJ%F27;;qptwv0^Ti6^+iM{@'
    'lhOX#LUp%6R+RWUIM`?C<i!pB^;G_KaIhUk^gw>%!!9UPQb6dg5G%KQ+YYZ7UW8}qYY+qz>1JDr@2WASk9YMbwgs0LAUVq|LF1+k'
    'xr@f6>`jk}lqi~i(u%DG+>j>is1!P?v;#DR&o-jB+WC~Tvds?cP&}?F5?XO#sOkifkt|ZFz)7zTB}??QPmeo%Tx*7(dY2jrA{T0`'
    'nnzIuX6xN*$cGd*FNRAgDW>?c8Q@Ff)3(@hgCx|6z#5_^$_NgV`6xH^@gF1;B`-~GHX_<Pk<QBU{of&C)sr-WXlo(!A}6<+1QbOA'
    'f1&hS_p!m(P6+a+9(xUT<pKOV?6Kn`_;>6C9e?=V%1XN!zVESDJ@!M7{RlV!{?LV2K}($njy7|0IJOo88AI;ru6qot-K@Z4Wug<>'
    '@%DUhwFZ<v6%bpJz;^rADu+R>%0ag2s)YD+p--v<Hi{jL+6G$SJzQWWg4A{Z)G|H9*30=CW`jG<sRcAM-#nKlN>#V0=N(QTaUa8Y'
    'HY!|6m2-{YjveyHkknM{*WeLxND(qNlCC;1*%E8qy@<da_qM75r!8enHZZkE3Kn8+IFBDf@D$)hNf4q6&@v<PP3nUl1%0V1gM)MM'
    'h>CRt&UM=^hgHPV0l_o_Q!dEh9SKfvjJ&poWu1FBqwAXqdolsPczS!`00NE0;9$vko(Tu@u+Vfwgd)q=;O}6OqAG7Ctm1h$0J>$#'
    '9rsNKy`i~$;kK8&!xcb7QEdwZG^XNAtjSc_Er|ypqPZyKbc->&nluW6qKileTn~?OP+n6dGDX$ij;_MX;q|rW3WF=yH}Q&_q5%0Z'
    'Mqz7|q0_m9byO6vM3P?Ah{}VIOv0d<ErDOaIHyP8!|4Zy;laTH{%c?d*cQVH!>MES-IK!H?|oqcoGQVejP+EEf`zi?ItSSr<e!&&'
    '^<vg8)?&*7nJUVLCj<uaF%jQay~`R~niV$dF`SMBh=O9B#9(Rzfj~O=qJc|?o<jzKa?TU#*Hw-^*_rUsSV-NF`ZgN*)quK|VNR`U'
    'mU%#G&W~^>QT9L!goeT?kzdvBZ(~}oW~5qnvu!KYRJjojYpByOK_!p<iCysx@Mv{zgV+!&Hi3n*GMi-yES`0GMOG-q$i2{JzM0{f'
    'h-xhfcmQq+)vl}bKCY4b=E#5o-*&w$h{(cn5DzNKn2e(4(z8g~Q<aU>(V!ZQNfsE!vt21Z+_57yHKQBRx1^Y0wV8~a<y>k~&=-xf'
    ')6Zhd`*Rtndiv6&;JE+2VR*I>q~}oND+a1*^Yz25XuoBUikRjQGgSQ9oQ%_1AdVk}Re>YC@T-NI(%BC@YO)8Gfzo&BA3|_;u1*5P'
    '{0||xIU9K<N2oJXgoSud;*u|1hR_S6Nzl`C=~bgLX!R%d2Jn{R7#E6;D3vC8xr|EM$i_)G6s~lx33fDEw{jzsK;3z$76<J-P~~Zh'
    '8f26Tq8Dv&(hJ|Bn>2MWOiVRBEg9RU{cF)vN<Vo7?a``7uLNhaqa(zhk;&<)M`k(0V25JC8Wno(s;dDSWRrcZ@HE~GsnC>LA~N*q'
    'LzS!uenu#z_`pFp7P*XxGVr9!LBSo0K|2+ORrXl5b*d1WbJS)S0Za(hs0v#dZ7GyXK2H^_bUYu!0n>h{{1Wcuk6NC3v-qlQ;=nGk'
    'wp%LQcW?mzi_upN8VZeIwf+eEJkLUs3=Mtn#6m9bY+GrSEjA`HZZAri)DbFfP>7V9U2BN^*qA48hyx1Zg9GEPf^LE82HtO7GTqo>'
    'D_Loze>VjbD`G%v<5xpl+IoHFY{iC#A`_+C;m_7+Q`g?gwE2x1(kf~PL{(jmTXSa<tD4PN4ni}jccrt4EgkKUbF0EM&-bmh$C^$j'
    '))Q)tbm-wZ$5(>SWGZhbc$o_{pmqPZxC;dmL*8y9?4C7vb1Vif!$2^x?m|WApqiVZQOr(M-q}Llkld8|K`9uyrz>r;qX-}*RDkA$'
    'bqXQ*+><d?M}u15l+sc^3<hzflreMc**g7Gv>(bLrnNW!Wan_?Hoi56QpKFUdLTPRIiDYfDqB>Qj75FpngR_vezq3!Yj!VICa*TD'
    'P$I=bi8%FZgOUcMr7s&Z)Rt-#P`9Ydtc;OY(!~K`d7p*G#Q`eSQOL}uIb@0nw?|*;;6xR8)u$@LDkNGDB|3rD-GJ(W)!pD)qN#1r'
    'TefIpnAPTBiJ<NEme6YhlE#-!WK_0u2u!m9Q0O+tibat)HrY%A|2$y39E&&U=%fq7DTd~CmJ9@~*RSgYx5LJ>^$op9LEO}bqbdF)'
    'J=k?DhJtXhH=q1B&<phx&F8RS1-Dn#icQHTBI!%J%y7pleEQ-9!z_;S*%B=*bIS*-=)o{*HG;pQyNTrvI%#l?w?fcm7FL~i*c{-u'
    'Hq@6&u7DiIJ2*h*N~ujx^>Jhwa1rrjOPPDMODa@+*^Vt&L6?Qwqkct||2rUjJ3M=@ZXggk2=r+tJZlxsl#lFuomwsBO;SYw84XT#'
    'gn_i8s)=e#49WItT3v<l!K7XUXp46YJcK~>LgX>bn?lSTF#RW9vT}#w&O4RIWH`HDa=f0$zC{Q|vEnjljsX>rykKONtrz3yI0N{e'
    'h^$;jDchuUm_py_gICS~R30(+lAa>)ti1%HIbM;5iYS5ZRM7!-3z@U=PBR#%3f#(ZVW)Z~xYOD35lf;ePwcyL?&)yg9i9P{$2M{f'
    'b|KzEqmK!;Ur1ym&CR=r$SB=|4(mri{^r>(j2EYOfFPpUB99h8BqH`HHLzc8&3$3EQfzS_F9(9&Z&Okf`|q#c>9MKnmS8l?ESbCg'
    '35!y9rpTtC@dgR%NZc1CInYHS85FTJU3KJMbEK8x9vYC<?MC)B6n|;EI!YG9iG|^{8A%Tj2SXQKp;=#5hN_FMXj0$R9>0E7F83-2'
    '$VytvS=vDhGDZt`3@D~>0I=rDqWTLRZLWigk^BYJ%InwPs>7=8E<!5GU}Z%X{xAb4zR<S_ptCf61VjhHt8drhV6~bb(oK4$Vyg5+'
    'uuuh4Th}CtSK`JV;5eMnkg|0QHd{1J;$n&8iZ(@r6eji5xZ&^(N`SbK+$`1+Iht<an&Xbe(g(Vrj4d}SkQFN)r4-Zx!GpRJMOlx%'
    'xjgA%Qm@FwODxyoDIR{sB|>#=3J$A;PZ@SkF7x7uyuK_d)LB2b1XsQ)meJ9xA3QwXBEI5@LcR@9W>)F;BboM<y;)h>9l+W;-x-fe'
    '>-KfJcdS#rPA~;zE~+Q6idUdZaBt%o5U0%=FG!<Z7~*9hb4-oaTAGUh+_8vnH@Ql%J8NM?rJSB}OxexFEUKIiv~?3ajSxn(T!Pst'
    '7Y$_OS*4j~q(+^#Is+?PstA0ootD|yZ-Z&4D6?y&3$?dA3*4HEB+GK2u0B#BTP%U?x|_P@HQ&ec5;Z{Wh9d{?->60*c(6-_2V&IE'
    'IR&^bg!EaQW7Pt#eyqBszoanJ0p#S#D!d)+VZt<xW}olD?g&wGV)qBl+`XlG#Ar1a_k=t(ah|#y#7x>ZwUg%oP{77yxo8-v9RlNB'
    'op04<XhLITwsu3JPB63`RjG!K0k#G}tlFrKku)EGFu>H!ar8*gNJpj-m66B`s7(!{xn?TcV8^VT#jy<YZ6R&XO+OiDNo!F;2UHwN'
    'Z4BV)=nj&rEy&k|t~q|OYji^p$POHAI{@r7Z6>(3IPD~ytt3<s%2@}r0SyY^&n6x-jyL0u4bhbF`qj}8{M{TBukl?YKCrZ8Xxxl+'
    'tj*}cmci&E{N@of;gHdYou?z(H&4dKWlg0DmG3Z!=4r^Do0lHVvxZeAz*<yEgx;TtDm9JMiR(1saUw@MV`+^JHP5%w(MAeZ#tu+m'
    '%k!Eh=dacYe`u6Jg}{Y1t=SCCVKTM63!ly;7wjebdrj91`OaZ;!w52TS_R0bdQ(kW9aX}1fK`;D8adGx@6WAh1#oH001`x0d8AE4'
    'b%RdTcn_SG;*Q!{lnSq_wM$PmgouVB%Wg3Swgu6e@vXru001h&$CU#Mr4TyQ#$^g>-Kue=R48!zSgPv}>=+@vXxm%@=GGptSK0jX'
    'o2mSSj}?;N)j&PZ@V!9Cmdh*$%XO}9MsT8W_EioE))T0iZ-)@k#M(8f!t3c-MYLw&ZxvpXC7&0UmlszzAJ4%coaivk;K^AH^VAyK'
    'H*Yixj=%lFJOiy}SwLcB_g=J|aC<Sq>QWOyE!m)&4xXG`o(l;AN9obQlcQK^pyoxYE%d-6@Dt(X51!2Q=8O7yQW$$}`mRiNkhEl7'
    'n=l#TckpCt%zD$?Xl*pnY2cSwq|pB^I9_~NuXmWch|f>dR&1RAw%qZvv#6A1%N*Q9wlxE*`JL1(HjIeQw9Z?V$o5ozQL2-%x5RR9'
    'se8b$ub*3UNM@03G(6pZLcCuL+Kmy#_ys<GA*vzpfjm1peo;F>_F^(I31U(2S!~-6T_NfU^K+z7R1gjU{GG?qZJOatP+v(HN+q1%'
    '{J*1(E{gv&x;i~Ok%uEt52$i?-Qs%qX*9t~`AXb=u}|hS+zd!ZIdXAOOP}l*=C>P+)?d;~b%iy47lr*zt^7GJW_i3u^I;H%^K2G|'
    'T>}zzU>Hdd-`m@hfxGJDDu&deKwWEoa&dL}@w&Seg$l>nIGl^ox1$hu^@})Ak5TO;-GHYMM#0S$<_J&T4X>`ZVgg@vE1plo_d8(G'
    'N2>sfaLfiC+EN%c+i-h11q!*GE0~AxTsw}3cI;&i=nM8pxxG#&Ua&C4yA8q+Q<q*CBBC&qM?wVF&i?{XO9KQH000080002>Tzi+e'
    'JB%Fw0IFsH05Sjo07pzoO*3CHFf>PBOixo&Ohr>uUrkj^R7pWpPfcG#Pfbu#MN?BrPflM<PeVaWE^v9pJ^gdrMy|i>uh`?wn@}lD'
    'f28T_sa4;pwvu|1*nYB;_Qp@QLrav*h9Y$&mBi=g|NQ~j?<FPs(s^^4X<~C1SS)}AuvqN&&wtwA)Ybk?R_v$6C$_$8Zp-3DF9?Fy'
    'Z%^O7V220az8<i=tm{0jYgUxS-fdFNSq*=ub2cki>k1mOvS8(crC*X+!<s57>a4+URr$G&dp*GNip`Quo#go)02Pa@S^@Y?xhdv^'
    'rfAYH%_hkO@FJ~Z8k!~ZIpR-i*4(D7Zn8Y@mFu)%>!fOMNc_C1)9P8xvU!>St!YvfS+N8X%S}E9n$~5VDuUNZ)1*~_=#qx5l8<Q*'
    'F;po|BQ2VQ$gZ>1I!`P1IRkcVpkG=o5v7>l=MoqIgB1--GR66gli97Be7W9x!|Kg!24t5NasY<8LmJs?lQ$V4HpFBVOPX?3vvt0y'
    '1%@6FlFf+~NwrKHc6w6B>=-!J)IjGd$$-9cQ_a%7dY#U)MK+7sNjfX%NMQv(6m?T=W(~2dS5_I2uCeX?G(${877dr*#q0v<m}m8@'
    '{FGLAEG;%L;iLhkBah0uVQ<*%wgfizj)-WWH>IgXKnh5utdeEAUjyfX4_VF5!w=8j{QaoU7Qlf;_66qpCSpYj=-CHW|6_yGk5S8d'
    'y+u{780U*kv#C<f8L++t(I!Pv3Tf26p88fTLF_<<{QWkmZ}aR%{rY=d7V77+7KmqMo~JWHqc9UI(@M0@lO~zv32B&Y*Pld>4Ei=@'
    'nd^4Yc~~xzH0lCMg><M67x1fSXztc16#0Er-07(Ri`RE7ffcpZ-)O~gQ2P-d|28_l;=i6xPWa{czu%9~j>r7<WOVThe|vsBdW(Qb'
    '3+$MmjDJ2IU5-!q&!=aj$=~?#`PtR@w<`lQYXOb<&*$&YP5?%Aesgwa0MZt~E9m%PJQ=+n^LL}G<6i*sVmx{G{%Uk}dTv23dcEH9'
    '`N^0==Syf|Ll$Txuc6=N<=gS)C4cw+?bYe%>iiwxeRnZ|PZ~|oI~l(kK|6=f@XsaSK<0+QGS60oXvvjr;<UPOHF3)-arhU$*D)$b'
    '(C=NIzn=gvX&zgVE;y|O&}qI(n%QkS=b-PajnKyy%JKLFa2y`I<cEg`hrQk<kUr+Xnd3JX=ci{hLimy&930?(5%jcvw!R<fpZmRc'
    'qu)3(1!2GEhkrThy*oYQ7o*b&zkGjjaXz_%h8I2J+hqJ|JRueN`EOTaggEM5jV7<hSN!xufBP1s@&4?}>N6Sr$|vW)@?XZIlkr41'
    '9QKqTK(rn0M`BbE&FR@G$y~Rv=gb?pM>Bz*qqmNHC#Wp|auEOJfTs59baHvcug+y(YUif_0Lu1me0D{B4_;8;v-7jlv*XElba{IA'
    'ngfT&lMkb}f;Ma)N&O@`-(M1KFX97G$a%UTgPYAbN{`QB8HVfRE-#b$08HSlxd!7I;ZmJOw5|uF9DTO;6FV!5bkJk)2ODBAMc@MB'
    ')yH{Oh2ocbcvWrE2rO$>H@y5vzxD~FNpT$|U|xp;9DNI~Hw!S2A$<@(vu{`sH>-8vfyJLIutXf)WJoRe2j>vu9BMTQ7`v#^kS6sk'
    '%Z9I#yasx*0=?DnsE^IUQw)Pmv)KDSAY5XsvW~$I=E*D#^{|2oeZ{&wTNbz)suamaVg`&DR;B;gq;&&rGw^No0ETRcY0xTomKJlE'
    '`YJ0zuWtk{yC7VBL5Ca#dgI5qS^)WB@IOTmu>+jITy)DcJ?uvuF2oU@qei{#4>XGmGH9l+RSKS_Al%mj**t{_{?!<M`kS3s^A!Bl'
    '>nd5_)&e601IrS)H(*J8NxtZ+T)&|nf+pbZYDYVU4uUzdJO5P9k{j-QHxZQlDA<3q$?`cb1zCJabcIq)lq4ix406&6$rz)T{}q5v'
    '<;SQ;g4r=UU{;I#Fp00uFZi3jGtb9+f~tJV%8i%@`(Ii_0EPb;j^N^U7@|K|oY3DesDMxc&_O7a#7+4zEjWFsg&G;@gO13awY7ZJ'
    'A4Qu@kNSflX;y5^M?vT}XdmrQJVV`543FtkQ^MC6qOFhy@7v@km_JUC=9NPe456`P7_c`T<0wJLn>8qX8Y+lLk=J*+D`~6lvQwl-'
    'a=Y6yb7-@sCs8<R7h@P!H9XG>h$J~}4nnjI4tMLmtAhU;lwACd@`s9mNFx=Ds3Xnf$exulhZI0_47nkqRO|9<79@5N%X#3ECfDjr'
    '039dAJVOaw7Reg6H;s_0Fd=pJPh40XGpA0q1c5HI7_579$JM9MAm}>+;WIU0O<?+0UZ=3u1jVuH?TY1Tu&VddY{kEC;r|;~`BT>O'
    'Os-5LQm5ILf7EKxi@(*P)_JR;LqXb|IyAxU)PKw{z}ywtv29fTG?c5w{%SZ<B^hkCM`RYDWn5Kd6$Wy7GPzvsEX69TDb5f2tzpyo'
    '5)}9+dyPG3(!o7-M3EREis9#3nqtZWw#aY#fn$`^piV3j!bb9+X(1y?5txiIhD+y@^0Od;Ha!^z5Y1+tr`MpT5sTw^DzS@v0v8#8'
    'Exl^k<Y7ccd4_hEj_~N%?6M}bBQnGQf*c~?YYPkfHJuu2>&+Usm8v7Qn#K+6#{CA&B*|}P`m!nc%t=lrfFd*yqyqnoncdK4hHAmQ'
    '1}|r`O(kHsPJ_%%r%jPT?8+$z!pj?w_b0m<DUpFVzqxDdfz_TAqvvfs(2IB<)$Vq{Zpt#JPfA<4U<rkX`2DZzs)TK7b4S0Se{%N0'
    'xOWZfG+&TMSpWr%rNB}Hp*h}0DcfhO<O`vQTN8zyY=0XW)PdItu*whsWOonWLe2Je(<PlT$xo?O=<5t^?TjKyzbf=oCWKnrD*h2v'
    '8hzc?8*G<s3j1=yqx8p#Tru;OiOi^BfYe6lDAr*J&Bi<;Se`Cmq$*q9lJ~QdP@#m5*iqm03ySLN&;svI-Kfl?RktajNF0&XNyR_3'
    '5J?XoXZT~bA@caFm%k$`-vC6W-_$aOH+Qr~fuHyI??9PIVx{~!68TqPrk+?x1oj`qTCXW|xjrBuPB8~IPo;E;hPFvUkm(<hwsDu8'
    'oHBn+t+D=)nkeQB9p+JJ<0y`|D_Cg2t$~R<pEy~sVHe&GPVi5-r?pk01>tH@*<`f9yLcBPYeTCAH~>-xfkFI9`hx6F?Ji(t(pjTr'
    'D*Jd0=G{aQvyI?<Mqy7O4?zV()i6Smq_tV+M}ziE;$%K2@$|PhcQ8!NQVB!O#_fc<uf^b+3w=B>6iZU76){Kt2y;>@4s(|uQ9-Q9'
    'n(^dH>QoN1uG&hYqMo53LoOvXy?(zPk^0Vms6Mp2I^mEU0dq{SQm+N{wBJ4D{<a|3iS^{9BjU6)r}I>q)6g|Bh6_(Iqhu{z^D8t<'
    'hdj1=<IkZIfzP16wqtsw7e-zx>h$ee3|ld!Sw@R=Y)#odi629G{2dpf`qqCeu11WKS+H{`=bITUs5$T<o5A9fRH*!^B+0S{TS!pT'
    'awPvKErN`>8fRaCA;M*I>u)Ti?C(8>4MgbYm>JO$i5BGgKeM$l;N7$mf(NNgDq0fWdAnmKZP^maD}yWsNUO+=Y21hlhmg}uijUOc'
    'T2Cp&zL7%cMmA0pPSqba#v@2P)LE59=xnnU&`(3=ACFMC>GeP#q)cUc0=9gh;NsL3NTe9RkU?%<Ouz+DL?MhCR{8^rbQ_XK8d!!B'
    'cD#gtMJ_o}YcMg{KeLetJ(%9nFqx>YS@XGM8<6CSBkR1F4z3wyPq69mI|Pg+uG5CCHgyB@y<-{7r~F(<1bb_74ot_Tcv1m+L==^U'
    '0REV+8%L~ouJFYXCVdfB&5f*VRyZ=GuFqN6ad-rgf7bz*0so109z_Y+8&ioiJDk2IGN*=Oq!nj3b@bkb)4|DZP{*!!id>4iC1P;Q'
    ';2Y;)(KaBrTZkocI)F#|Ki^^r1C|iXvl{&*l@BBfSR8CwrRiK0Re%8mQ>R76lO+}lJV{`B-|b4RB`wqM|4n4lKARb66D^{1>ug5}'
    'cehXl78AyGEaj&Ie}#bCyLM+os46rfD@UL#zQ8EQbkmzwv|!-m=)^IF*9|LOI?QHI<xnsx-mEBrj=K_n6VvZXuedNeFmQm?96GZw'
    '9)eaFvK7%P`I4<RE8!{dcrp260>w~#^=3f7YqyHSeM<68T8DPT2$nAaH#j^HpZb1+1~>cGX*!6*rQ}Bt@RwKchow2J+HW<F6||vJ'
    'P8ufpoOPYZ>yF=8LW0HTFT8JT`uYypI&ZRj^c~0kTZphmw0ij3@x0R{*eHE<XqOR~&c+ZZ#GST8bUs4UYI!vBq9)pM!m?Hn6uO3H'
    'C>FN!QM-kqPLsIpXeEaDm-&wD9x5|pg_n}8L;aJ7%5Ze({cd5|w!={$OxGRx&Y}6y^zTf44k>u|;<dgzD<@eu)QiA$+LqWG`kHHl'
    'XvG^^KbsCJZ#wksF04z_$!T+Ys&y}dY0BMmEH`^BlGf!8^9&@2CP@~l#r17+^zysVY^g*MUu5i>a=Nr0jnx*I)Y+?mikni*IQ%wZ'
    'L7p{Do(5Ka#)VPF+&~?6LUnFDOo}SbnskMB()B3rSOWer`r2?b-Yzh?N+r~7`bGQ{_MP4HTzFzD^F3%UY?4%$2nY5^CTg-=E!8|)'
    '*kfUe92QD}+P#n{8REFxGfd5c>sx_w66VH~&&Y(RI_lke2pl<9zI(=YRzMdx$$Y7-bd&LnF?w`F5Ekorl_o{#&shZWPHfoO#RN|1'
    '2oK@|%kV0nDThYq-H9VI{&>qqI%r^fUWj_4U?7+nIj!oL5L&y=6s^wURG%y`qOzsfw#>l}GwMO_=xO2WG_xM2&OR0nQC=*zI>CTE'
    'W?N;g{+>JWM%(Ia0^hm#?Aq#k0{KPMS(16z)E-e>@s!~O5-v+Vg&IGOK*R616wb((9XkAxOGGOqjAAbvtE*CJyQ{6{Hurqr*r9Fi'
    '8JmIK<}y7L+qzkptiw4E*lOt*S)VCx8B(`<GZt9aX+@lVY|39DEI(-2HrCeT#IG4rM<A_1I%1PR1t(r-_1RV@J0|hEcf>0XR*5SI'
    'JBGIy<k8$?{sH?up-L&wR#_wJbB65bK>8KqOSN-RzEtG`Wf);ahQ(4uCT-JX@%CeSH_VgO%{);l=mB$&0`@vxhB-req;vbw$pL5)'
    '*U?Xs+rJ(VcU0Ad7ew4Ucms(h&_|Q*xPdXL*G_{iCsE&}&Ldjg+~bMuGjRaD`3K6qpq43SbvcMf_!xjTp(`lL0xfl(td(_qs`wt9'
    '7|S}35Gv+GS6DB=8;TCMg*`G2W69@mz#!^88n71;djW3bA#&ROliI$E*tY|A=(WA1Hh_NFhWnn{AmIMaz)k%ni6wHaguRG$)Ct3I'
    'YlN$hHB{F>4aM|;Pk8FqWn&&Y*PzQ+`q~%ra}W8+7D<+ar_e+C_{GuGQ;^qpMRS`r*-YJrqP_X&L>wj4EiOG!JKoc`KE#|skErtA'
    'vYhg+m53|I2~cU7)Kl_y9*7A1s8<0vYfcxII9~qh>aN_n2*YpyU^=d6Q5}Xk8ujBI_zSkb&yFl`swms!5cm@YylGNpUwD$|<xED8'
    'qI%!4?A4|SVM)UdL0yK5&yrPIuajB2Ro7t_cuh>)Z5!IFgPPYBo@_3HYn030<@oKZy{qx%)s)@afDcCKNI<Nyw90ty0~-$J;h^bB'
    '-LKXg;9An$s{1#DRebMb>{#ZX(op9M@y1QNyKM0Li%l|LD1eSzKU*N6GhM2{c%Tj)JOBYP0$srHFH!V0YZL?(Paq#q9s%WJgVwz%'
    'b>r%4GCI3_HJ<Q`(dA{}ubv5n5ZNlV*ACvG$Y28S!xCICRT<J9%XI=#h0Hk1PII}lYTZieW2z3B_zCPX?U>-hp}K<9p&2KmtI?Dp'
    '7qIgGUf~}^4`Rc`=+4`{C0eC3bR1=UkMRm;7*s*~K1v_&jtMSW2g|^8iXkZXffR&lba~86+du3UF`SMBNaA{(XIP@WqzV`ZVYG!U'
    'k;fHl!#YoM0u?zNy2nz?GK>cW0kUYE)6ir{tWKdJQk6;zH%`4<@m5T?J-~#BiUw}%MQ9<Fn)hf4xKQ$0lBe9yV40B3DqX^Z1O9mK'
    'p{q!nKzE0mTfxM|BD^XX=scNsT?k!%OK3(_{>&Vavm{4#xs$h0@vd*OX>Q9Z!^?c1Qg-z6oe&=CG+iD54qMnZcp7taN6RZ_Cnb3&'
    'x-}%O5EI=RkR|FE50`9glC5f9ZtQ9_!ubq##GmwV+ah)VDaYbp(z2F@ht;o5!9Sv~8Yu0&Y$R|-T6L}BDRaM|`&xt#8p)yT60Pm='
    'kj~k-w+(1ykv_9P?4%kl1~D`&Y+VG;TH%wsK2$N1#9~*fqeXO>t{o@JX8+zA5G>=AiKPC$#B}}4N-sT|qU{VkY~rxN0NB}_?GQQx'
    'VnKE#NB~3p;y>CrXs>R;w)XJ|`0b(%NSoVzoKFXIYZFexcVN-^dV@oKdNzFsIu!L^StM@4+BI(IS5)DByH~eP!fzdY^&%HPsF1)L'
    'PF@LNbTi%`qIF-SJAf8Ohtw6ERg*37g25^S9K}+(f3;h%F7-JZh}Pip?vFe*rqd2Kw2waAiFhkf;ckQZgt+~kdr93+#w<65V(8;E'
    'akaX2GW4j`H@jNMcvChIX!`(Ob9;m>a9*>4v$D-TOe+yBWe7BIoT#`$g_XRpTUewCJ(WNWp)sd7biE$m0oXf#f2E@J;;Rsxo~in|'
    'Ed443SEu8^6|{WgL*OCbBC*K^BV}JTBEyGBPbe~^IRTmg6(t<tisVp5nk{c{%1ShZ9!-)};zbX1B*i*TM1sl$RuP*wck6TrZB#Ag'
    '&Cc9$GAoaEnwvu4Tu4&Xivr$-xYq1tVNRPFicV|V5UV08wAJEy4jfKCeZl=kGn9&yZKv#y*TG!%L<^0QV)X>h!f?PDz!^H~;FmRk'
    '+&tX?{@JaL_xa*F5TAmn3ifGyKF=2BhL4G5>EH^3+4~0_L{d<Qp<@`p4jc9zL6c;8V0i}YwMt<RKBI1K_DVSIrd%I>hk*^DaC?Aq'
    'fmwx_QK0$aXiGPN2w!{QPlUL=yQwlzo2&pB0=Ig2o~?^B*NfnuX8#c1i}^hS(^e$fCEsfTn_dg3c7Acs71*xs?s;DanXTHL<faa('
    'Fh>;s(2rDQ-7&?T6+H2QV^S%Wq0Aqaa(5hOOzksV6A_B}6ea8vX0W3`Ps?f5z}TvONe`YUSef@D*q@}zv$S%QOn!@GFIDM9bVZWB'
    '>%+m+uHjk0;z9l6!f|9kG{keOl+y4L<X{RCkw5PpI{P>sA)EQ=E}(My4Hevp<~bF)n?s5%43U*!;(aFN_Pt_<n;?jP2PbN_qxwCk'
    'e&0F6M_fyJS=dVRA#q|zp`10h&Q5H~t;Cv`vk5@BFqnV^V7%~V=)^7liSdH6f2hr{T47IVBigCU^j1lWBz4SW=^P+(MAWH}8V@Mc'
    'j@MM|119+fmQs|Ox6uxED3!(}3#%V{oW(ig1LPblw(~pgEEgDY%kuGu+w#84mJ@EUo484Dv$B0`JM~9uy%f_*2Wy4p^g@_CjdxNk'
    'Y7NkZ@IFf4iW;_Nq~+UUBHv6o=5~si62q!Y07WMsOvCf?4{wgd8gLCct=(Nk39e!OaoBmaxifj~Zh5+Fg7Hh%B#M%E=enKwJ{S{#'
    '^yAi%+!Ribz8WL1a@y$e9Y+>)JSv5oLDV99xlo$b-bi}G>L$vkJQeG!(dk?DoDTh?4q(;2I(;D9+Ism36_M6<O(B&a!K|g(u%Fhl'
    'm|fodj?bNaLS+ixO5>Q{i5Km%#htv2j&Ztu171GihPhX~=FJk&9ne=Y$TxTLwt;wGZk^Kg5BZ$j>4|(0j#9k15|f);zI3;@N>?{P'
    '@NKqMMbZ9)dfrodxGCPCZ7{FIG4ZNg95^d;omLqdDu^R1T#w%2Dy0Pkp90uUcD%Qj8`dZ}I1l)FZy2&wS*0vpEV5Y!!{%5?3jP~d'
    'Pzi?78o)yREXPYpWGQeSl$F;3vwU&yzx)_4D?TMvmK1oh8i>adDOtX67S2Asb^(jD+81<c!?Z6bPB7`H2NF>^vcQj1MI;U5SdSKx'
    '7;rUHB^HcPq9ka}l66wtoi7%eD}kzh7isa{C=>;SwNDQ2z^W1*YA{JYcid#5VdO0qdAUkH15znvrs56{uXNjpR|hxZ1qO2TLM|%Y'
    'mm4a)5KJCgL{TW>m+$ru58yxe_vq!jNZrEO;G<f^3o^+5;Al>8WUyUY(S9((u_A?oA7lbqjQHaa-$VOBc;>yP+!Kw;i-Xs~H_(27'
    'e~<QGFcW?{e)R`cn<S_uk^VFUD136_@Aw8-QL+zzKWd30PqGzPnQWwgMCVCN4zBsAxb&3AKS>p|=hP2=npZwg8#XUfap((*wgILP'
    'qCKhKLg<kof>BNd<OZsV*OO?<sWd*Dg32!dyID06>M_^?FiIK3dp}<s?=RCrdei+nT_qUMF(e8&j(gH#X`7k{JLVvTZW|l1R0DeL'
    'C$tW^`YlzbCJ`EA;e(8lA^ghIU4U|zMGq6o15Y`cb3XY5ux*1s8IL;999VmE_06yNz+0ddI=U5jE?nW5+4TB=X3+Trgf!?Y=5rAz'
    'x;<?n(A%-gO{I>OJz3N#g=hFAqdyA@Qf9a5?Bg1CBn^g*GJ70|)3C0iKo^IV&QO)67znB~N~^n8Lp%fT2nnedSa1H(lnwZH><<+g'
    'C=|N5Qs0L3`(%Y4#;Wr1FID<AJx*n%E`aO0?a^7?1mUs<@-BR|){d^D<8o(DF_6B3<Mqc%JuFzdO%qtzdXTRBHLa2K$wdc(9am(0'
    'Kby=xeum(LV@?M_54sh4N2x?-u}E9zt)pjXv=5^FwIOcC>#kc>(%JdwxwrN^URh%YD5fB@T9#c~`;5I^8>pQawE?pe4_oZDSn->R'
    'f?=~sX?4L1es!C#-uAe)gSI!!J9pFGgtlygw{MSI2BSgz798F0pu|rftw7|@1L<+=e7&8r-8k*$rhw38SIK6cHEo{h^omHoXlXfV'
    '7mq%bf$>1P6Eg(ywOJhk_DgD8((Nj&^|_(5J~Fh~=8i1asRM5(X}Xga8pO}cb_Tn4MpPJrR-$x^b4hOMGT$_*)pd7<%eR^ODC1@`'
    'N4rjL7PQME-8u|u7qnU!gr(OAoUS`n)7fIf!0Jb@G(1ng010hTk>}HIpkwq4;WD^a5i!d*%>9sA7ayw5eZPmF`H&lJ*B?;NWnSLE'
    'G$<V;x&l+&BEXj5{5+3iWgQTm+3~(Q(Sy_05lP4zUX{&kjqO^Mwv>0JrM3xL42-fh*Eq!{Wk)#Ur|yvJc&3%E6C5qSYo*$3eWGj-'
    '^jNx276vBxl|R|Zy)>bOD;fO`u?08l880htb|1Ef*bW9B6vU~QM<CvT3%!I@-_D`6-nSOPf8<nA+LfQ?bV63LP?mSfWJ!oC)u$AO'
    'ECO;REl|tNh(Z=|AK3<Uy(nVX=2ZvZv_^IO=kR`uJADu}I?`e89X{A^U~l1ws?eOGRU|_=yx(CT2l3&NM;jhDa&eY7yl<VfJ;UZ_'
    'Q&k<b>wHia@YqD#x8tSNyB-`KP0iupj<O|OKl}HXHhw0H>Yq&?rc8X12_5*-s@S2M%@VG&w!fopN7s{n7*9@4k7bE5E+thds(W0H'
    'K8%qHOJ^V4YH-oyJdI5S(UmCr*Y(k(YPms$xu8b%fII$-iP`R6;XJKpRkp^3I^=v_&N%N|kQlP^M1q9D-kwYXn45~YJx^lw|1UT`'
    'pIp4Z?C(UOw)QR#@Be_X8wIHMp4gd2jEWWLYO6w*#2@h7=$FytawisD?GIQIvbn>6EGX#fCUu1%P)H%*|C=QAp3299byqks{eUA<'
    'GQZc$7L4;ES>gZv17f#;b40|stb`U=d;bSeO9KQH000080002>T>h&@cuyDr0RK<`05AXm07pzoO*3CHFf>VDPfkQdO+ijXUr<j;'
    'PE<uwUqeq#P*O!xQ%O%wUrbL!K};@id8IsSbK6Lc-}Nhcxpg(tM513wHm9s|tJq4S8b5NDl9@S|s*93Z5;qj7B`L>Vpa1&-=m)z='
    'N_KLtN-U888jS|fXaMcM{^eksr3ce6J`nLO+uY}?BtB_)p7-&5cyYpx4qpztEQvdFu@2%ni{axcNat*mgmErXHcQr<RAgD0#4K5`'
    'd?i?(26484cTsRJQoqpvA|DSvv22xm7jpm!azNYMhw+jjO~8rSJe=h~BS`N%h9tZfcfl-|6hnO9NR#gw3o{z%dzt`9ByL62WkH^-'
    '3o4<=SQgv@GfBdtFwZ05(`48;AvT2GkhF20Y?%g|6$>QU3?>MC799C(5X@FAOSb6@UgrsL2jj7IlI3gxPZg<Hgv-@5N!jo$W1DE3'
    'f#5`EdY=pS$K};E6Sv`9#6SXPy$(QpVGxD?24Zo75(&k;ktdtZ$#Ee=n6J<JIZH(Vk_y*?g*ixN10)I_UjBOYT8T=`mm&k1k6|Kn'
    'F-zv6SSwl&w%%q)Zj&bSE${-;OYd!N<}BIfn{7^9(py}>4+TqWk*DEIju(M&Mj()2DQERPNxy-Ff_pYiwlNI;7Uu>}=M3kbhxvU2'
    'R&OoRB@84rihX5w@GqJEQ{V*d!YqdwfC@Gmixd`>^Tjsbrh;=8t~W`FoW)5V;Ob<JhJKbVH$j>S{e2Z=t0<i6um8+IdDQ15lZ59%'
    '9?YU3%U}i6EAvP~Y=Rt#=(nHYt9+5)Z%{qe^L~79_=vab%{{78yfM$nmN-bU&j)|>PsjZCtLrm98vOT{!R6_If4uI0{>0C(PW$JG'
    '7*x<s`Ptz8us<4{@%O{a{`H^y^y+dv_+wlk%_>L({{HIA<r&~;;NLDU3j|R?_yB-k2iN_N1AfsTpMC<&&x7lWFXR4rcx7QODwrSP'
    '<!E$17>)SFm-F$kKfbyEVi%vU;gN&8Y&06DS7!qb1K}IiW1b;1<X6D&MgI~8z8V70*Ht23<81Ju4})-c48KM|0hgueEu(NvWI~?A'
    '(p_<-`P}kS9DZ*j&@j{puhke`eYu7;p!x44xc~}a383X1EM>M5Kw6~htyIF@BtPvYx#G9rrh;h%Bmp@@|FxIT!Qc$2938&mCr5`z'
    'jRxt^5H#Y?@c`)`Gxk@u2=BnIjt{@F+hi6@w-LB6c$jBw3z9f`-53oohUfk3;rLI`sq=B)pdTUn(d)nY{_(5VYznSp4Q6rZ`)~fU'
    'p;zPj>UaKW&_9EZ2CV_QGPoZ0&xij53iC9?==AD(U|zm#NP{>9RUH>oQBP~B0l7c;2QY(ke%}8RxkCMfSBL)bq4jcnHHQC3e~!k3'
    '3k&AWtH#Cf5@4=JV}Nle4MEw!1TF@bV}d<ACfLiX%i-ne^`Ji*UVh{xim&~1$tb?R`ZE6fWy}HVdN>%N(P;g}8TyBy^K-GF9V(o0'
    'Tu(j+FVWlt_fZneyR_BZWO>>~Pcmtf+v$?Rv{>gIyM%3|+hFj6FMM!w;7R@Uw|SU0<(I5CPPd{hohMJe(bpEC<N}Qq)u1QQzlZsX'
    'XWIp+N|PSQ&+G;B{CvIfN@)J~G|UCh#a-T{H~52d@No{Ao&<~?XXvDZY!-&S4?&axKVghczjxfi*RUCZ&+K{Ie9?L15iL1ZlKHS7'
    'MZruo&9G7kEhRca7RH>B>|K-o?=s<Es(p8e586`mc?Mfq7Z}J%gt!T3QikEef?)61;oZ?8{B+Ia(jd$P`x-=BF-X%SZF<sn%s#58'
    '0=wwHwjl-sma+Z4$6mjBb@E!tQHckHk1Paf8r(PKn?*vqJFrM%y7P7TkQJ-|uaStG0M-Idg^${OIT(KY^#1C4RDcy+_hB<j(I+X+'
    'HOn}VxSI)q@qly^CR&*VdeJS0{a~{Z@w};rF948ljoW5fxDH|7u&?tex*3=afV-^CMU)31fii3dX9V_R`K0&5@yNji3BX>@4pFX>'
    '4tzMg`|!aXVz&g`$ZMWZw3VYzB$xO`QndtN3jvfKg#d6(J>{04C!Ex&>3HBa^JJXqwd!dpfzogiA{7wU#8Nl49chi1v0F*wZH?+m'
    'yf!^6seId*a0GE()kGR(6Q!q8pvhv9i5$HjeJyknqUbEYq5tyjCK5L|4h}Y%OaT05Vw9Sb5(M#5Gz-33j#8^p-t|bm_0*rE(0RIz'
    'XE3QEszudaL3AuqYY}G<edgrxi1dvdaAMvo243KXV(}%>e#+9y!M0;@u8E<6uv$qLf~*lHF;@~2XcXY+*)T^V%XWmYdnNuOQU|x5'
    '-j}S#c$6N_#>YUJJIbw=p$nW$EPHW?7zG5NS}(F|Np~%)lDM|NX5qVPy$?uHnrOk6F#=5k9irY#)R2GKCD{FbS#J+3JbMCYgxd<q'
    '%yWE1$yS?H-g@R!yRZU?fkQab2nsC0^TM{B^|W8`YhM@G>)?(X5DU$HUcgVcvu`5js2QOR?>=v<jbFMsdDP^1SZm79+SAPZ-*G~q'
    'bK_+5+k`w8gh*1b^AJwCs3hu?=fjyD!d7c%m524VKFfj;2{@TS2%if*khMsXp1<ATl$sK^@bfQgeY=Z;i!bT=c!sogiKAL<<S~ac'
    's{qr_W=SfL#SBhWVs6v%A@*8l%~r`$-LWN|r}(XzCyra7y{Vun<x^NIaVI}D_3DKX2(3Y5Ib|K1SsZM#Rg!nv%pYKO;8bhLNWGy|'
    '1kLZ-<g@MCgc){Jq{;bu7##K=#R;AMXQNpVi9XoY0tQr})6<Md>#YqSrGiOs&i8=qRab||(~$0-uB4mc%pg)<uOY6K7C&1BxD}f%'
    'o}5T5(k=_+M1N1x`A|KSAb}B0NmMEdaL*pD{J_8rx}Q}<=e!P$VC-Cywt9^I)H2&vLd#v4XhBVzsFaQhf>N;%DTZ-2xw6)jV(FG*'
    '=`LJv*IZg!55E^KRNBE)tVpk-E!8&BTRbVCjTWvDmM?(Ad+$(tJGEK3e7vJTR{lJ-VK@moi7umy49sW=dL=Mti4pC|vFD17bc)IS'
    'shF0DH!Dk~;R^{NW?8Q6SGM=$Z;)TqE5xtNjh_K-SDv6{pA})ZAa8>zpdAD~P<m<J?r=_$3?(l)rG1}2-(&b!pO~;F+blSIVc2Qa'
    'O}CQyu;(e0(0m$X!Z4_<-4Et-%o3>=FRHU~)<3%k?N}QsRmv}1RjF#kGbmIw$a0c0X@>41ifkz_qy@2FkEQ4m>6^1fB1~JpM6>&M'
    'xM@}_vuzn`$>rJ-rR+CPF=K~Oq+=Wh<PoZKXtN`g4oUJLsvtXZsi9%NH>A|A_h9DfVc-{Y^6g$%`uMi<Ruw<+t<ibwu>}nCUM8gU'
    'q!OfjfMs;j0xj&r0o5vNK~nA$r$cd(1VZD`&oRAk!~bh5(tDFJtp^8j)mfQErRw#8QuU#Q;mBTTo^m&UTIYpa$yxB2-qnZi9k>Qn'
    'E_@AVu;MlIQI1z?g*7GXIA5KOR9=lzqo^f)0Ui{NlTt?g1$@gCEJWLjVDj8}8Dr<De`VXRnV~cmTluYNIySLmwzULyTb4C<8?kQY'
    'mL2aJoM`gkHVMIz)C!w*_AHv*;9X{MyCzE3?q8?rSTY0M+HhGbgK*6lk1-L0*6Y>yy%O*f#(}3N=^e}=tQvw@G+ghxAHD2}_p_2Y'
    'Q?_@F8sU<E;#d(SGbMN9b<0T`*m47ZeD#_CCP_T%uv$b5p3^aASNyA^+h?4*Z*C@ScGEoGkxgjPTQ~y3>9jSOJashx+s@PX@y>Jh'
    'i5+7W>E_)j^ENwa+2<41tIsx?%>Ic?<lmVvRv{L8hUt%;N$mQ7mWuI3vP@|{txgA5hb@9I0t4K&Y3?@~Du)!n(xzRXUJl3VD`Pe4'
    'r$|V8xS3UTuTE);UG|4nmk3D$I3ABd`WcV0IL~D%y*lNhBmp~4n4&SI;T?wvETK#uV8|kkV;t!g&j?F6Eb4l?e;KSrwh3lpr?~(d'
    ';Q|DYtBc`bVPH}xQ_P<)yc=Bd&S-G{p#y>)PuPQv_~;q+LI!+8#Zn}t1fGot^Ki&C<Uu(}H(OYtAYbXyD^ZotTR!XyNpvfkTDz#!'
    'S_M}x%J4D};tP#XQ$w!DSXD7T?Z;REFjd>o6tku?vQK(MmAP_tt>q3|OJwy-BCsNQSbr(<CW;@`z-yt|dzGdE-EJ_x?q7~RU@^2m'
    '8hK@ZaJ`MOoyGPBrkrM-XsPvN6J(iJW@c5#%vUhr{`>QR)rT-Tg%joFN2itGLw|Vw|KR8o)p9#UhY&fdZHl>UrBH-7SE+`jk4y|W'
    'i0AY-Dh-cX;BiRBZXq6_kRKi#@x#MI{8wW)XZ>-1LTx~pB7V>#blZ>e#K5R8<-t;XZBbb8wGF~gHV}DxsaGw^wy;M-%D0dX>IRy%'
    '%!(ohO+C6g9MSm&!P*R`qYwf=+eBf`QFgGoH6_3<d9+L7&|6eQ<IB7*4ht+};I0OhM-RqnIP#4aP_tmH<)q69x{@#Rr`s@^Hv@D%'
    '0$gq3L7Ns)WfWEkxu;GtiVCq*Br9;I#6$DUpN6O^d?5nrW}+7ct<9#?2!q`|ovSZnt?uzp5g1<TGJYt2iokd{(7G(skl1&p5}585'
    'U>E;@e8hJq9NGU;Cj-FaFO#V!(SmKwl^MV>zeYa_b%dB6+ZF75jjM#tWAGQ{0eZWQ(m@rlI|3^Zr!He`_@Qx|wz8Kf7wE+&I!>YV'
    'mr}hrXa}8w<%_1I+BT|LU|LDor7t)CR8S32)2JY~)o^wlG*;F)Q{yWgP%lhctX(K;+h|?8(4T^25gbc`I^t7Nqas|u>-=efq0W%%'
    'g$_#H1RbsPvw~Tx#%$$Zt>e&>@ohoD33P2jPfo%av2HTPEO7UC?84P!joC9R<LWcg@5xb|7Y+kGmmLRCaop3{vsx+|sPx?hRs!s4'
    'LDr~0CgppjN(R+QNpoAa>KXxACSY7orSeMS(+26VWTH$o?SltvDA*_`Oy{I}4?yVV7dKJ$%cSd{{Kq5nN)!P<QwY^04<Nw~ti>gv'
    '_T-@?czFcb&#SO^C!&bKMHSsj=O`La<$#dV%Nj~5bK;QNn^M_DC`z&{0>Ir8u}=KIOdh=&-T5)s?G{K&TajI<(qUv7B+RTvJJQ|V'
    '=T^eCOnMzsySm;ob*nQB8*lue+zZoY^Zb4zdhm|wHO^_=F0Hd<gN?S^SkhW3*P~ldiyT5GY&TMxnZLssl)<VFN6*8}Fod`ez|1U('
    'WSj)+I+u;G^s-<?2ZOem?;6z_Li1}n&T%w>Wj4x}82L15xOR=?oYT(~$WZk`pJHx2`N&gc+Hj$**>1&LfKSUYx_Njsu?hvW7@;&h'
    'I7mYP?d1^odzSJclxmPiFh?oX5k5~gN3U@&ClW3M?4v2(lHk;%cXGS~OcKH?2K<>AtNUphg6f1Z;1Ie6QRyx)0=Zdu4>ajV|3Oac'
    '(VJ9auewFMA+*Vj#G0^<yBww04mne^<pn3|B-IS2S(6H`vgk`6QPLLARzbEX#QKNIHZ5m~YJ7wK>FJ#L#A!@0+mhtlN-A3<_ot%w'
    '5{#2LjAwAtqB}6M)@>w&JvAwIL5d)aLXkSEr=GPHlq#9ob8b5lxH;-hsztI8xP?t|EvSdifj`8Rbe?pMY$>>?wqzu#^F*UcciOY$'
    'U|xYLbG@0A3y37=eR;q_t?;G^fj^OZejbL*d{3xui6C`(akq`Hve1^ymw_y+TFFhEwS?8v!-9+=Z)Tbq$#`8yP<7QHX=oXC-a47m'
    'vYAoeyG20y>ym-!atghCj`<jRptrUC`_&O``zeq2gl*N2R=p5l4H|*v#8?eg3Y?W@S}_cR`VPi;#)SfVtb#Jf`&-dHcPt);bH0~{'
    '+HoJjE@sAs=BUeJAW(VHWCL2I6yHeH-7EH#LJi=g%+&5n5OyA3UJ8>5aJ(y4tm)q3j<cfAPnN3+Ce8tVi}aS#-cGhg7db&X;k<?F'
    'Z^dZ^Jy;LC_9!J-g#XpFdz|q4%)0~nSQtKdFuZ{_r)?G88$B)dFr8t?z{J^jy~<^&x=bhKUhR;&G^lw+*^cMYr0l8Xz_bj}?^Sy;'
    'r=I8k6V#_7bIheVO@&BHX53wGNN0BtK_=7v_Wdzi=jr}nc#DhTohqk57dlmds<X-N{Zux+rz@S*cq`RY_S1AsJF_nM$QzMlP6(~;'
    'iOPGIbT2i5ID{^qwb}Po7zw7-j%bTja2w(lE$>YdG3ig_RT9{-fqCKuZ&Om%mi7SOa}*n_B18uS;VzY)9$e$41Ctb#cN)aj-Q8WY'
    'Qg?6E4b(zBI_IHxmFT{0?*FzW`^H7Ve8gfA&O%@e=Qc|LiM_gj{hl4eFFd}%=rG)Wl_S$Iri*ZKjvUhhNr_S_>p&;4vTzww)-pRd'
    'AAKqcum^@+E#SB6ev5S{2YDq?0v}@bjb@%zLT`B{04CIRpOU<WXYx+3yfuQ?N;=di-gd46vyD(otnUkBKKQK>rc@uiWE)d5zsv>B'
    'H%)M3_Acy}KXotoyJ{U(y~Ca1*@0{ZB>hu&dgrLqsQ6}|XO&eikE_B199MxHsAkBbHj9Q$Z7sM+`jDfKh(>QZ(yUPCi)|Ej<Tg#6'
    'txSiYx(N`4rG{(k721NEE^~)Y3t2OfAl)0+E05s|JAA9cNICr9dw3mC!eO*P58k|bt6u9}9(FIh<|nP~UGMnd#NB$|!o!z(@eaW6'
    'zr}!wy?#j-t!V`-qMSuRxaQ<b0;=wMeX3wFHDq8ciY|0_sJL2pk-qR-r7QIeZ+Bx0j%_M5SLIsOMHX-bQ3P)x_@oIICh=BDWgAD~'
    'I)ouQYq3tiRI(L#!f)V!+U))3(>7a*SkS7)(&SfL@Fgrmj{=&-&|jumt~_E2k0Hw4#x&E|c3h8^50i#bbzQPXg-u3z+O!H*t%{A%'
    'E4ja5$DG<~;0PRveTeD=N*8)nX;+Qr)K#B>wrlWb)6r$iu9cP0&n7$ZR`qPJo)~Ub9d5OIIK1?hVhFy5eHT3uro~DypsG{|!FIUy'
    'RLtixY;_^+H3z@82$$Pb*X&D6p9u=h@RD<R7IX}<{5Cg9K~EN>>dT2P6)Q)j`z$dG)CsBzxG@xLFQ^F!35x2CVbRIw-UlpAqqzG>'
    'yM{q}s_jII+Z=Mgb9vXz;P1MdUH0!ze;sWe&t<*Z%VyAab!=BC{6y!BgZcA)Gel+@%)Wic_#IPY$oOHsmhNdRsco&PDza6U#&$!i'
    'NL^NV%$@3P*nL{&9A%8;>wCfXqGG-_%v2w-Rln}+I}z=rXq=#Z0@&g6r5V%a-nH@|6_6!JEUU_O5yCcuJjv{UeT23S<#h-3_Fh8O'
    'G((AAC9PGW=Y$K2FOntrmaKe|FX1ZM7BsGeon33e>Ks*OK+btz&uY!7o>2E7Ilz<pMKpOHb*|av%&mRSMAc6Aw=^T2KQmpm8mXLA'
    't_@nP^c9NG`nJQF1k)^uwz;qnD~Ygj$YDw?)9oC6Cv8aCc8%StMUm#lv->)+RBzyRh!n%VNZbK#jU4eW4Hc8;5NF9S_^SC8Tpb;A'
    'c+opwjzjGv3!s$1fq*GT@ZT!PC6{gW(OaJ5*B|iS{1$vqp8b^jE@xEK8QJyY1i6foDHsRs%n}q9#BFsnu;m<)5_cvx0bUc0?km|H'
    'd*LXL0uW3060BE5TI!SC3n~K2G0O0`%9c0X%y^RWBIvdq&u%pE?64$8^#Ed;Br20sq<UI*?y2&}NMvByc6uT0{>>tttxD{a=bSL7'
    '_$>X-Pn4g_rDsj(2aC@|DP0lxkz)G7Q@+q(?{=56jxRT3D-*UuR1}_0s#{a<q4KEvVwYqbyvnXrgXio#y$9#(qwI}vwwlh-<1^->'
    'yE-SvVfG$e*V*-tj!Udym6Xd8WbdI;Df|Ur|1!Dx<>|7f>d~n33G96xT%Qe3RbMe$o^F6N5TpKAScV5%#UI@UbNNa&L(6JAbwQ`{'
    'vVdud?x)Kwiv2Ua)PI}@KU1qgEmU(ZvRN8#(5`!&&yyMFEejJPFCHkArq}7H^Kenc#3Nte>py@6;r8b*qt;#$`nc%QDE$eo{UjhV'
    '>Buuvn^D^W{kaNFF7Uth&*9|NzaH(SV*2`lN<eM1J-NSu8f=BT2$F<a1k5NjOMeClyVTvq@#zDONICOHBU~`f<6w<{HLllV9_L7i'
    'bJg`LsW$!(P)h>@6aWAK2mk;8^<4RRA?pGR001^N001ih003ufX>BuKF)%b`Ut(`{Ze(R-Ut@1>bY*ySUu$k|Uvg!0b!>EVE^2dc'
    'Zp~Y3Zxq)V{$8p7VPpxZm&Ka<g{Z9zIIRUS2uPKxu105P&hAc_otezV*o}}#AQBBkP1F#e1xh7ysY+BgA+0M>_5bYUKlD9kE_-%&'
    'd}hJkH2$*op4;<2@AZt|dHeg{6ND8fbg{jS<HQStl@r3s&(ChWrr46GuG=Tiy}o&R{j`1R+~%eAH!j&{HaG3F=T5DiU1`y!Vf#(&'
    'q~10r>o$_mM=2Jr^l;k4u>d=q653vX;$6WBgB0(iLgIA;lx8tbgfvD$(t&wdf;*WnB>1fi2dRgA!3#QJ+(#(@64G8AX5F694zs|;'
    't`K0a+iQn$B3$v(UYMmq55=y~$8pySx~l~+yc6Nr>%)Gw1H%CCZSp;gz#&OmNO}qdLKX>WD0IRs7J9Jr@i#WlT@b?9#W8k|m#`;?'
    'di^L4x3LhT7$3g^^MoXG9GoO!EX3GBzAv=#ZWy=%?CrTkAox;9dReFAGdp@9%+Akpw1CPBwo&Y%ASJLUad-zgses%!kpr6u-55o^'
    'R`D$y1Z<=&;jIjoc)tZ&&Yyp6qb10ie!T55G`E2HILZ<siF^+hY=;hNXFjN;I=T&daC$i%Q3P9^z4!|_A&ot}4ama|OVNSEyi!05'
    'z?c$P-bY>lDveMKCQ+S5mc^k@t)=1y&TA1h<D?h*E+9sM>$${|92B*HN0wtaD-N%KrUlSKOlgd8K=zvFcw%f7fIgASNeBQi1ZtSD'
    '4eA0>J?y*0oJx@d1P3}EwL-v$JRewyj-ROv7nba{W6v%0-l|O03Hu<omxRIO;4Y!z1YsaQPx$FiWbxQ5@S%xfbvAQkLIwY^ax8i!'
    'KfK_Meq9{g1(FlkLR{63MH7;J<n?U|hUgg%T@xbMS)i7iFfb`i8K__)QV^yTKaiGC!FyRBEV++S0Hn8sDD-y|+}~{pC(oa1f#?Xt'
    'q$9vs7Y865bz87ZFu2`SVNK`|^q?bf`JR`MuuyJyoEY*pQA2Kot1Co=tGNp&U~dj)JU6#wYN#i+wq8#lVr^|*#(|%0ZJi77=@{bB'
    '*4A+E<MH)7!ubBj!@oY;+8XR%8-DhDeEat3;q&1io@{N6?>rcM^X2H1XTtD<z0t#G;~RUhO9+Alc7DQYx|1>%OTMy`9s=JYXB&=-'
    '9K|p#M;9d*NxG{`N?W%q%k3BrGBp|N2+6wSs7l9?-HxoGPFofoQFJxc=~O%C@{u^}*uZw?r-zoU>wA4A-_gZw4<*>O^8joY$}Ue@'
    'eG}AH3kB5SdJc_4r`JzztX+ige{y4U?ZU6BEb!{u#@U*+?vab(+OC(RU>Vr<QGk;s^zIb;jf<DoHczeFXV*5@>#+kNI1Z3+_aSPL'
    's1#)2$HiboVjwseaESYD?7CpE#T3R$f!B`L&2p<}j5WcSWE}uyNupHlNjJ0|$XJ9VSp};xEu|cVa9fR$AxpKYp-J3^bt3#!(w9LF'
    'G)<`oJFTLf7kK@wZzo>ggSFs~<s?ZrIFmXtgz{V-aaGr3MO6%~nvZtq{3`SlwB?|m^z1f7DDtHuPqG^%JG-4Zmodr55pv)Zn4zn)'
    'n^v(uu_1xmB*9XFRkM;82m+Nrw2ZRUzC3kK8#$M+K)Sa{JSGrCMpIxKUI!A+jG{{McY-jkV}~d0;;3nIv}tmLtpJKm3KnW2X`JDC'
    'HQN#LU=o6KwPS-cFp$#e9popN5etq*j5xW45d;LOE}EugYSZRNgS|&{3_)p#k|bM<4H8LUaAuw+tGYU4$hlON^fq?8nC@xGs;M#{'
    'i?YF{hA<V<x9RsKUT~F(P0$2wmkE>Fq9&S^vM0x~`IeZ2Y?!8^GfH9=1eK*72Dns`WJ#4!g@HmX0ku!zgrZuxXOX0BHc8X-3~6=>'
    'F{T`_Whs_o%A#%=qM~YSek;nAW>PFo;cy~ahORY{B8i%&OXgynK*&0f5=)jWxq%T`JeUtz5mntZSR!h6Vb~~52mF-g;heNwazj^C'
    '-BPujT-9PWEh`#kC-9=lUnIbThs{}b<*QKZNxGevcJwq^2jrR|8=zA7&6q4GA(k<MtW{)ot)!TS3gI5yLQ@n&pRBE{;NZogsF;dr'
    'N}6h^hN)Rv<<J$_$Ompp7;_uQrVOb>H&jV80g0Y3zFPS*)MvHC7^b1?&Ab?rE&($-*tlsJ)(i2XYN`r4)ZkNxqUr^C5fx2SO+`^e'
    '#Q-;u<rgK!(!s$E4H&f~*(i8ntcVuaY;*;x?0So=fR=)ZreT?~B&)KnPofsxp$1#N86C)llQr2AMazOp6AVX^8C0E^UX`6)J4s35'
    '(ea3I2=YnFg6(1C+Qr;-O2MN?H;3<k%zjmc^lEPs*}$<T`X`1F^*y_Ti#rvG^Xw>19d=cZOs6(FgH58po_sH`IOxP85UmXU{l)Os'
    '-w4*$%nTN%sm_kpC-dpy+9HRYcy;o}Z^~b<wx&qD^`x0Z*%U1<iQ1A$1fZk46f2KJ2rr_>=h0e#N4OMey8I$M4!*h$*RVyXluffr'
    'E&m@X;j%cocde01U0)87t%ZCB_<Z!<@K&S7NsYD~$5{;LKlVpA_W49g^$3>i+2cD87BNT3G8Bz#j`AVQ@nBbJ1_pJ}^8DmLVAmD^'
    'rbv9o4wF#oRe5ibOa~Q=By)ioM+|HdlpC?l1m<~c;*z6Yk?DAzI-BL_gl{8z4BuT$!K$j6ToRRKxWtWSV2Y)FyOuZj*Z%O&Pl2}u'
    'u)(d7hfUI#Y<a_f-W-4OJ8<H`SGR}1zri&@ouAB%`r&E&GpzD%TK+7S%SLyf4)*s(Hy$*Vs&bQ;m<ynMQ5U&=4KiA@wq;8(xR$u='
    'YM%mq#^p~FWqwIuNQ;D-8a>x>nEz5;l*_wR{xBUrT@Q7GFiAaU`g-;5)8V7r&E>4pkaLzD*MaZRlaKfn*i>Acr`wd9={6+MdZ`K#'
    '@D28^@$rd#d`A71X4)J~MSD4bqtCC69)C!}JP)JV0I_~}CNOD+DZR{XVEFmX;b%{WpFZb8wD>naV*xGehO~%FF%{6Q2ZOx@5~Moi'
    '((^gUT(XzsILQ?iQYQB?L_JH(ehl&M)A1jhgN?;!@yM?#aJ3tJ-K<?x<EI>H$;utydp>-`4>4Lp#$MVTbnwlW&HPQpzj^0Sm&_l8'
    'Xt)}TZr&R`Y;X?#Bax*<nBmj?(c|XAr|GhM7#pm0jq48wd+#*E;@|p~9`^=cKOX*_pEepwZmVAB)5XDjHM>~qeaMFfw`P7gHWmQ)'
    'a+iVOd;7!3pYqYE-~KgVeCPh)n-3e!PBZxt<*2;@FpVDkr5TpQbyDdtx8#Kq#d{x&-hVQFe}8oMLw=xZD5aKKkX9(0>Sl#+e=mDk'
    '=3C(4tN$z#k5!ZVq~=gL?SM2fzTf-^N#&O+(osLU9NqmAYP)7wBHuBVT>*^m-y2<jhhIT8T-lfE5^w<;?R~*_hWcoGxL~{xxWRvK'
    'Hasp8`OuEC_{@K)o_55z>m@1u=X8>icF?J39Hc(oU*L&9_X$VC0}k5i^g=#UHFq`x<2v(^0~>v^zX&SX<ll9V`XM!`kRLVI1QP$h'
    'Hb?#6r0-~@GW`0Z(Vv=O$$YX7^T_-=pHzzwLO!bg*nZ^WoxI<3(i}^1VLOUL($}AN)~=lUK^k7hK_dJ}IP*iMNtZOskk&$oLt)YO'
    '26KPO%&D4$5{%;fWd@i4`*ge=>@uxxlO?mQmXp1!?zOHTwvlho&4le{g1`zu%t#;cbYC6Q49fNy7Lz07Tn2D7V$ZZN!jGzIRVU=6'
    '$2UT|eu!MVy_@&#Wklq%?U!u}&RIjQOConZJ+}f?)fx4W*Am#Cp|TxmuFsI|QpEvzBga0V`;VPjZdWtaZiDqrHT2aSLA#~OcC@;U'
    '>4dV^kH6*AlKcgVVnNw;#m+8Xl3<!!E7O|7$@KM-cP4PWJ$G;r&Y4i&*E=(hyrWSqW^}~#wAa0lb?L&|=EYanFWBeTE?z8Ne=6Ru'
    'u<08g)5co7?_)z|?|VV63KA#0c+y^6x~`Af>{yQL>i+;xO9KQH000080002>T>kD_tgH_J0FgWZ05$*s0B3AzZ8KjnFf?dic42a9'
    'VPb4$Uu|`4bZKF9Z*5;=Z*6dLWpi_BZ*E_5Wpj0GbaO6hb8l|#TWyQoMwb4*u>V2aPrFO^b-hc9_k|wE$(Xd`;P!-t?X0LP)$P_;'
    'SL%^;ZTE&iV8ReG8D?P86EE1yK*GW-ESOynEUbT#yZb-vsgka4NxCocHQD(x0jIl5M^)$bIj8EVKK;wTaGX(?MJjlt@*>XC(L2uQ'
    '{lhzVX@C*?aq#iM{W}LgI=mg+{mJ2jI|mQ$-3@NtyZh1o+eb%t?tK^>-n(^hINCF_WRst&u#6umJ;h;G6p4a==S~sN&XRa~?x-g+'
    'EFC?$Q|2-);u6+#iZaXPiE<vt<*Adac_Al>avsS%*1zl*@xLfXmf5Uu9-qeW<SbW(${)q)Nj;&AA{Z)EvF8BG?^Sb8RleuQG;-1`'
    '{n=bbxh&(*2{T|tJ&DWnam}=Pa;EZlrqVJ9WgY?RpXzaV^0T=r%32}sX6DtbP?1CT&Ae>Cl=+D&Yu>^{$=oSVl`~JnQ<<IsC2;e;'
    'Q-m@BUibC;noTY8i7ZtC#IkhGWSsA3DX6KMXBLAb(LYq&0T*#<G?A8?4Krbw<!AHaMgcl4iyM!!P)_EF%+GI>+1dUFH_qgFlF7)C'
    'VVKR+5|+N9Sx`=Rs=|k7S)9UK3l%wF^mrPF(pW-^C6lCLui;<<wBe~<{^(TZAeLr%540SEDk~jp1v|DnZaTAhQfh))tg~cZfN_gB'
    'n#%<KgrzIvJ<jsT$+O4Ja$%O1d6qQdE)@i?!=z@xTt2SX+rRVf4I`*i3*JmLQ@~<a=!ufr8J$yEoYr1aJ$B*<Ob`CB=hRxV%%puL'
    '+grM#7R8wtAoK)Qj6fBYQy4#P*45h6i+23LDD@p@8mBU;W_JGe@6gysHywU=zs&Xtzw1Dx<k=&o-O>4bc#7yv_(^V1?Z$B$=1LY|'
    '(VI>qQDe!4AUBQ1O&}?Fmo62X$aoeQ&cRzWhX<fDn8GYsET=Sv*+0qU+37;5EwvcGohTSm+NO!rF%R~cWw~<H6x=D+{KKRsAb^c&'
    'HqR^l7Gvj5=|ma4nP#OklMj_sW+kX(0RzQp9;Xj0G?=GJJc~<E;nK~WEU!3r3N?ec02^vs<V6XNp}qY_AKkifqEeMtPHm}lJkqN8'
    'tP1=BcnXyj?^RrBz1(`|`1mJ)F~#xmLzO1;<Kug&dN&6tkB={3d~^Nt3+MV@zq$Ow%j4tM|MU6fzrVWv`s=IbuP%T4{qgbj#k1Fc'
    '{Lic3y>u>r_2TOJ%j+**z$~B{nFiGg<MK&qdAlA8ic?9r&}+M4Btz<Yekc%*Bo>jtbRvA;kEU)YJx-L6k_a3!It@uQC0tG?1ceAi'
    'oQ2b7=1M*d;wM2BId3i730Q+xGcKGZFmbLuF0fo=vEcZpg%ubpII;xS@=d3hN503rXcECcKBXj_Dj!K2O%URs5I3A4PcTIUA--@U'
    '5_%zVIg?`LGT?$y92)FAymxeT2wBTYWJi#@?tJ)uE1|u2aOZHvR8xDZTlYS`egEKn$cYCJZvFW7yD-6r4{rbCgW$pagAb41yL~_S'
    '=-}w6nMFM*RSr=f%plEbU`yvovUmt8gAk5W6$NTGQIU4xn#6Ke0L5v1GOt|P^4UTuow6|E1S8zAts^b4@E+7{vY8?Nr;5sPI5Pk3'
    'E&j%+JJ6*d^+5IaCyVtSL57PAYp|%ywVyF?SfBX~MH9a8j97DyAZY~;wFsiYZTTe7pdXmbq31$=>tU67n#Tk&&wi|v(dvhB8qel4'
    '^DHRlXJ=Wi%}E!}&3LW=OjQb2pPcI~2vanPP=*g5LyZ81LXzkw$g+@~NG$_3aS|zAWWkd%pR1+fs>~ATBB$ZmrdXuW>R|wRGte1x'
    '!M-u5O>eNfB1vJrB1jc*7R(gn$}TM^%jm=4Z?n3GebP5uWs#W#-9HIHe0WeTK819yY(3bPUTDF1xZz5#Adu(z9&fx=B~Uhk|1X}m'
    '{G$@6F7X<hFwbL5tfmRGB#AW&856ChS;7v$rwCo2AvJNC;1QojBtpVt!UtdxluRcq!jbTVM6R4hE{nqH6rffy9EG85rIae}=D8_>'
    '>p1&#5j?dP+7aUJ*^ldzSU={Bh$em-{#A5h<j2C}KC+&s^O;U~phaycP2yAG5xyi@)US*1$wFY%c)D56LxOlKs7*ArX$b<x@shSM'
    'W#Ka97-h?cRj_IIK8+#8Lsc<bI)<SjS{{!qH34H($0hgdA!erb7bBl_mT2PEsE1N&3A3m>gQ{e#C|uVimh!77;5-m6Ak5^vk%uA='
    'dtJ()PI*8LMT>T{v6cbc8laf@jDUqK4lA<iC8*1c#>WiE!H&eoE<!%uK(5)*I$WVSK6V-6+#^0A9;m*nMK-1!`<zqcLeAvE@9LBT'
    '<DSbog0S-tC3uB~7f50A?^+B)IUdxNViTemQOp@?yOi0dMLk;ILlA3AQZpVDpa%^x978Dd=P`AL##^I(pCgJWBfdu{b&=m@u9{Gz'
    'r;Z?vL1T<PLBW$NtF2_S_ZA;}m~k!;p@2X>bzASjCZv}%tQ62jUz3jt0Mzg_fbCC{PL_IK2OJtVd?eNZ2SzUQy|u^z+M!#J19Qv?'
    'MMI$jjK^Jn7<4e?3c=Syhp-%YD0KJ)_n^b?K?fyl7<9NkrkkO|$Aqv!(4k>K41x|M1jHba1FRFi1v<nSz>5<IY99-P7~c&#+%a}J'
    '#0?_g&>qG;H8Sn)$VGr4F83fwc9kl|5Iw*G^Qrk|D0TooZvhWRAee`N2TaD99f@u9fZc>x5#Am2V4!tG2nNMMX+gH42l4<)DRUWP'
    'EeG5JA1)yfo&q8e3qt)r0eWCvceos{g%1Hp%-yx{A%yRGo8iL~f?zxpJ}_}zVZ+%b{NSKE8=1QJ;bQWp_yK8;^zg$aJ^Y~FAp8Ky'
    '@#fM4oQ$>fzX3mdPTWEG0r}ep2m#k3RM?oa3P0Sj3x$UZ`B^~5#2(!ZKfEzvOruu)f8JFilomd?x!@cy72Jk*mFkXtz#giL51)H{'
    'm4;Wr2SMHz_y7m=gf|R6IHYtdUv%ID(kXFQ08s}&z&!v&F-QWF;qCANIT{ndZ=pBcgR2h#HiPs-DZ}7I<WB$}M8gMEKI`BEbcHcl'
    'Uw!z5d2Azm5Db9bmTe<^K++__9R?q+V3=)y4`KVkQ24;Tnwwg+>;gW}u$>DO@t)WWA5_<^gW!WxkM|0dmGHqphg2gM@t{21ga;<>'
    '8SE@wUjVDH@z{tq8{xx4;3~R&;4T0_PmK^JT{Ze+1{kmR{sLjxgt|iu4x7o9h~Yv+q7}Q0Rfr)t<pixo41%e*eZNAXTtYr9>O=kD'
    'ZQrjT;ZfMBAkPEH;KLz<Q!0D}z~Ld};vWJs^p8*M6Oa=?jKVtpnL=cjL74@n`4RLK5?E*SMmY%3TO$QvF9Uq`n{+&CwLyY7Emi(V'
    'n!~u}7_U0cTKTA2e}lP3=9o)&n`&MygK4uvnnF5XpayZ4XLz$Xofp+PS@&IpIdWY9PVO-%QHap*)`vzFZF5d2=TTf*y36wT#88-i'
    'jCF7|MZTPZMcI@_p@*j6!9==}LS#;)^k5^*bfFh{*qekzM$v>$Cp4U3;VVC+%RX6kG8z4F3+Sd>P_?JPJw}~F$W=~Nt7g&L3hI_`'
    '@ATU`o^QI8%giN{qysyP90SFQV6E*=m8Qz<3=06{uzD4Zp*mqu4HK{(h2L6dRFf<Ro<VWb_=$=rvEPGohY@fVFgo?226Fpr>5gcy'
    'X%2v524w|?O$Oit!mT+@&nI~t)jnq?tQ<{uMF1n95`=9Gg-p5vAWIpqQ;h4mLJZN1-t2*9pm6s+*YyYMg~1z~3rt|Y=<TEx--V(Q'
    'b_|FBupv4~Df)a2BkFU|2!RaJD5YKWbVA|JF7;=ZdTW=eJ~IfScxqL7Er%MfQHWJwXsS&TbVvuv-Fa)BsBJ3`;MR~0T-ciOP53ph'
    'tz)=rfkizyDY9f<D$5qFX-A>{fFOd+NHCd4x>7bB)MBp7e#m-IkMz>EsWD+`{Z)}RY_I2I2;!)!+pQw6u8I4{h$E{(3!_*6_T}YQ'
    '-;DM;L%;mKJ9PE!s!<ryuP+8au^4FjpO{&jo<+UPymk9QTO#`)d9XxZK5cRN`oDgD_55X*_sff~+p>K5^zzqVY!d{n5M=Gfwj~ID'
    'b3v{zo^`ptzW9CT@26esUH{J5=?4>p?_iOOuU`Lmn{gPr0^Yk0b@5ft8G-QmHoMs80Sj@6KS&($=Hje&sA{x7^m%{i2NQ?c9oC`Z'
    'T>hr#W|zPDedq6<o54_x2peUw8()jvJs%<o-63GEo_%qB(Kdk@de$F$dG*D!o~tb$Y!Rs+JKnI+p*x85cJRF2*K9pEjn^Rt5<39F'
    '<=3Bgtzm{bVe@hg)mGC8+7m|5A;Q?F`u`s=aQUkjn<er45Ww9*PPR)8(8-u<a${%c^^4E9;aK0d_z-hYe+P5ym@O}!>eRF)M*42W'
    'h8UyOG<=&F`R2vt^H<x#=IZ%VJ+wJM`W9hgfFzvn;8vIa@xMJu^w868F;I>6G7O9ksAX6`!>}P4hWhRfk@A*s{M8>Xe>tE$v%CMb'
    'Omv8u?9US3E^yWb${SajgzP2?LpzAl1+w+P)ur0Hhe3Te8zu+dA?v?og}EiQh`uCjkVSSv<)IM##-4@yDUuG!F7_vCZy-mX$%{YK'
    '!Q38wR_}@Xqgyi#>j%rAx?k{Js^xEg(Zezr>Y~=SzgUH3FuJX@B>i1K8M5hTc!xdNfD&exu=o2>PliOj*rkHG`o05I-@WP?=(|_F'
    'o%DCFhHS)0zlI@$N@KLk5zO0d_+e;3Vp(y7v4|D@qiz^3FXWAueI3(7i{ipGsm)ELdw=z@^Eb{1|4jb6=_=J<1DGzqeGLn!7q_$Y'
    '9iljOlnhTDbDp^Wfxc?yOmlNVN`D!kZxL1})r)zX5A_#|E|=_n4qsnc8d;y2pCs8tCe;V{6-_8LPv$fE1(C6zzDxrA>d6ehqxPrw'
    't?$)!yAsw?QBbHeslS&<v|4l@O_SG0lGU}nr5a_D1XV+}lBoz*w|48Z%&O_Jv02wN<m$V1!6Yu%5?8Y>n&(#2x2q0)b22sU+^P*+'
    '^gG1eSE{!0EGx?7JZSZVJ51PLcm(E7T=y14)4#1~K<jf*+<CBqv}=>PE!n?V(Y~~y-7uTiw=&F4j1GP6uet@=ab=q-&4ShUF*<bm'
    'PT%UQ8Os|?D{l2}z6>>*DQRqEEYvpPXmS<?SspAe-PsNOm2ZSuA}2v};J#$`v;PB7O928D02BZK00;m80QFp&h16QS4FCW_F8}}!'
    '00000000000001_0RR910B3AzZC_<>V{c?-axQRrP)h*<6aW+e000O8008w|K&WL9f*k+=WoG~YEdT%j0000000000qygy-002i!'
    'Nli0fF)%biUqx6!LsVZ^Pf|o*Q$<l#MNUISUq@0wP)J`)PeVaWE^v8JO928D02BZK00;m80QFo+AMp`qBme-Ii~s;D0000000000'
    '0001_0k$gu07pzoO*3CHFf>D7L`6bLK~qIUUqVSvK~h;?Lr+drMOai{Oix2WOfGPFP)h*<6aW+e000O8008w|>~Gi)Bo_bx%uxUU'
    'CjbBd0000000000qyc77002i!Nli0fF)%bmUqVk+PDDjSUqeq$R7F@+UrSC-UrbL!K};@ic~DCM0u%rg000080002>T&5#!6|x%u'
    '0N!E%05AXm00000000000HguWX8-_4Oi4{MUokK=MqfiuRz*@lM@3&vK~zIXMMPgvMN&;wR6$fpPflM<PeVaWE^v8JO928D02BZK'
    '00;m80QFpZm$*BO9RL8TW&i*(00000000000001_0ndW~07pzoO*3CHFf>PBOixo&Ohr>uUrkj^R7pWpPfcG#Pfbu#MN?BrPflM<'
    'PeVaWE^v8JO928D02BZK00;m80QFq{t44TF7ytnOPyhfh00000000000001_0jr?^07pzoO*3CHFf>VDPfkQdO+ijXUr<j;PE<uw'
    'Uqeq#P*O!xQ%O%wUrbL!K};@ic~DCM0u%rg000080002>T={t+>jDe_05&!N04o3h00000000000Hgs(x&Q!YY-w#XUokK=WnW@%'
    'b#7#3WM5-%ZggdMbYE+3ZeMa`b9HQVb1rIgZ*EXa0Rj{N6aWAK2mk;8^<4h$TCA)O005CZ001@s0000000000005)`lg0o5XKZP0'
    'GhZ<<G-zLTVRC6<Vr*q!ZFOvPX<>A4ZC_(=ZE$jBb8~5LZeMa`b9HQVb1rIgZ*EXa1qJ{B000R92>>4h005KL00000'

)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def verify_hash(path: Path, expected: str) -> None:
    actual = sha256_file(path)
    print(f"[HASH] {path.name}: {actual}")
    if actual != expected:
        raise RuntimeError(
            f"해시 불일치: {path.name}\nexpected={expected}\nactual={actual}"
        )


def extract_locked_bundle(workdir: Path) -> None:
    bundle = base64.b85decode("".join(PAYLOAD_B85).encode("ascii"))
    actual_bundle_hash = hashlib.sha256(bundle).hexdigest()
    if actual_bundle_hash != BUNDLE_SHA256:
        raise RuntimeError("embedded bundle SHA-256 mismatch")
    bundle_path = workdir / "embedded_104fi_bundle.zip"
    bundle_path.write_bytes(bundle)
    with zipfile.ZipFile(bundle_path) as archive:
        for member in archive.infolist():
            destination = (workdir / member.filename).resolve()
            if workdir != destination and workdir not in destination.parents:
                raise RuntimeError(f"bundle path traversal 차단: {member.filename}")
        archive.extractall(workdir)
    bundle_path.unlink()
    for name, expected in EXPECTED_FILE_SHA256.items():
        path = workdir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        verify_hash(path, expected)


def compile_locked_sources(workdir: Path) -> None:
    sources = [
        str(workdir / name)
        for name in EXPECTED_FILE_SHA256
        if name.endswith(".py")
    ]
    subprocess.run(
        [sys.executable, "-m", "py_compile", *sources],
        cwd=workdir,
        check=True,
    )


def run_streaming(command: list[str], workdir: Path, log_path: Path) -> None:
    lines: list[str] = []
    process = subprocess.Popen(
        command,
        cwd=workdir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")
        lines.append(line)
    return_code = process.wait()
    log_path.write_text("".join(lines), encoding="utf-8")
    if return_code != 0:
        raise RuntimeError(
            f"실행 실패(return code={return_code}). 로그: {log_path}"
        )


def assert_close(name: str, actual: float, expected: float, tolerance: float = 1e-12) -> None:
    if abs(float(actual) - float(expected)) > tolerance:
        raise AssertionError(
            f"locked metric mismatch: {name}: actual={actual} expected={expected}"
        )


def verify_f(result: dict) -> None:
    expected = LOCKED_REFERENCE["f"]
    if result["verdict"] != expected["verdict"] or not result["gates"]["passed"]:
        raise AssertionError("104F registered verdict/gates mismatch")
    for key, value in expected["tail"].items():
        if isinstance(value, float):
            assert_close(f"F.tail.{key}", result["branch"]["tail"][key], value)
        elif result["branch"]["tail"][key] != value:
            raise AssertionError(f"F.tail.{key} mismatch")
    assert_close(
        "F.neighbor_control_p95",
        result["controls"]["tail_neighbor_recall_p95_higher"],
        expected["neighbor_control_p95"],
    )
    assert_close(
        "F.hybrid_control_p95",
        result["controls"]["tail_hybrid_recall_p95_higher"],
        expected["hybrid_control_p95"],
    )
    for key, value in expected["gains"].items():
        assert_close(f"F.gains.{key}", result["gains"][key], value)
    opportunity = result["matched_opportunity"]
    if opportunity["ordered_index"]["covered_sources"] != expected["covered_sources"]:
        raise AssertionError("F covered_sources mismatch")
    if opportunity["branch_candidate_budget"]["candidate_count_checksum"] != expected["candidate_budget_checksum"]:
        raise AssertionError("F candidate budget checksum mismatch")
    assert_close(
        "F.minimum_nonself",
        opportunity["minimum_nonself_mapped_neighbor_fraction"],
        expected["minimum_nonself"],
    )


def verify_i(result: dict) -> None:
    expected = LOCKED_REFERENCE["i"]
    if result["verdict"] != expected["verdict"] or not result["gates"]["passed"]:
        raise AssertionError("104I registered verdict/gates mismatch")
    if len(result["scale_curve"]) != len(expected["scale_curve"]):
        raise AssertionError("I scale curve length mismatch")
    for index, (actual, locked) in enumerate(zip(result["scale_curve"], expected["scale_curve"])):
        for key, value in locked.items():
            if isinstance(value, float):
                assert_close(f"I.scale[{index}].{key}", actual[key], value)
            elif actual[key] != value:
                raise AssertionError(f"I.scale[{index}].{key} mismatch")
    for key, value in expected["scale_gains"].items():
        if isinstance(value, float):
            assert_close(f"I.scale_gains.{key}", result["scale_gains"][key], value)
        elif result["scale_gains"][key] != value:
            raise AssertionError(f"I.scale_gains.{key} mismatch")
    assert_close(
        "I.transfer_max_difference",
        result["transfer_preservation"]["maximum_absolute_difference"],
        expected["transfer_max_difference"],
    )
    for key, value in expected["tail"].items():
        if isinstance(value, float):
            assert_close(
                f"I.tail.{key}",
                result["transfer_preservation"]["decoded_pointer_branch"]["tail"][key],
                value,
            )
        elif result["transfer_preservation"]["decoded_pointer_branch"]["tail"][key] != value:
            raise AssertionError(f"I.tail.{key} mismatch")


print("[1/8] Embedded locked bundle extraction")
if SELFTEST_ONLY:
    workdir = Path(tempfile.mkdtemp(prefix="GLIM3_104FI_BUNDLE_TEST_")).resolve()
    extract_locked_bundle(workdir)
    compile_locked_sources(workdir)
    print("✅ BUNDLE SELF-TEST PASS")
    raise SystemExit(0)

try:
    from google.colab import drive, files
except Exception as error:
    raise RuntimeError("이 셀은 Google Colab에서 실행해야 해.") from error

drive.mount("/content/drive", force_remount=False)
run_stamp = time.strftime("%Y%m%d_%H%M%S")
workdir = Path(f"/content/GLIM3_104FI_RUN_{run_stamp}").resolve()
workdir.mkdir(parents=True, exist_ok=False)
extract_locked_bundle(workdir)


print("[2/8] Exact corpus discovery and hash lock")
search_paths = (
    Path("/content/drive/MyDrive/GLIM3_104FI") / CORPUS_NAME,
    Path("/content/drive/MyDrive") / CORPUS_NAME,
    Path("/content") / CORPUS_NAME,
)
corpus_path = next((path for path in search_paths if path.is_file()), None)
if corpus_path is None:
    print(f"[UPLOAD] {CORPUS_NAME}을 선택해줘.")
    os.chdir("/content")
    uploaded = files.upload()
    candidate = Path("/content") / CORPUS_NAME
    if CORPUS_NAME not in uploaded or not candidate.is_file():
        raise FileNotFoundError(f"정확한 파일명 필요: {CORPUS_NAME}")
    corpus_path = candidate
    del uploaded
corpus_path = corpus_path.resolve()
print(f"[CORPUS] {corpus_path} ({corpus_path.stat().st_size:,} bytes)")
verify_hash(corpus_path, EXPECTED_CORPUS_SHA256)


print("[3/8] Runtime and static compile")
compile_locked_sources(workdir)
environment = {
    "timestamp": run_stamp,
    "python": sys.version,
    "platform": platform.platform(),
    "numpy": np.__version__,
    "corpus": str(corpus_path),
    "corpus_sha256": sha256_file(corpus_path),
    "bundle_sha256": BUNDLE_SHA256,
    "source_sha256": EXPECTED_FILE_SHA256,
}

output_dir = Path("/content/drive/MyDrive") / OUTPUT_FOLDER
output_dir.mkdir(parents=True, exist_ok=True)
environment_path = output_dir / "glim3_104fi_colab_environment.json"
environment_path.write_text(
    json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8"
)


print("[4/8] Locked 104F strongest-control execution")
f_result_path = workdir / F_RESULT_NAME
f_log_path = output_dir / "glim3_104f_colab_stdout.txt"
run_streaming(
    [
        sys.executable,
        str(workdir / F_CODE),
        "--corpus",
        str(corpus_path),
        "--results",
        str(f_result_path),
    ],
    workdir,
    f_log_path,
)
f_result = json.loads(f_result_path.read_text(encoding="utf-8"))


print("[5/8] Locked 104F metric confirmation")
verify_f(f_result)
f_drive_path = output_dir / "glim3_104f_colab_confirmation_results.json"
shutil.copy2(f_result_path, f_drive_path)
print("✅ 104F LOCKED CONFIRMATION PASS")


print("[6/8] Locked 104I scaling-compression execution")
i_result_path = workdir / I_RESULT_NAME
i_log_path = output_dir / "glim3_104i_colab_stdout.txt"
run_streaming(
    [
        sys.executable,
        str(workdir / I_CODE),
        "--corpus",
        str(corpus_path),
        "--results",
        str(i_result_path),
    ],
    workdir,
    i_log_path,
)
i_result = json.loads(i_result_path.read_text(encoding="utf-8"))


print("[7/8] Locked 104I metric confirmation")
verify_i(i_result)
i_drive_path = output_dir / "glim3_104i_colab_confirmation_results.json"
shutil.copy2(i_result_path, i_drive_path)
print("✅ 104I LOCKED CONFIRMATION PASS")


print("[8/8] Final registered verdict")
final_scale = i_result["scale_curve"][-1]
summary = {
    "verdict": "GLIM3_104FI_COLAB_CONFIRMATION_PASS",
    "f_verdict": f_result["verdict"],
    "f_tail_exact": f_result["branch"]["tail"]["exact_top16_recall"],
    "f_tail_hybrid": f_result["branch"]["tail"]["exact_plus_borrowed_fixed32_recall"],
    "f_hybrid_minus_control_p95": f_result["gains"]["tail_ordered_hybrid_minus_control_p95"],
    "i_verdict": i_result["verdict"],
    "i_final_layer_ratio": final_scale["transfer_layer_compression_ratio"],
    "i_final_system_ratio": final_scale["total_system_compression_ratio"],
    "i_transfer_max_difference": i_result["transfer_preservation"]["maximum_absolute_difference"],
    "f_result": str(f_drive_path),
    "i_result": str(i_drive_path),
    "f_stdout": str(f_log_path),
    "i_stdout": str(i_log_path),
    "environment": str(environment_path),
}
summary_path = output_dir / "glim3_104fi_colab_confirmation_summary.json"
summary_path.write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
print("\n✅ GLIM3 104F+104I COLAB CONFIRMATION PASS")

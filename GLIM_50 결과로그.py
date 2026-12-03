Mounted at /content/drive
[CORPUS-SHA256] 627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440
[SOURCE-SHA256] 67b27c535ad0550b83265d00949faca682ea4acda401a852c2a46c41e49e5a23
[GLIM50] device=NVIDIA A100-SXM4-40GB seq=1792 vram_gib=39.5 decay_ceiling=-0.000386801
[LOAD] source_tensors=103 new_role_tensors=2 vocab=2561
[ZERO-START] logits_max_abs=0
[VOCAB] sha256=6d39417cfca39a6ddeea1f46ff20f06962083787b8a244ab9a4a5ec072b4d396
[DATA-old] chars=479,921,857 windows=256 (forgetting probe)
[DATA] chars=962,723,852 bytes=2,345,562,482 oov=873 (0.000090680%)
[DATA] train_split=866,451,466 windows=483,456 batches=7,554 val_windows=1,024
[AUTO-BATCH] selected micro=64 accum=1
[VAL-before] {"ce": 2.072207482797759, "ppl": 7.942336351526656, "bpc": 2.989563459125329, "front_ce": 2.0964864446489857, "middle_ce": 2.0601898877065583, "back_ce": 2.059966597668702}
[VAL-old-before] {"ce": 1.7347302436828613, "ppl": 5.667398780959559, "bpc": 2.502686719841367, "front_ce": 1.7602921298999883, "middle_ce": 1.72982816839937, "back_ce": 1.714105019202599}
[GEN-before] {"new_characters": 128, "records": [{"prompt": "오늘 연구실에서 우리는", "generated": " 이 연구를 통해 우리가 어떤 사람들이 어떤 사람인지 알게 되었다. 그 사람들은 우리가 어떤 사람들인지 알고 있었다. 그들은 우리가 어떤 사람들인지 알고 있었다. 그들은 우리가 어떤 사람들인지 알고 있었다. 그들은 우리가 어떤 사", "trigram_repeat_rate": 0.626984126984127, "unique_character_ratio": 0.2109375}, {"prompt": "사람이 언어의 의미를 이해한다는 것은", "generated": " 그 자체로 의미가 있다. 언어는 언어의 기능을 통해 이해되고 이해되는 것이다. 언어는 언어의 기능을 통해 이해되고 이해되는 것이다. 언어는 언어의 기능을 통해 이해되고 이해된다. 언어는 언어의 기능을 통해 이해된다. 언어는 언어", "trigram_repeat_rate": 0.6666666666666667, "unique_character_ratio": 0.1875}, {"prompt": "인공지능이 긴 문맥을 기억하려면", "generated": " 인공지능(에이아이) 기술이 필요하다. 인공지능(에이아이)은 인공지능(에이아이) 기술을 이용하여 인공지능(에이아이)을 이용하여 인공지능(에이아이)을 이용하여 인공지능(에이아이)을 만들어내는 것이다. 이 과정에서 인공지능(에이아이)", "trigram_repeat_rate": 0.5873015873015873, "unique_character_ratio": 0.234375}, {"prompt": "옛날 어느 작은 마을에", "generated": " 사는 한 여인이 살고 있었다. 그녀는 그 마을에 살고 있었다. 그녀는 그 마을에 살고 있었다. 그녀는 그 마을에 살고 있었다. 그녀는 그 마을에 살고 있었다. 그녀는 그 마을에 살고 있었다. 그녀는 그 마을에 살고 있었다. 그녀", "trigram_repeat_rate": 0.7857142857142857, "unique_character_ratio": 0.140625}], "mean_trigram_repeat_rate": 0.6666666666666666, "mean_unique_character_ratio": 0.193359375}
[VAL-mini] {"step": 0, "trigger": "baseline", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": 0.0, "delta_bpc_from_baseline": 0.0, "metrics": {"ce": 2.0761935029711043, "ppl": 7.974057843701017, "bpc": 2.9953140706622974, "front_ce": 2.089271813780818, "middle_ce": 2.055796049747435, "back_ce": 2.0835004825655834}}
[VAL-old] {"step": 0, "trigger": "baseline", "windows": 256, "delta_ce_from_baseline": 0.0, "delta_bpc_from_baseline": 0.0, "metrics": {"ce": 1.7347302436828613, "ppl": 5.667398780959559, "bpc": 2.502686719841367, "front_ce": 1.7602921298999883, "middle_ce": 1.72982816839937, "back_ce": 1.714105019202599}}
[TRAIN] step=1/7,554 ce=1.93825 lr=1.200e-06 steps/s=0.182 eta_h=11.53
[TRAIN] step=10/7,554 ce=1.92277 lr=6.600e-06 steps/s=0.200 eta_h=10.45
[TRAIN] step=20/7,554 ce=1.92300 lr=1.260e-05 steps/s=0.201 eta_h=10.39
[TRAIN] step=30/7,554 ce=1.92375 lr=1.860e-05 steps/s=0.202 eta_h=10.37
[TRAIN] step=40/7,554 ce=1.92547 lr=2.460e-05 steps/s=0.202 eta_h=10.35
[TRAIN] step=50/7,554 ce=1.92410 lr=3.000e-05 steps/s=0.202 eta_h=10.33
[TRAIN] step=60/7,554 ce=1.92512 lr=3.000e-05 steps/s=0.202 eta_h=10.31
[TRAIN] step=70/7,554 ce=1.92542 lr=3.000e-05 steps/s=0.202 eta_h=10.30
[TRAIN] step=80/7,554 ce=1.92726 lr=3.000e-05 steps/s=0.202 eta_h=10.28
[TRAIN] step=90/7,554 ce=1.92784 lr=3.000e-05 steps/s=0.202 eta_h=10.26
[TRAIN] step=100/7,554 ce=1.92747 lr=3.000e-05 steps/s=0.202 eta_h=10.25
[TRAIN] step=110/7,554 ce=1.92681 lr=3.000e-05 steps/s=0.202 eta_h=10.24
[TRAIN] step=120/7,554 ce=1.92667 lr=2.999e-05 steps/s=0.202 eta_h=10.22
[TRAIN] step=130/7,554 ce=1.92683 lr=2.999e-05 steps/s=0.202 eta_h=10.21
[TRAIN] step=140/7,554 ce=1.92662 lr=2.999e-05 steps/s=0.202 eta_h=10.19
[TRAIN] step=150/7,554 ce=1.92671 lr=2.999e-05 steps/s=0.202 eta_h=10.18
[TRAIN] step=160/7,554 ce=1.92684 lr=2.999e-05 steps/s=0.202 eta_h=10.16
[TRAIN] step=170/7,554 ce=1.92746 lr=2.998e-05 steps/s=0.202 eta_h=10.15
[TRAIN] step=180/7,554 ce=1.92743 lr=2.998e-05 steps/s=0.202 eta_h=10.13
[TRAIN] step=190/7,554 ce=1.92789 lr=2.998e-05 steps/s=0.202 eta_h=10.12
[TRAIN] step=200/7,554 ce=1.92770 lr=2.997e-05 steps/s=0.202 eta_h=10.11
[TRAIN] step=210/7,554 ce=1.92747 lr=2.997e-05 steps/s=0.202 eta_h=10.09
[TRAIN] step=220/7,554 ce=1.92722 lr=2.997e-05 steps/s=0.202 eta_h=10.08
[TRAIN] step=230/7,554 ce=1.92757 lr=2.996e-05 steps/s=0.202 eta_h=10.07
[TRAIN] step=240/7,554 ce=1.92781 lr=2.996e-05 steps/s=0.202 eta_h=10.05
[TRAIN] step=250/7,554 ce=1.92804 lr=2.995e-05 steps/s=0.202 eta_h=10.04
[VAL-mini] {"step": 250, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.003628287996564783, "delta_bpc_from_baseline": -0.0052345130995608, "metrics": {"ce": 2.0725652149745395, "ppl": 7.945178089058584, "bpc": 2.9900795575627366, "front_ce": 2.0856069184627564, "middle_ce": 2.0521336592222177, "back_ce": 2.0799425565279446}}
[VAL-old] {"step": 250, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0009382367134094238, "delta_bpc_from_baseline": 0.0013535894536156334, "metrics": {"ce": 1.7356684803962708, "ppl": 5.672718637817643, "bpc": 2.504040309294983, "front_ce": 1.7614165454653639, "middle_ce": 1.730693887426226, "back_ce": 1.714929772061249}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=250
[TRAIN] step=260/7,554 ce=1.92841 lr=2.995e-05 steps/s=0.197 eta_h=10.31
[TRAIN] step=270/7,554 ce=1.92874 lr=2.994e-05 steps/s=0.197 eta_h=10.28
[TRAIN] step=280/7,554 ce=1.92860 lr=2.994e-05 steps/s=0.197 eta_h=10.26
[TRAIN] step=290/7,554 ce=1.92878 lr=2.993e-05 steps/s=0.197 eta_h=10.24
[TRAIN] step=300/7,554 ce=1.92831 lr=2.993e-05 steps/s=0.197 eta_h=10.21
[TRAIN] step=310/7,554 ce=1.92812 lr=2.992e-05 steps/s=0.197 eta_h=10.19
[TRAIN] step=320/7,554 ce=1.92843 lr=2.991e-05 steps/s=0.198 eta_h=10.17
[TRAIN] step=330/7,554 ce=1.92848 lr=2.991e-05 steps/s=0.198 eta_h=10.15
[TRAIN] step=340/7,554 ce=1.92877 lr=2.990e-05 steps/s=0.198 eta_h=10.13
[TRAIN] step=350/7,554 ce=1.92867 lr=2.989e-05 steps/s=0.198 eta_h=10.11
[TRAIN] step=360/7,554 ce=1.92838 lr=2.989e-05 steps/s=0.198 eta_h=10.09
[TRAIN] step=370/7,554 ce=1.92857 lr=2.988e-05 steps/s=0.198 eta_h=10.07
[TRAIN] step=380/7,554 ce=1.92886 lr=2.987e-05 steps/s=0.198 eta_h=10.05
[TRAIN] step=390/7,554 ce=1.92914 lr=2.986e-05 steps/s=0.198 eta_h=10.03
[TRAIN] step=400/7,554 ce=1.92935 lr=2.986e-05 steps/s=0.198 eta_h=10.02
[TRAIN] step=410/7,554 ce=1.92891 lr=2.985e-05 steps/s=0.198 eta_h=10.00
[TRAIN] step=420/7,554 ce=1.92834 lr=2.984e-05 steps/s=0.199 eta_h=9.98
[TRAIN] step=430/7,554 ce=1.92798 lr=2.983e-05 steps/s=0.199 eta_h=9.96
[TRAIN] step=440/7,554 ce=1.92804 lr=2.982e-05 steps/s=0.199 eta_h=9.95
[TRAIN] step=450/7,554 ce=1.92792 lr=2.981e-05 steps/s=0.199 eta_h=9.93
[TRAIN] step=460/7,554 ce=1.92815 lr=2.980e-05 steps/s=0.199 eta_h=9.91
[TRAIN] step=470/7,554 ce=1.92795 lr=2.979e-05 steps/s=0.199 eta_h=9.89
[TRAIN] step=480/7,554 ce=1.92785 lr=2.978e-05 steps/s=0.199 eta_h=9.88
[TRAIN] step=490/7,554 ce=1.92826 lr=2.977e-05 steps/s=0.199 eta_h=9.86
[TRAIN] step=500/7,554 ce=1.92821 lr=2.976e-05 steps/s=0.199 eta_h=9.84
[VAL-mini] {"step": 500, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.006276420184544218, "delta_bpc_from_baseline": -0.009054960274777368, "metrics": {"ce": 2.06991708278656, "ppl": 7.924166040841425, "bpc": 2.98625911038752, "front_ce": 2.0827340999839694, "middle_ce": 2.0495452880859375, "back_ce": 2.077459328948056}}
[VAL-old] {"step": 500, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0009317057473319235, "delta_bpc_from_baseline": 0.001344167261243534, "metrics": {"ce": 1.7356619494301933, "ppl": 5.672681589605633, "bpc": 2.5040308871026107, "front_ce": 1.761353146091378, "middle_ce": 1.730755286799803, "back_ce": 1.7149121849034543}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=500
[TRAIN] step=510/7,554 ce=1.92814 lr=2.975e-05 steps/s=0.196 eta_h=9.96
[TRAIN] step=520/7,554 ce=1.92782 lr=2.974e-05 steps/s=0.196 eta_h=9.95
[TRAIN] step=530/7,554 ce=1.92756 lr=2.973e-05 steps/s=0.197 eta_h=9.93
[TRAIN] step=540/7,554 ce=1.92739 lr=2.972e-05 steps/s=0.197 eta_h=9.91
[TRAIN] step=550/7,554 ce=1.92722 lr=2.971e-05 steps/s=0.197 eta_h=9.89
[TRAIN] step=560/7,554 ce=1.92735 lr=2.969e-05 steps/s=0.197 eta_h=9.87
[TRAIN] step=570/7,554 ce=1.92699 lr=2.968e-05 steps/s=0.197 eta_h=9.85
[TRAIN] step=580/7,554 ce=1.92677 lr=2.967e-05 steps/s=0.197 eta_h=9.83
[TRAIN] step=590/7,554 ce=1.92685 lr=2.966e-05 steps/s=0.197 eta_h=9.82
[TRAIN] step=600/7,554 ce=1.92670 lr=2.964e-05 steps/s=0.197 eta_h=9.80
[TRAIN] step=610/7,554 ce=1.92650 lr=2.963e-05 steps/s=0.197 eta_h=9.78
[TRAIN] step=620/7,554 ce=1.92657 lr=2.962e-05 steps/s=0.197 eta_h=9.76
[TRAIN] step=630/7,554 ce=1.92661 lr=2.960e-05 steps/s=0.197 eta_h=9.75
[TRAIN] step=640/7,554 ce=1.92658 lr=2.959e-05 steps/s=0.197 eta_h=9.73
[TRAIN] step=650/7,554 ce=1.92642 lr=2.958e-05 steps/s=0.197 eta_h=9.71
[TRAIN] step=660/7,554 ce=1.92657 lr=2.956e-05 steps/s=0.198 eta_h=9.69
[TRAIN] step=670/7,554 ce=1.92666 lr=2.955e-05 steps/s=0.198 eta_h=9.68
[TRAIN] step=680/7,554 ce=1.92653 lr=2.953e-05 steps/s=0.198 eta_h=9.66
[TRAIN] step=690/7,554 ce=1.92654 lr=2.952e-05 steps/s=0.198 eta_h=9.64
[TRAIN] step=700/7,554 ce=1.92657 lr=2.950e-05 steps/s=0.198 eta_h=9.63
[TRAIN] step=710/7,554 ce=1.92648 lr=2.949e-05 steps/s=0.198 eta_h=9.61
[TRAIN] step=720/7,554 ce=1.92648 lr=2.947e-05 steps/s=0.198 eta_h=9.59
[TRAIN] step=730/7,554 ce=1.92643 lr=2.946e-05 steps/s=0.198 eta_h=9.58
[TRAIN] step=740/7,554 ce=1.92626 lr=2.944e-05 steps/s=0.198 eta_h=9.56
[TRAIN] step=750/7,554 ce=1.92618 lr=2.942e-05 steps/s=0.198 eta_h=9.54
[VAL-mini] {"step": 750, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.011328629084995878, "delta_bpc_from_baseline": -0.016343757000993886, "metrics": {"ce": 2.0648648738861084, "ppl": 7.884232459978961, "bpc": 2.9789703136613035, "front_ce": 2.078086789129567, "middle_ce": 2.044544469172032, "back_ce": 2.071951339874778}}
[VAL-old] {"step": 750, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.001488464219229657, "delta_bpc_from_baseline": 0.002147399947623363, "metrics": {"ce": 1.736218707902091, "ppl": 5.6758407825111235, "bpc": 2.5048341197889905, "front_ce": 1.7619584113908573, "middle_ce": 1.7310511590647737, "back_ce": 1.7156808910561245}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=750
[TRAIN] step=760/7,554 ce=1.92599 lr=2.941e-05 steps/s=0.196 eta_h=9.62
[TRAIN] step=770/7,554 ce=1.92593 lr=2.939e-05 steps/s=0.196 eta_h=9.60
[TRAIN] step=780/7,554 ce=1.92611 lr=2.937e-05 steps/s=0.196 eta_h=9.58
[TRAIN] step=790/7,554 ce=1.92601 lr=2.936e-05 steps/s=0.196 eta_h=9.56
[TRAIN] step=800/7,554 ce=1.92590 lr=2.934e-05 steps/s=0.197 eta_h=9.54
[TRAIN] step=810/7,554 ce=1.92570 lr=2.932e-05 steps/s=0.197 eta_h=9.53
[TRAIN] step=820/7,554 ce=1.92550 lr=2.930e-05 steps/s=0.197 eta_h=9.51
[TRAIN] step=830/7,554 ce=1.92527 lr=2.929e-05 steps/s=0.197 eta_h=9.49
[TRAIN] step=840/7,554 ce=1.92532 lr=2.927e-05 steps/s=0.197 eta_h=9.48
[TRAIN] step=850/7,554 ce=1.92543 lr=2.925e-05 steps/s=0.197 eta_h=9.46
[TRAIN] step=860/7,554 ce=1.92531 lr=2.923e-05 steps/s=0.197 eta_h=9.44
[TRAIN] step=870/7,554 ce=1.92514 lr=2.921e-05 steps/s=0.197 eta_h=9.43
[TRAIN] step=880/7,554 ce=1.92499 lr=2.919e-05 steps/s=0.197 eta_h=9.41
[TRAIN] step=890/7,554 ce=1.92479 lr=2.917e-05 steps/s=0.197 eta_h=9.39
[TRAIN] step=900/7,554 ce=1.92464 lr=2.915e-05 steps/s=0.197 eta_h=9.38
[TRAIN] step=910/7,554 ce=1.92452 lr=2.913e-05 steps/s=0.197 eta_h=9.36
[TRAIN] step=920/7,554 ce=1.92447 lr=2.911e-05 steps/s=0.197 eta_h=9.34
[TRAIN] step=930/7,554 ce=1.92445 lr=2.909e-05 steps/s=0.197 eta_h=9.33
[TRAIN] step=940/7,554 ce=1.92438 lr=2.907e-05 steps/s=0.197 eta_h=9.31
[TRAIN] step=950/7,554 ce=1.92454 lr=2.905e-05 steps/s=0.197 eta_h=9.29
[TRAIN] step=960/7,554 ce=1.92439 lr=2.903e-05 steps/s=0.197 eta_h=9.28
[TRAIN] step=970/7,554 ce=1.92441 lr=2.901e-05 steps/s=0.198 eta_h=9.26
[TRAIN] step=980/7,554 ce=1.92437 lr=2.899e-05 steps/s=0.198 eta_h=9.24
[TRAIN] step=990/7,554 ce=1.92438 lr=2.897e-05 steps/s=0.198 eta_h=9.23
[TRAIN] step=1,000/7,554 ce=1.92435 lr=2.895e-05 steps/s=0.198 eta_h=9.21
[VAL-mini] {"step": 1000, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.014536551066807402, "delta_bpc_from_baseline": -0.020971810135712143, "metrics": {"ce": 2.061656951904297, "ppl": 7.858980981402228, "bpc": 2.9743422605265852, "front_ce": 2.0749795424878297, "middle_ce": 2.0405668836941873, "back_ce": 2.069411414921483}}
[VAL-old] {"step": 1000, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0016957776887076559, "delta_bpc_from_baseline": 0.0024464900619487473, "metrics": {"ce": 1.736426021371569, "ppl": 5.6770175827350045, "bpc": 2.505133209903316, "front_ce": 1.7620670248315962, "middle_ce": 1.731461817295707, "back_ce": 1.7157838687450193}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=1,000
[TRAIN] step=1,010/7,554 ce=1.92436 lr=2.892e-05 steps/s=0.196 eta_h=9.26
[TRAIN] step=1,020/7,554 ce=1.92432 lr=2.890e-05 steps/s=0.196 eta_h=9.24
[TRAIN] step=1,030/7,554 ce=1.92439 lr=2.888e-05 steps/s=0.196 eta_h=9.23
[TRAIN] step=1,040/7,554 ce=1.92447 lr=2.886e-05 steps/s=0.196 eta_h=9.21
[TRAIN] step=1,050/7,554 ce=1.92447 lr=2.883e-05 steps/s=0.197 eta_h=9.19
[TRAIN] step=1,060/7,554 ce=1.92439 lr=2.881e-05 steps/s=0.197 eta_h=9.18
[TRAIN] step=1,070/7,554 ce=1.92427 lr=2.879e-05 steps/s=0.197 eta_h=9.16
[TRAIN] step=1,080/7,554 ce=1.92422 lr=2.876e-05 steps/s=0.197 eta_h=9.14
[TRAIN] step=1,090/7,554 ce=1.92415 lr=2.874e-05 steps/s=0.197 eta_h=9.13
[TRAIN] step=1,100/7,554 ce=1.92418 lr=2.872e-05 steps/s=0.197 eta_h=9.11
[TRAIN] step=1,110/7,554 ce=1.92411 lr=2.869e-05 steps/s=0.197 eta_h=9.09
[TRAIN] step=1,120/7,554 ce=1.92400 lr=2.867e-05 steps/s=0.197 eta_h=9.08
[TRAIN] step=1,130/7,554 ce=1.92403 lr=2.864e-05 steps/s=0.197 eta_h=9.06
[TRAIN] step=1,140/7,554 ce=1.92400 lr=2.862e-05 steps/s=0.197 eta_h=9.04
[TRAIN] step=1,150/7,554 ce=1.92400 lr=2.859e-05 steps/s=0.197 eta_h=9.03
[TRAIN] step=1,160/7,554 ce=1.92405 lr=2.857e-05 steps/s=0.197 eta_h=9.01
[TRAIN] step=1,170/7,554 ce=1.92412 lr=2.854e-05 steps/s=0.197 eta_h=8.99
[TRAIN] step=1,180/7,554 ce=1.92411 lr=2.852e-05 steps/s=0.197 eta_h=8.98
[TRAIN] step=1,190/7,554 ce=1.92423 lr=2.849e-05 steps/s=0.197 eta_h=8.96
[TRAIN] step=1,200/7,554 ce=1.92419 lr=2.847e-05 steps/s=0.197 eta_h=8.95
[TRAIN] step=1,210/7,554 ce=1.92417 lr=2.844e-05 steps/s=0.197 eta_h=8.93
[TRAIN] step=1,220/7,554 ce=1.92415 lr=2.841e-05 steps/s=0.197 eta_h=8.91
[TRAIN] step=1,230/7,554 ce=1.92408 lr=2.839e-05 steps/s=0.197 eta_h=8.90
[TRAIN] step=1,240/7,554 ce=1.92402 lr=2.836e-05 steps/s=0.197 eta_h=8.88
[TRAIN] step=1,250/7,554 ce=1.92402 lr=2.833e-05 steps/s=0.198 eta_h=8.87
[VAL-mini] {"step": 1250, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.01972728116171707, "delta_bpc_from_baseline": -0.028460450702231466, "metrics": {"ce": 2.056466221809387, "ppl": 7.818292824284914, "bpc": 2.966853619960066, "front_ce": 2.0697383912564122, "middle_ce": 2.0354028187405127, "back_ce": 2.0642443245469924}}
[VAL-old] {"step": 1250, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0015254701886857625, "delta_bpc_from_baseline": 0.002200788276240928, "metrics": {"ce": 1.736255713871547, "ppl": 5.676050826388174, "bpc": 2.504887508117608, "front_ce": 1.7618979640941523, "middle_ce": 1.7313868524241487, "back_ce": 1.7155170695837525}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=1,250
[TRAIN] step=1,260/7,554 ce=1.92409 lr=2.830e-05 steps/s=0.196 eta_h=8.90
[TRAIN] step=1,270/7,554 ce=1.92417 lr=2.828e-05 steps/s=0.197 eta_h=8.88
[TRAIN] step=1,280/7,554 ce=1.92409 lr=2.825e-05 steps/s=0.197 eta_h=8.87
[TRAIN] step=1,290/7,554 ce=1.92398 lr=2.822e-05 steps/s=0.197 eta_h=8.85
[TRAIN] step=1,300/7,554 ce=1.92382 lr=2.819e-05 steps/s=0.197 eta_h=8.83
[TRAIN] step=1,310/7,554 ce=1.92386 lr=2.816e-05 steps/s=0.197 eta_h=8.82
[TRAIN] step=1,320/7,554 ce=1.92379 lr=2.814e-05 steps/s=0.197 eta_h=8.80
[TRAIN] step=1,330/7,554 ce=1.92380 lr=2.811e-05 steps/s=0.197 eta_h=8.78
[TRAIN] step=1,340/7,554 ce=1.92381 lr=2.808e-05 steps/s=0.197 eta_h=8.77
[TRAIN] step=1,350/7,554 ce=1.92389 lr=2.805e-05 steps/s=0.197 eta_h=8.75
[TRAIN] step=1,360/7,554 ce=1.92376 lr=2.802e-05 steps/s=0.197 eta_h=8.74
[TRAIN] step=1,370/7,554 ce=1.92375 lr=2.799e-05 steps/s=0.197 eta_h=8.72
[TRAIN] step=1,380/7,554 ce=1.92370 lr=2.796e-05 steps/s=0.197 eta_h=8.70
[TRAIN] step=1,390/7,554 ce=1.92365 lr=2.793e-05 steps/s=0.197 eta_h=8.69
[TRAIN] step=1,400/7,554 ce=1.92368 lr=2.790e-05 steps/s=0.197 eta_h=8.67
[TRAIN] step=1,410/7,554 ce=1.92367 lr=2.787e-05 steps/s=0.197 eta_h=8.66
[TRAIN] step=1,420/7,554 ce=1.92370 lr=2.784e-05 steps/s=0.197 eta_h=8.64
[TRAIN] step=1,430/7,554 ce=1.92369 lr=2.781e-05 steps/s=0.197 eta_h=8.63
[TRAIN] step=1,440/7,554 ce=1.92361 lr=2.778e-05 steps/s=0.197 eta_h=8.61
[TRAIN] step=1,450/7,554 ce=1.92355 lr=2.775e-05 steps/s=0.197 eta_h=8.59
[TRAIN] step=1,460/7,554 ce=1.92346 lr=2.772e-05 steps/s=0.197 eta_h=8.58
[TRAIN] step=1,470/7,554 ce=1.92341 lr=2.768e-05 steps/s=0.197 eta_h=8.56
[TRAIN] step=1,480/7,554 ce=1.92337 lr=2.765e-05 steps/s=0.197 eta_h=8.55
[TRAIN] step=1,490/7,554 ce=1.92333 lr=2.762e-05 steps/s=0.197 eta_h=8.53
[TRAIN] step=1,500/7,554 ce=1.92328 lr=2.759e-05 steps/s=0.197 eta_h=8.52
[VAL-mini] {"step": 1500, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.022137556757245935, "delta_bpc_from_baseline": -0.03193774335107635, "metrics": {"ce": 2.0540559462138583, "ppl": 7.799471275563487, "bpc": 2.963376327311221, "front_ce": 2.067871119309111, "middle_ce": 2.0328427159806193, "back_ce": 2.0614417085679477}}
[VAL-old] {"step": 1500, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0014958551951818055, "delta_bpc_from_baseline": 0.002158062871976618, "metrics": {"ce": 1.7362260988780431, "ppl": 5.675882732668882, "bpc": 2.5048447827133438, "front_ce": 1.7619882324832168, "middle_ce": 1.7310256382927822, "back_ce": 1.7156988035476328}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=1,500
[TRAIN] step=1,510/7,554 ce=1.92332 lr=2.756e-05 steps/s=0.197 eta_h=8.54
[TRAIN] step=1,520/7,554 ce=1.92329 lr=2.752e-05 steps/s=0.197 eta_h=8.52
[TRAIN] step=1,530/7,554 ce=1.92332 lr=2.749e-05 steps/s=0.197 eta_h=8.51
[TRAIN] step=1,540/7,554 ce=1.92335 lr=2.746e-05 steps/s=0.197 eta_h=8.49
[TRAIN] step=1,550/7,554 ce=1.92339 lr=2.742e-05 steps/s=0.197 eta_h=8.48
[TRAIN] step=1,560/7,554 ce=1.92338 lr=2.739e-05 steps/s=0.197 eta_h=8.46
[TRAIN] step=1,570/7,554 ce=1.92338 lr=2.736e-05 steps/s=0.197 eta_h=8.45
[TRAIN] step=1,580/7,554 ce=1.92330 lr=2.732e-05 steps/s=0.197 eta_h=8.43
[TRAIN] step=1,590/7,554 ce=1.92328 lr=2.729e-05 steps/s=0.197 eta_h=8.41
[TRAIN] step=1,600/7,554 ce=1.92328 lr=2.726e-05 steps/s=0.197 eta_h=8.40
[TRAIN] step=1,610/7,554 ce=1.92324 lr=2.722e-05 steps/s=0.197 eta_h=8.38
[TRAIN] step=1,620/7,554 ce=1.92330 lr=2.719e-05 steps/s=0.197 eta_h=8.37
[TRAIN] step=1,630/7,554 ce=1.92328 lr=2.715e-05 steps/s=0.197 eta_h=8.35
[TRAIN] step=1,640/7,554 ce=1.92324 lr=2.712e-05 steps/s=0.197 eta_h=8.34
[TRAIN] step=1,650/7,554 ce=1.92325 lr=2.708e-05 steps/s=0.197 eta_h=8.32
[TRAIN] step=1,660/7,554 ce=1.92323 lr=2.705e-05 steps/s=0.197 eta_h=8.31
[TRAIN] step=1,670/7,554 ce=1.92316 lr=2.701e-05 steps/s=0.197 eta_h=8.29
[TRAIN] step=1,680/7,554 ce=1.92312 lr=2.698e-05 steps/s=0.197 eta_h=8.27
[TRAIN] step=1,690/7,554 ce=1.92315 lr=2.694e-05 steps/s=0.197 eta_h=8.26
[TRAIN] step=1,700/7,554 ce=1.92308 lr=2.691e-05 steps/s=0.197 eta_h=8.24
[TRAIN] step=1,710/7,554 ce=1.92300 lr=2.687e-05 steps/s=0.197 eta_h=8.23
[TRAIN] step=1,720/7,554 ce=1.92294 lr=2.683e-05 steps/s=0.197 eta_h=8.21
[TRAIN] step=1,730/7,554 ce=1.92286 lr=2.680e-05 steps/s=0.197 eta_h=8.20
[TRAIN] step=1,740/7,554 ce=1.92282 lr=2.676e-05 steps/s=0.197 eta_h=8.18
[TRAIN] step=1,750/7,554 ce=1.92281 lr=2.672e-05 steps/s=0.197 eta_h=8.17
[VAL-mini] {"step": 1750, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.025298237800598145, "delta_bpc_from_baseline": -0.03649764221815266, "metrics": {"ce": 2.050895265170506, "ppl": 7.774858551529677, "bpc": 2.9588164284441447, "front_ce": 2.0648515148578177, "middle_ce": 2.030133935874032, "back_ce": 2.05768904159699}}
[VAL-old] {"step": 1750, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0018896205084664164, "delta_bpc_from_baseline": 0.002726146136726726, "metrics": {"ce": 1.7366198641913277, "ppl": 5.678118138495032, "bpc": 2.505412865978094, "front_ce": 1.7623771463007583, "middle_ce": 1.7314050505109368, "back_ce": 1.716111703062536}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=1,750
[TRAIN] step=1,760/7,554 ce=1.92279 lr=2.669e-05 steps/s=0.197 eta_h=8.18
[TRAIN] step=1,770/7,554 ce=1.92281 lr=2.665e-05 steps/s=0.197 eta_h=8.17
[TRAIN] step=1,780/7,554 ce=1.92277 lr=2.661e-05 steps/s=0.197 eta_h=8.15
[TRAIN] step=1,790/7,554 ce=1.92276 lr=2.657e-05 steps/s=0.197 eta_h=8.14
[TRAIN] step=1,800/7,554 ce=1.92270 lr=2.654e-05 steps/s=0.197 eta_h=8.12
[TRAIN] step=1,810/7,554 ce=1.92275 lr=2.650e-05 steps/s=0.197 eta_h=8.11
[TRAIN] step=1,820/7,554 ce=1.92270 lr=2.646e-05 steps/s=0.197 eta_h=8.09
[TRAIN] step=1,830/7,554 ce=1.92265 lr=2.642e-05 steps/s=0.197 eta_h=8.08
[TRAIN] step=1,840/7,554 ce=1.92259 lr=2.638e-05 steps/s=0.197 eta_h=8.06
[TRAIN] step=1,850/7,554 ce=1.92256 lr=2.634e-05 steps/s=0.197 eta_h=8.05
[TRAIN] step=1,860/7,554 ce=1.92250 lr=2.631e-05 steps/s=0.197 eta_h=8.03
[TRAIN] step=1,870/7,554 ce=1.92242 lr=2.627e-05 steps/s=0.197 eta_h=8.02
[TRAIN] step=1,880/7,554 ce=1.92238 lr=2.623e-05 steps/s=0.197 eta_h=8.00
[SAVE-milestone] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_25pct.pt step=1,888
[TRAIN] step=1,890/7,554 ce=1.92246 lr=2.619e-05 steps/s=0.197 eta_h=7.98
[TRAIN] step=1,900/7,554 ce=1.92235 lr=2.615e-05 steps/s=0.197 eta_h=7.97
[TRAIN] step=1,910/7,554 ce=1.92227 lr=2.611e-05 steps/s=0.197 eta_h=7.95
[TRAIN] step=1,920/7,554 ce=1.92219 lr=2.607e-05 steps/s=0.197 eta_h=7.94
[TRAIN] step=1,930/7,554 ce=1.92220 lr=2.603e-05 steps/s=0.197 eta_h=7.92
[TRAIN] step=1,940/7,554 ce=1.92217 lr=2.599e-05 steps/s=0.197 eta_h=7.91
[TRAIN] step=1,950/7,554 ce=1.92213 lr=2.595e-05 steps/s=0.197 eta_h=7.89
[TRAIN] step=1,960/7,554 ce=1.92208 lr=2.591e-05 steps/s=0.197 eta_h=7.88
[TRAIN] step=1,970/7,554 ce=1.92203 lr=2.587e-05 steps/s=0.197 eta_h=7.86
[TRAIN] step=1,980/7,554 ce=1.92201 lr=2.583e-05 steps/s=0.197 eta_h=7.85
[TRAIN] step=1,990/7,554 ce=1.92201 lr=2.579e-05 steps/s=0.197 eta_h=7.83
[TRAIN] step=2,000/7,554 ce=1.92200 lr=2.575e-05 steps/s=0.197 eta_h=7.82
[VAL-mini] {"step": 2000, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.027102300098964083, "delta_bpc_from_baseline": -0.039100353949459876, "metrics": {"ce": 2.04909120287214, "ppl": 7.760844866922557, "bpc": 2.9562137167128375, "front_ce": 2.0627670927063706, "middle_ce": 2.02849526461245, "back_ce": 2.0559997303430055}}
[VAL-old] {"step": 2000, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0021292311804634867, "delta_bpc_from_baseline": 0.0030718312649606894, "metrics": {"ce": 1.7368594748633248, "ppl": 5.679478839210572, "bpc": 2.505758551106328, "front_ce": 1.7625586862739806, "middle_ce": 1.731834865295308, "back_ce": 1.7162194331752816}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=2,000
[TRAIN] step=2,010/7,554 ce=1.92189 lr=2.570e-05 steps/s=0.197 eta_h=7.83
[TRAIN] step=2,020/7,554 ce=1.92190 lr=2.566e-05 steps/s=0.197 eta_h=7.81
[TRAIN] step=2,030/7,554 ce=1.92182 lr=2.562e-05 steps/s=0.197 eta_h=7.80
[TRAIN] step=2,040/7,554 ce=1.92180 lr=2.558e-05 steps/s=0.197 eta_h=7.78
[TRAIN] step=2,050/7,554 ce=1.92178 lr=2.554e-05 steps/s=0.197 eta_h=7.77
[TRAIN] step=2,060/7,554 ce=1.92178 lr=2.550e-05 steps/s=0.197 eta_h=7.75
[TRAIN] step=2,070/7,554 ce=1.92177 lr=2.545e-05 steps/s=0.197 eta_h=7.74
[TRAIN] step=2,080/7,554 ce=1.92175 lr=2.541e-05 steps/s=0.197 eta_h=7.72
[TRAIN] step=2,090/7,554 ce=1.92180 lr=2.537e-05 steps/s=0.197 eta_h=7.71
[TRAIN] step=2,100/7,554 ce=1.92170 lr=2.533e-05 steps/s=0.197 eta_h=7.69
[TRAIN] step=2,110/7,554 ce=1.92172 lr=2.528e-05 steps/s=0.197 eta_h=7.68
[TRAIN] step=2,120/7,554 ce=1.92161 lr=2.524e-05 steps/s=0.197 eta_h=7.66
[TRAIN] step=2,130/7,554 ce=1.92151 lr=2.520e-05 steps/s=0.197 eta_h=7.65
[TRAIN] step=2,140/7,554 ce=1.92150 lr=2.515e-05 steps/s=0.197 eta_h=7.63
[TRAIN] step=2,150/7,554 ce=1.92149 lr=2.511e-05 steps/s=0.197 eta_h=7.62
[TRAIN] step=2,160/7,554 ce=1.92144 lr=2.507e-05 steps/s=0.197 eta_h=7.60
[TRAIN] step=2,170/7,554 ce=1.92139 lr=2.502e-05 steps/s=0.197 eta_h=7.59
[TRAIN] step=2,180/7,554 ce=1.92137 lr=2.498e-05 steps/s=0.197 eta_h=7.57
[TRAIN] step=2,190/7,554 ce=1.92134 lr=2.493e-05 steps/s=0.197 eta_h=7.56
[TRAIN] step=2,200/7,554 ce=1.92127 lr=2.489e-05 steps/s=0.197 eta_h=7.54
[TRAIN] step=2,210/7,554 ce=1.92120 lr=2.485e-05 steps/s=0.197 eta_h=7.53
[TRAIN] step=2,220/7,554 ce=1.92118 lr=2.480e-05 steps/s=0.197 eta_h=7.51
[TRAIN] step=2,230/7,554 ce=1.92108 lr=2.476e-05 steps/s=0.197 eta_h=7.50
[TRAIN] step=2,240/7,554 ce=1.92109 lr=2.471e-05 steps/s=0.197 eta_h=7.48
[TRAIN] step=2,250/7,554 ce=1.92108 lr=2.467e-05 steps/s=0.197 eta_h=7.47
[VAL-mini] {"step": 2250, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.030686106000628044, "delta_bpc_from_baseline": -0.04427069295129904, "metrics": {"ce": 2.0455073969704762, "ppl": 7.733081284647092, "bpc": 2.9510433777109983, "front_ce": 2.05962084286177, "middle_ce": 2.0245845928863067, "back_ce": 2.0523053172440036}}
[VAL-old] {"step": 2250, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.001951668943677598, "delta_bpc_from_baseline": 0.002815663106500832, "metrics": {"ce": 1.736681912626539, "ppl": 5.678470467771097, "bpc": 2.505502382947868, "front_ce": 1.7626698939644512, "middle_ce": 1.7316391719645592, "back_ce": 1.715771640024855}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=2,250
[TRAIN] step=2,260/7,554 ce=1.92106 lr=2.462e-05 steps/s=0.197 eta_h=7.48
[TRAIN] step=2,270/7,554 ce=1.92107 lr=2.458e-05 steps/s=0.197 eta_h=7.46
[TRAIN] step=2,280/7,554 ce=1.92103 lr=2.453e-05 steps/s=0.197 eta_h=7.45
[TRAIN] step=2,290/7,554 ce=1.92103 lr=2.449e-05 steps/s=0.197 eta_h=7.43
[TRAIN] step=2,300/7,554 ce=1.92092 lr=2.444e-05 steps/s=0.197 eta_h=7.42
[TRAIN] step=2,310/7,554 ce=1.92092 lr=2.439e-05 steps/s=0.197 eta_h=7.40
[TRAIN] step=2,320/7,554 ce=1.92085 lr=2.435e-05 steps/s=0.197 eta_h=7.39
[TRAIN] step=2,330/7,554 ce=1.92080 lr=2.430e-05 steps/s=0.197 eta_h=7.37
[TRAIN] step=2,340/7,554 ce=1.92083 lr=2.426e-05 steps/s=0.197 eta_h=7.36
[TRAIN] step=2,350/7,554 ce=1.92078 lr=2.421e-05 steps/s=0.197 eta_h=7.34
[TRAIN] step=2,360/7,554 ce=1.92072 lr=2.416e-05 steps/s=0.197 eta_h=7.33
[TRAIN] step=2,370/7,554 ce=1.92071 lr=2.412e-05 steps/s=0.197 eta_h=7.31
[TRAIN] step=2,380/7,554 ce=1.92068 lr=2.407e-05 steps/s=0.197 eta_h=7.30
[TRAIN] step=2,390/7,554 ce=1.92065 lr=2.402e-05 steps/s=0.197 eta_h=7.28
[TRAIN] step=2,400/7,554 ce=1.92066 lr=2.398e-05 steps/s=0.197 eta_h=7.27
[TRAIN] step=2,410/7,554 ce=1.92059 lr=2.393e-05 steps/s=0.197 eta_h=7.25
[TRAIN] step=2,420/7,554 ce=1.92053 lr=2.388e-05 steps/s=0.197 eta_h=7.24
[TRAIN] step=2,430/7,554 ce=1.92055 lr=2.383e-05 steps/s=0.197 eta_h=7.22
[TRAIN] step=2,440/7,554 ce=1.92049 lr=2.379e-05 steps/s=0.197 eta_h=7.21
[TRAIN] step=2,450/7,554 ce=1.92050 lr=2.374e-05 steps/s=0.197 eta_h=7.19
[TRAIN] step=2,460/7,554 ce=1.92046 lr=2.369e-05 steps/s=0.197 eta_h=7.18
[TRAIN] step=2,470/7,554 ce=1.92036 lr=2.364e-05 steps/s=0.197 eta_h=7.16
[TRAIN] step=2,480/7,554 ce=1.92030 lr=2.360e-05 steps/s=0.197 eta_h=7.15
[TRAIN] step=2,490/7,554 ce=1.92022 lr=2.355e-05 steps/s=0.197 eta_h=7.13
[TRAIN] step=2,500/7,554 ce=1.92018 lr=2.350e-05 steps/s=0.197 eta_h=7.12
[VAL-mini] {"step": 2500, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.032710892813546444, "delta_bpc_from_baseline": -0.047191842845153875, "metrics": {"ce": 2.043482610157558, "ppl": 7.71743928484022, "bpc": 2.9481222278171435, "front_ce": 2.057039756072027, "middle_ce": 2.0227838768631567, "back_ce": 2.0506122550836774}}
[VAL-old] {"step": 2500, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0022136994770594054, "delta_bpc_from_baseline": 0.0031936932575722388, "metrics": {"ce": 1.7369439431599207, "ppl": 5.6799585953754805, "bpc": 2.5058804130989394, "front_ce": 1.7628012550136751, "middle_ce": 1.7320929548049493, "back_ce": 1.7159728110833312}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=2,500
[TRAIN] step=2,510/7,554 ce=1.92018 lr=2.345e-05 steps/s=0.197 eta_h=7.12
[TRAIN] step=2,520/7,554 ce=1.92018 lr=2.340e-05 steps/s=0.197 eta_h=7.11
[TRAIN] step=2,530/7,554 ce=1.92022 lr=2.335e-05 steps/s=0.197 eta_h=7.09
[TRAIN] step=2,540/7,554 ce=1.92023 lr=2.331e-05 steps/s=0.197 eta_h=7.08
[TRAIN] step=2,550/7,554 ce=1.92017 lr=2.326e-05 steps/s=0.197 eta_h=7.06
[TRAIN] step=2,560/7,554 ce=1.92013 lr=2.321e-05 steps/s=0.197 eta_h=7.05
[TRAIN] step=2,570/7,554 ce=1.92008 lr=2.316e-05 steps/s=0.197 eta_h=7.03
[TRAIN] step=2,580/7,554 ce=1.92005 lr=2.311e-05 steps/s=0.197 eta_h=7.02
[TRAIN] step=2,590/7,554 ce=1.91997 lr=2.306e-05 steps/s=0.197 eta_h=7.00
[TRAIN] step=2,600/7,554 ce=1.91996 lr=2.301e-05 steps/s=0.197 eta_h=6.99
[TRAIN] step=2,610/7,554 ce=1.91992 lr=2.296e-05 steps/s=0.197 eta_h=6.97
[TRAIN] step=2,620/7,554 ce=1.91991 lr=2.291e-05 steps/s=0.197 eta_h=6.96
[TRAIN] step=2,630/7,554 ce=1.91990 lr=2.286e-05 steps/s=0.197 eta_h=6.94
[TRAIN] step=2,640/7,554 ce=1.91990 lr=2.281e-05 steps/s=0.197 eta_h=6.93
[TRAIN] step=2,650/7,554 ce=1.91990 lr=2.276e-05 steps/s=0.197 eta_h=6.91
[TRAIN] step=2,660/7,554 ce=1.91990 lr=2.271e-05 steps/s=0.197 eta_h=6.90
[TRAIN] step=2,670/7,554 ce=1.91995 lr=2.266e-05 steps/s=0.197 eta_h=6.88
[TRAIN] step=2,680/7,554 ce=1.91994 lr=2.261e-05 steps/s=0.197 eta_h=6.87
[TRAIN] step=2,690/7,554 ce=1.91993 lr=2.256e-05 steps/s=0.197 eta_h=6.85
[TRAIN] step=2,700/7,554 ce=1.91987 lr=2.251e-05 steps/s=0.197 eta_h=6.84
[TRAIN] step=2,710/7,554 ce=1.91981 lr=2.246e-05 steps/s=0.197 eta_h=6.82
[TRAIN] step=2,720/7,554 ce=1.91975 lr=2.241e-05 steps/s=0.197 eta_h=6.81
[TRAIN] step=2,730/7,554 ce=1.91970 lr=2.236e-05 steps/s=0.197 eta_h=6.79
[TRAIN] step=2,740/7,554 ce=1.91968 lr=2.231e-05 steps/s=0.197 eta_h=6.78
[TRAIN] step=2,750/7,554 ce=1.91964 lr=2.226e-05 steps/s=0.197 eta_h=6.76
[VAL-mini] {"step": 2750, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.03557094505855041, "delta_bpc_from_baseline": -0.051318026035704456, "metrics": {"ce": 2.040622557912554, "ppl": 7.695398539154275, "bpc": 2.943996044626593, "front_ce": 2.0544634743950874, "middle_ce": 2.019295850590845, "back_ce": 2.048095779674109}}
[VAL-old] {"step": 2750, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0020812153816223145, "delta_bpc_from_baseline": 0.0030025591100883986, "metrics": {"ce": 1.7368114590644836, "ppl": 5.679206141044068, "bpc": 2.5056892789514555, "front_ce": 1.76274507608845, "middle_ce": 1.7318309100229337, "back_ce": 1.7158934679318432}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=2,750
[TRAIN] step=2,760/7,554 ce=1.91960 lr=2.220e-05 steps/s=0.197 eta_h=6.77
[TRAIN] step=2,770/7,554 ce=1.91961 lr=2.215e-05 steps/s=0.197 eta_h=6.75
[TRAIN] step=2,780/7,554 ce=1.91958 lr=2.210e-05 steps/s=0.197 eta_h=6.74
[TRAIN] step=2,790/7,554 ce=1.91957 lr=2.205e-05 steps/s=0.197 eta_h=6.72
[TRAIN] step=2,800/7,554 ce=1.91949 lr=2.200e-05 steps/s=0.197 eta_h=6.71
[TRAIN] step=2,810/7,554 ce=1.91950 lr=2.195e-05 steps/s=0.197 eta_h=6.69
[TRAIN] step=2,820/7,554 ce=1.91950 lr=2.190e-05 steps/s=0.197 eta_h=6.68
[TRAIN] step=2,830/7,554 ce=1.91942 lr=2.184e-05 steps/s=0.197 eta_h=6.66
[TRAIN] step=2,840/7,554 ce=1.91940 lr=2.179e-05 steps/s=0.197 eta_h=6.65
[TRAIN] step=2,850/7,554 ce=1.91936 lr=2.174e-05 steps/s=0.197 eta_h=6.63
[TRAIN] step=2,860/7,554 ce=1.91936 lr=2.169e-05 steps/s=0.197 eta_h=6.62
[TRAIN] step=2,870/7,554 ce=1.91934 lr=2.163e-05 steps/s=0.197 eta_h=6.60
[TRAIN] step=2,880/7,554 ce=1.91936 lr=2.158e-05 steps/s=0.197 eta_h=6.59
[TRAIN] step=2,890/7,554 ce=1.91935 lr=2.153e-05 steps/s=0.197 eta_h=6.57
[TRAIN] step=2,900/7,554 ce=1.91929 lr=2.148e-05 steps/s=0.197 eta_h=6.56
[TRAIN] step=2,910/7,554 ce=1.91932 lr=2.143e-05 steps/s=0.197 eta_h=6.55
[TRAIN] step=2,920/7,554 ce=1.91929 lr=2.137e-05 steps/s=0.197 eta_h=6.53
[TRAIN] step=2,930/7,554 ce=1.91928 lr=2.132e-05 steps/s=0.197 eta_h=6.52
[TRAIN] step=2,940/7,554 ce=1.91920 lr=2.127e-05 steps/s=0.197 eta_h=6.50
[TRAIN] step=2,950/7,554 ce=1.91916 lr=2.121e-05 steps/s=0.197 eta_h=6.49
[TRAIN] step=2,960/7,554 ce=1.91916 lr=2.116e-05 steps/s=0.197 eta_h=6.47
[TRAIN] step=2,970/7,554 ce=1.91918 lr=2.111e-05 steps/s=0.197 eta_h=6.46
[TRAIN] step=2,980/7,554 ce=1.91918 lr=2.105e-05 steps/s=0.197 eta_h=6.44
[TRAIN] step=2,990/7,554 ce=1.91918 lr=2.100e-05 steps/s=0.197 eta_h=6.43
[TRAIN] step=3,000/7,554 ce=1.91914 lr=2.095e-05 steps/s=0.197 eta_h=6.41
[VAL-mini] {"step": 3000, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.037514005388532556, "delta_bpc_from_baseline": -0.05412126953791763, "metrics": {"ce": 2.0386794975825717, "ppl": 7.68046043305001, "bpc": 2.9411928011243798, "front_ce": 2.0523329947262354, "middle_ce": 2.017252936435105, "back_ce": 2.0464394610861074}}
[VAL-old] {"step": 3000, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0018949764115470114, "delta_bpc_from_baseline": 0.0027338730715404935, "metrics": {"ce": 1.7366252200944083, "ppl": 5.678148550026902, "bpc": 2.5054205929129076, "front_ce": 1.762784392390419, "middle_ce": 1.7314490377403784, "back_ce": 1.7156773442807405}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=3,000
[TRAIN] step=3,010/7,554 ce=1.91911 lr=2.089e-05 steps/s=0.197 eta_h=6.41
[TRAIN] step=3,020/7,554 ce=1.91906 lr=2.084e-05 steps/s=0.197 eta_h=6.40
[TRAIN] step=3,030/7,554 ce=1.91906 lr=2.079e-05 steps/s=0.197 eta_h=6.38
[TRAIN] step=3,040/7,554 ce=1.91904 lr=2.073e-05 steps/s=0.197 eta_h=6.37
[TRAIN] step=3,050/7,554 ce=1.91899 lr=2.068e-05 steps/s=0.197 eta_h=6.35
[TRAIN] step=3,060/7,554 ce=1.91891 lr=2.063e-05 steps/s=0.197 eta_h=6.34
[TRAIN] step=3,070/7,554 ce=1.91885 lr=2.057e-05 steps/s=0.197 eta_h=6.33
[TRAIN] step=3,080/7,554 ce=1.91881 lr=2.052e-05 steps/s=0.197 eta_h=6.31
[TRAIN] step=3,090/7,554 ce=1.91872 lr=2.046e-05 steps/s=0.197 eta_h=6.30
[TRAIN] step=3,100/7,554 ce=1.91869 lr=2.041e-05 steps/s=0.197 eta_h=6.28
[TRAIN] step=3,110/7,554 ce=1.91867 lr=2.036e-05 steps/s=0.197 eta_h=6.27
[TRAIN] step=3,120/7,554 ce=1.91866 lr=2.030e-05 steps/s=0.197 eta_h=6.25
[TRAIN] step=3,130/7,554 ce=1.91866 lr=2.025e-05 steps/s=0.197 eta_h=6.24
[TRAIN] step=3,140/7,554 ce=1.91866 lr=2.019e-05 steps/s=0.197 eta_h=6.22
[TRAIN] step=3,150/7,554 ce=1.91870 lr=2.014e-05 steps/s=0.197 eta_h=6.21
[TRAIN] step=3,160/7,554 ce=1.91865 lr=2.008e-05 steps/s=0.197 eta_h=6.19
[TRAIN] step=3,170/7,554 ce=1.91865 lr=2.003e-05 steps/s=0.197 eta_h=6.18
[TRAIN] step=3,180/7,554 ce=1.91865 lr=1.998e-05 steps/s=0.197 eta_h=6.16
[TRAIN] step=3,190/7,554 ce=1.91865 lr=1.992e-05 steps/s=0.197 eta_h=6.15
[TRAIN] step=3,200/7,554 ce=1.91861 lr=1.987e-05 steps/s=0.197 eta_h=6.13
[TRAIN] step=3,210/7,554 ce=1.91862 lr=1.981e-05 steps/s=0.197 eta_h=6.12
[TRAIN] step=3,220/7,554 ce=1.91859 lr=1.976e-05 steps/s=0.197 eta_h=6.11
[TRAIN] step=3,230/7,554 ce=1.91857 lr=1.970e-05 steps/s=0.197 eta_h=6.09
[TRAIN] step=3,240/7,554 ce=1.91853 lr=1.965e-05 steps/s=0.197 eta_h=6.08
[TRAIN] step=3,250/7,554 ce=1.91846 lr=1.959e-05 steps/s=0.197 eta_h=6.06
[VAL-mini] {"step": 3250, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.040069852556501306, "delta_bpc_from_baseline": -0.0578085775724162, "metrics": {"ce": 2.036123650414603, "ppl": 7.660855414391455, "bpc": 2.937505493089881, "front_ce": 2.0500044575088987, "middle_ce": 2.014656641974521, "back_ce": 2.0436970637394833}}
[VAL-old] {"step": 3250, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0019353287560599508, "delta_bpc_from_baseline": 0.002792089198857539, "metrics": {"ce": 1.7366655724389213, "ppl": 5.678377681256349, "bpc": 2.5054788090402247, "front_ce": 1.7627469738524164, "middle_ce": 1.7316765202150073, "back_ce": 1.7156083735335232}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=3,250
[TRAIN] step=3,260/7,554 ce=1.91843 lr=1.954e-05 steps/s=0.197 eta_h=6.06
[TRAIN] step=3,270/7,554 ce=1.91838 lr=1.948e-05 steps/s=0.197 eta_h=6.05
[TRAIN] step=3,280/7,554 ce=1.91834 lr=1.943e-05 steps/s=0.197 eta_h=6.03
[TRAIN] step=3,290/7,554 ce=1.91831 lr=1.937e-05 steps/s=0.197 eta_h=6.02
[TRAIN] step=3,300/7,554 ce=1.91830 lr=1.932e-05 steps/s=0.197 eta_h=6.00
[TRAIN] step=3,310/7,554 ce=1.91824 lr=1.926e-05 steps/s=0.197 eta_h=5.99
[TRAIN] step=3,320/7,554 ce=1.91823 lr=1.921e-05 steps/s=0.197 eta_h=5.97
[TRAIN] step=3,330/7,554 ce=1.91818 lr=1.915e-05 steps/s=0.197 eta_h=5.96
[TRAIN] step=3,340/7,554 ce=1.91814 lr=1.909e-05 steps/s=0.197 eta_h=5.94
[TRAIN] step=3,350/7,554 ce=1.91810 lr=1.904e-05 steps/s=0.197 eta_h=5.93
[TRAIN] step=3,360/7,554 ce=1.91812 lr=1.898e-05 steps/s=0.197 eta_h=5.91
[TRAIN] step=3,370/7,554 ce=1.91809 lr=1.893e-05 steps/s=0.197 eta_h=5.90
[TRAIN] step=3,380/7,554 ce=1.91815 lr=1.887e-05 steps/s=0.197 eta_h=5.88
[TRAIN] step=3,390/7,554 ce=1.91809 lr=1.882e-05 steps/s=0.197 eta_h=5.87
[TRAIN] step=3,400/7,554 ce=1.91806 lr=1.876e-05 steps/s=0.197 eta_h=5.86
[TRAIN] step=3,410/7,554 ce=1.91802 lr=1.871e-05 steps/s=0.197 eta_h=5.84
[TRAIN] step=3,420/7,554 ce=1.91796 lr=1.865e-05 steps/s=0.197 eta_h=5.83
[TRAIN] step=3,430/7,554 ce=1.91789 lr=1.859e-05 steps/s=0.197 eta_h=5.81
[TRAIN] step=3,440/7,554 ce=1.91786 lr=1.854e-05 steps/s=0.197 eta_h=5.80
[TRAIN] step=3,450/7,554 ce=1.91791 lr=1.848e-05 steps/s=0.197 eta_h=5.78
[TRAIN] step=3,460/7,554 ce=1.91790 lr=1.843e-05 steps/s=0.197 eta_h=5.77
[TRAIN] step=3,470/7,554 ce=1.91782 lr=1.837e-05 steps/s=0.197 eta_h=5.75
[TRAIN] step=3,480/7,554 ce=1.91779 lr=1.831e-05 steps/s=0.197 eta_h=5.74
[TRAIN] step=3,490/7,554 ce=1.91779 lr=1.826e-05 steps/s=0.197 eta_h=5.72
[TRAIN] step=3,500/7,554 ce=1.91776 lr=1.820e-05 steps/s=0.197 eta_h=5.71
[VAL-mini] {"step": 3500, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.040919474193028105, "delta_bpc_from_baseline": -0.05903432249406526, "metrics": {"ce": 2.035274028778076, "ppl": 7.654349350114945, "bpc": 2.936279748168232, "front_ce": 2.049247319973893, "middle_ce": 2.013982673785595, "back_ce": 2.0425797784607544}}
[VAL-old] {"step": 3500, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0018730333873204774, "delta_bpc_from_baseline": 0.0027022159793066436, "metrics": {"ce": 1.7366032770701818, "ppl": 5.6780239556427015, "bpc": 2.505388935820674, "front_ce": 1.7625268396221014, "middle_ce": 1.7315950952782304, "back_ce": 1.715722878242416}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=3,500
[TRAIN] step=3,510/7,554 ce=1.91775 lr=1.815e-05 steps/s=0.197 eta_h=5.71
[TRAIN] step=3,520/7,554 ce=1.91775 lr=1.809e-05 steps/s=0.197 eta_h=5.69
[TRAIN] step=3,530/7,554 ce=1.91776 lr=1.803e-05 steps/s=0.197 eta_h=5.68
[TRAIN] step=3,540/7,554 ce=1.91775 lr=1.798e-05 steps/s=0.197 eta_h=5.66
[TRAIN] step=3,550/7,554 ce=1.91774 lr=1.792e-05 steps/s=0.197 eta_h=5.65
[TRAIN] step=3,560/7,554 ce=1.91773 lr=1.787e-05 steps/s=0.197 eta_h=5.63
[TRAIN] step=3,570/7,554 ce=1.91770 lr=1.781e-05 steps/s=0.197 eta_h=5.62
[TRAIN] step=3,580/7,554 ce=1.91768 lr=1.775e-05 steps/s=0.197 eta_h=5.61
[TRAIN] step=3,590/7,554 ce=1.91769 lr=1.770e-05 steps/s=0.197 eta_h=5.59
[TRAIN] step=3,600/7,554 ce=1.91769 lr=1.764e-05 steps/s=0.197 eta_h=5.58
[TRAIN] step=3,610/7,554 ce=1.91768 lr=1.758e-05 steps/s=0.197 eta_h=5.56
[TRAIN] step=3,620/7,554 ce=1.91769 lr=1.753e-05 steps/s=0.197 eta_h=5.55
[TRAIN] step=3,630/7,554 ce=1.91762 lr=1.747e-05 steps/s=0.197 eta_h=5.53
[TRAIN] step=3,640/7,554 ce=1.91760 lr=1.741e-05 steps/s=0.197 eta_h=5.52
[TRAIN] step=3,650/7,554 ce=1.91756 lr=1.736e-05 steps/s=0.197 eta_h=5.50
[TRAIN] step=3,660/7,554 ce=1.91755 lr=1.730e-05 steps/s=0.197 eta_h=5.49
[TRAIN] step=3,670/7,554 ce=1.91754 lr=1.725e-05 steps/s=0.197 eta_h=5.47
[TRAIN] step=3,680/7,554 ce=1.91753 lr=1.719e-05 steps/s=0.197 eta_h=5.46
[TRAIN] step=3,690/7,554 ce=1.91754 lr=1.713e-05 steps/s=0.197 eta_h=5.45
[TRAIN] step=3,700/7,554 ce=1.91750 lr=1.708e-05 steps/s=0.197 eta_h=5.43
[TRAIN] step=3,710/7,554 ce=1.91746 lr=1.702e-05 steps/s=0.197 eta_h=5.42
[TRAIN] step=3,720/7,554 ce=1.91747 lr=1.696e-05 steps/s=0.197 eta_h=5.40
[TRAIN] step=3,730/7,554 ce=1.91741 lr=1.691e-05 steps/s=0.197 eta_h=5.39
[TRAIN] step=3,740/7,554 ce=1.91737 lr=1.685e-05 steps/s=0.197 eta_h=5.37
[TRAIN] step=3,750/7,554 ce=1.91733 lr=1.679e-05 steps/s=0.197 eta_h=5.36
[VAL-mini] {"step": 3750, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.0422513825552806, "delta_bpc_from_baseline": -0.060955860083205415, "metrics": {"ce": 2.0339421204158237, "ppl": 7.644161244525564, "bpc": 2.934358210579092, "front_ce": 2.0480964187800983, "middle_ce": 2.012568385956475, "back_ce": 2.041149585940766}}
[VAL-old] {"step": 3750, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.001696126801627118, "delta_bpc_from_baseline": 0.0024469937254263385, "metrics": {"ce": 1.7364263704844884, "ppl": 5.677019564655533, "bpc": 2.5051337135667935, "front_ce": 1.7624876958441296, "middle_ce": 1.7313495489021442, "back_ce": 1.7154769068178923}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=3,750
[TRAIN] step=3,760/7,554 ce=1.91733 lr=1.674e-05 steps/s=0.197 eta_h=5.35
[TRAIN] step=3,770/7,554 ce=1.91730 lr=1.668e-05 steps/s=0.197 eta_h=5.34
[SAVE-milestone] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_50pct.pt step=3,777
[TRAIN] step=3,780/7,554 ce=1.91729 lr=1.662e-05 steps/s=0.197 eta_h=5.32
[TRAIN] step=3,790/7,554 ce=1.91726 lr=1.657e-05 steps/s=0.197 eta_h=5.31
[TRAIN] step=3,800/7,554 ce=1.91724 lr=1.651e-05 steps/s=0.197 eta_h=5.30
[TRAIN] step=3,810/7,554 ce=1.91722 lr=1.645e-05 steps/s=0.197 eta_h=5.28
[TRAIN] step=3,820/7,554 ce=1.91720 lr=1.640e-05 steps/s=0.197 eta_h=5.27
[TRAIN] step=3,830/7,554 ce=1.91711 lr=1.634e-05 steps/s=0.197 eta_h=5.25
[TRAIN] step=3,840/7,554 ce=1.91709 lr=1.629e-05 steps/s=0.197 eta_h=5.24
[TRAIN] step=3,850/7,554 ce=1.91705 lr=1.623e-05 steps/s=0.197 eta_h=5.22
[TRAIN] step=3,860/7,554 ce=1.91700 lr=1.617e-05 steps/s=0.197 eta_h=5.21
[TRAIN] step=3,870/7,554 ce=1.91697 lr=1.612e-05 steps/s=0.197 eta_h=5.19
[TRAIN] step=3,880/7,554 ce=1.91696 lr=1.606e-05 steps/s=0.197 eta_h=5.18
[TRAIN] step=3,890/7,554 ce=1.91695 lr=1.600e-05 steps/s=0.197 eta_h=5.17
[TRAIN] step=3,900/7,554 ce=1.91691 lr=1.595e-05 steps/s=0.197 eta_h=5.15
[TRAIN] step=3,910/7,554 ce=1.91689 lr=1.589e-05 steps/s=0.197 eta_h=5.14
[TRAIN] step=3,920/7,554 ce=1.91693 lr=1.583e-05 steps/s=0.197 eta_h=5.12
[TRAIN] step=3,930/7,554 ce=1.91692 lr=1.578e-05 steps/s=0.197 eta_h=5.11
[TRAIN] step=3,940/7,554 ce=1.91686 lr=1.572e-05 steps/s=0.197 eta_h=5.09
[TRAIN] step=3,950/7,554 ce=1.91686 lr=1.566e-05 steps/s=0.197 eta_h=5.08
[TRAIN] step=3,960/7,554 ce=1.91681 lr=1.561e-05 steps/s=0.197 eta_h=5.06
[TRAIN] step=3,970/7,554 ce=1.91678 lr=1.555e-05 steps/s=0.197 eta_h=5.05
[TRAIN] step=3,980/7,554 ce=1.91677 lr=1.549e-05 steps/s=0.197 eta_h=5.04
[TRAIN] step=3,990/7,554 ce=1.91677 lr=1.544e-05 steps/s=0.197 eta_h=5.02
[TRAIN] step=4,000/7,554 ce=1.91669 lr=1.538e-05 steps/s=0.197 eta_h=5.01
[VAL-mini] {"step": 4000, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.04353960922786193, "delta_bpc_from_baseline": -0.06281437831527947, "metrics": {"ce": 2.0326538937432423, "ppl": 7.634320172247713, "bpc": 2.932499692347018, "front_ce": 2.046683229992737, "middle_ce": 2.011400436835872, "back_ce": 2.0398658828990515}}
[VAL-old] {"step": 4000, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0021513785634721394, "delta_bpc_from_baseline": 0.0031037831845961428, "metrics": {"ce": 1.7368816222463335, "ppl": 5.679604626196634, "bpc": 2.5057905030259633, "front_ce": 1.7628976192506314, "middle_ce": 1.7319363669135064, "back_ce": 1.7158462052361223}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=4,000
[TRAIN] step=4,010/7,554 ce=1.91670 lr=1.533e-05 steps/s=0.197 eta_h=5.00
[TRAIN] step=4,020/7,554 ce=1.91667 lr=1.527e-05 steps/s=0.197 eta_h=4.99
[TRAIN] step=4,030/7,554 ce=1.91664 lr=1.521e-05 steps/s=0.197 eta_h=4.97
[TRAIN] step=4,040/7,554 ce=1.91659 lr=1.516e-05 steps/s=0.197 eta_h=4.96
[TRAIN] step=4,050/7,554 ce=1.91659 lr=1.510e-05 steps/s=0.197 eta_h=4.94
[TRAIN] step=4,060/7,554 ce=1.91656 lr=1.504e-05 steps/s=0.197 eta_h=4.93
[TRAIN] step=4,070/7,554 ce=1.91655 lr=1.499e-05 steps/s=0.197 eta_h=4.91
[TRAIN] step=4,080/7,554 ce=1.91651 lr=1.493e-05 steps/s=0.197 eta_h=4.90
[TRAIN] step=4,090/7,554 ce=1.91647 lr=1.488e-05 steps/s=0.197 eta_h=4.89
[TRAIN] step=4,100/7,554 ce=1.91645 lr=1.482e-05 steps/s=0.197 eta_h=4.87
[TRAIN] step=4,110/7,554 ce=1.91644 lr=1.476e-05 steps/s=0.197 eta_h=4.86
[TRAIN] step=4,120/7,554 ce=1.91640 lr=1.471e-05 steps/s=0.197 eta_h=4.84
[TRAIN] step=4,130/7,554 ce=1.91643 lr=1.465e-05 steps/s=0.197 eta_h=4.83
[TRAIN] step=4,140/7,554 ce=1.91643 lr=1.460e-05 steps/s=0.197 eta_h=4.81
[TRAIN] step=4,150/7,554 ce=1.91639 lr=1.454e-05 steps/s=0.197 eta_h=4.80
[TRAIN] step=4,160/7,554 ce=1.91637 lr=1.448e-05 steps/s=0.197 eta_h=4.78
[TRAIN] step=4,170/7,554 ce=1.91632 lr=1.443e-05 steps/s=0.197 eta_h=4.77
[TRAIN] step=4,180/7,554 ce=1.91632 lr=1.437e-05 steps/s=0.197 eta_h=4.76
[TRAIN] step=4,190/7,554 ce=1.91633 lr=1.432e-05 steps/s=0.197 eta_h=4.74
[TRAIN] step=4,200/7,554 ce=1.91629 lr=1.426e-05 steps/s=0.197 eta_h=4.73
[TRAIN] step=4,210/7,554 ce=1.91629 lr=1.421e-05 steps/s=0.197 eta_h=4.71
[TRAIN] step=4,220/7,554 ce=1.91629 lr=1.415e-05 steps/s=0.197 eta_h=4.70
[TRAIN] step=4,230/7,554 ce=1.91626 lr=1.409e-05 steps/s=0.197 eta_h=4.68
[TRAIN] step=4,240/7,554 ce=1.91626 lr=1.404e-05 steps/s=0.197 eta_h=4.67
[TRAIN] step=4,250/7,554 ce=1.91626 lr=1.398e-05 steps/s=0.197 eta_h=4.65
[VAL-mini] {"step": 4250, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.045921598161970056, "delta_bpc_from_baseline": -0.06625086193796959, "metrics": {"ce": 2.030271904809134, "ppl": 7.616156946966776, "bpc": 2.929063208724328, "front_ce": 2.0443635873459094, "middle_ce": 2.008917241439947, "back_ce": 2.03752268915591}}
[VAL-old] {"step": 4250, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.001493905271802598, "delta_bpc_from_baseline": 0.0021552497271875026, "metrics": {"ce": 1.736224148954664, "ppl": 5.675871665143234, "bpc": 2.5048419695685546, "front_ce": 1.7621134465663277, "middle_ce": 1.731319510557344, "back_ce": 1.715274574764596}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=4,250
[TRAIN] step=4,260/7,554 ce=1.91624 lr=1.393e-05 steps/s=0.197 eta_h=4.65
[TRAIN] step=4,270/7,554 ce=1.91616 lr=1.387e-05 steps/s=0.197 eta_h=4.63
[TRAIN] step=4,280/7,554 ce=1.91618 lr=1.382e-05 steps/s=0.197 eta_h=4.62
[TRAIN] step=4,290/7,554 ce=1.91618 lr=1.376e-05 steps/s=0.197 eta_h=4.60
[TRAIN] step=4,300/7,554 ce=1.91611 lr=1.371e-05 steps/s=0.197 eta_h=4.59
[TRAIN] step=4,310/7,554 ce=1.91608 lr=1.365e-05 steps/s=0.197 eta_h=4.58
[TRAIN] step=4,320/7,554 ce=1.91607 lr=1.360e-05 steps/s=0.197 eta_h=4.56
[TRAIN] step=4,330/7,554 ce=1.91606 lr=1.354e-05 steps/s=0.197 eta_h=4.55
[TRAIN] step=4,340/7,554 ce=1.91602 lr=1.348e-05 steps/s=0.197 eta_h=4.53
[TRAIN] step=4,350/7,554 ce=1.91601 lr=1.343e-05 steps/s=0.197 eta_h=4.52
[TRAIN] step=4,360/7,554 ce=1.91602 lr=1.337e-05 steps/s=0.197 eta_h=4.50
[TRAIN] step=4,370/7,554 ce=1.91602 lr=1.332e-05 steps/s=0.197 eta_h=4.49
[TRAIN] step=4,380/7,554 ce=1.91602 lr=1.327e-05 steps/s=0.197 eta_h=4.47
[TRAIN] step=4,390/7,554 ce=1.91600 lr=1.321e-05 steps/s=0.197 eta_h=4.46
[TRAIN] step=4,400/7,554 ce=1.91598 lr=1.316e-05 steps/s=0.197 eta_h=4.45
[TRAIN] step=4,410/7,554 ce=1.91600 lr=1.310e-05 steps/s=0.197 eta_h=4.43
[TRAIN] step=4,420/7,554 ce=1.91595 lr=1.305e-05 steps/s=0.197 eta_h=4.42
[TRAIN] step=4,430/7,554 ce=1.91595 lr=1.299e-05 steps/s=0.197 eta_h=4.40
[TRAIN] step=4,440/7,554 ce=1.91595 lr=1.294e-05 steps/s=0.197 eta_h=4.39
[TRAIN] step=4,450/7,554 ce=1.91594 lr=1.288e-05 steps/s=0.197 eta_h=4.37
[TRAIN] step=4,460/7,554 ce=1.91593 lr=1.283e-05 steps/s=0.197 eta_h=4.36
[TRAIN] step=4,470/7,554 ce=1.91589 lr=1.277e-05 steps/s=0.197 eta_h=4.35
[TRAIN] step=4,480/7,554 ce=1.91589 lr=1.272e-05 steps/s=0.197 eta_h=4.33
[TRAIN] step=4,490/7,554 ce=1.91588 lr=1.267e-05 steps/s=0.197 eta_h=4.32
[TRAIN] step=4,500/7,554 ce=1.91587 lr=1.261e-05 steps/s=0.197 eta_h=4.30
[VAL-mini] {"step": 4500, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.04664015769958496, "delta_bpc_from_baseline": -0.06728752421947037, "metrics": {"ce": 2.0295533452715193, "ppl": 7.610686250498513, "bpc": 2.928026546442827, "front_ce": 2.043577235747422, "middle_ce": 2.00823159273745, "back_ce": 2.0368391566451973}}
[VAL-old] {"step": 4500, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0016669460705347472, "delta_bpc_from_baseline": 0.002404894829389992, "metrics": {"ce": 1.736397189753396, "ppl": 5.676853907491221, "bpc": 2.505091614670757, "front_ce": 1.7622648842969733, "middle_ce": 1.731330992987807, "back_ce": 1.7156305472587663}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=4,500
[TRAIN] step=4,510/7,554 ce=1.91586 lr=1.256e-05 steps/s=0.197 eta_h=4.29
[TRAIN] step=4,520/7,554 ce=1.91581 lr=1.250e-05 steps/s=0.197 eta_h=4.28
[TRAIN] step=4,530/7,554 ce=1.91581 lr=1.245e-05 steps/s=0.197 eta_h=4.27
[TRAIN] step=4,540/7,554 ce=1.91577 lr=1.239e-05 steps/s=0.197 eta_h=4.25
[TRAIN] step=4,550/7,554 ce=1.91576 lr=1.234e-05 steps/s=0.197 eta_h=4.24
[TRAIN] step=4,560/7,554 ce=1.91575 lr=1.229e-05 steps/s=0.197 eta_h=4.22
[TRAIN] step=4,570/7,554 ce=1.91573 lr=1.223e-05 steps/s=0.197 eta_h=4.21
[TRAIN] step=4,580/7,554 ce=1.91574 lr=1.218e-05 steps/s=0.197 eta_h=4.19
[TRAIN] step=4,590/7,554 ce=1.91574 lr=1.213e-05 steps/s=0.197 eta_h=4.18
[TRAIN] step=4,600/7,554 ce=1.91572 lr=1.207e-05 steps/s=0.197 eta_h=4.17
[TRAIN] step=4,610/7,554 ce=1.91570 lr=1.202e-05 steps/s=0.197 eta_h=4.15
[TRAIN] step=4,620/7,554 ce=1.91567 lr=1.197e-05 steps/s=0.197 eta_h=4.14
[TRAIN] step=4,630/7,554 ce=1.91566 lr=1.191e-05 steps/s=0.197 eta_h=4.12
[TRAIN] step=4,640/7,554 ce=1.91569 lr=1.186e-05 steps/s=0.197 eta_h=4.11
[TRAIN] step=4,650/7,554 ce=1.91567 lr=1.181e-05 steps/s=0.197 eta_h=4.09
[TRAIN] step=4,660/7,554 ce=1.91567 lr=1.175e-05 steps/s=0.197 eta_h=4.08
[TRAIN] step=4,670/7,554 ce=1.91564 lr=1.170e-05 steps/s=0.197 eta_h=4.06
[TRAIN] step=4,680/7,554 ce=1.91564 lr=1.165e-05 steps/s=0.197 eta_h=4.05
[TRAIN] step=4,690/7,554 ce=1.91562 lr=1.160e-05 steps/s=0.197 eta_h=4.04
[TRAIN] step=4,700/7,554 ce=1.91559 lr=1.154e-05 steps/s=0.197 eta_h=4.02
[TRAIN] step=4,710/7,554 ce=1.91562 lr=1.149e-05 steps/s=0.197 eta_h=4.01
[TRAIN] step=4,720/7,554 ce=1.91562 lr=1.144e-05 steps/s=0.197 eta_h=3.99
[TRAIN] step=4,730/7,554 ce=1.91559 lr=1.139e-05 steps/s=0.197 eta_h=3.98
[TRAIN] step=4,740/7,554 ce=1.91559 lr=1.133e-05 steps/s=0.197 eta_h=3.96
[TRAIN] step=4,750/7,554 ce=1.91557 lr=1.128e-05 steps/s=0.197 eta_h=3.95
[VAL-mini] {"step": 4750, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.0478343452726091, "delta_bpc_from_baseline": -0.06901037270896326, "metrics": {"ce": 2.028359157698495, "ppl": 7.601603088135237, "bpc": 2.926303697953334, "front_ce": 2.042322871273686, "middle_ce": 2.007152282612607, "back_ce": 2.0355902579317124}}
[VAL-old] {"step": 4750, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.001513923917497939, "delta_bpc_from_baseline": 0.0021841305280574375, "metrics": {"ce": 1.7362441676003593, "ppl": 5.6759852895444105, "bpc": 2.5048708503694246, "front_ce": 1.76227933797405, "middle_ce": 1.73116686515872, "back_ce": 1.715321410061125}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=4,750
[TRAIN] step=4,760/7,554 ce=1.91558 lr=1.123e-05 steps/s=0.197 eta_h=3.94
[TRAIN] step=4,770/7,554 ce=1.91558 lr=1.118e-05 steps/s=0.197 eta_h=3.93
[TRAIN] step=4,780/7,554 ce=1.91557 lr=1.113e-05 steps/s=0.197 eta_h=3.91
[TRAIN] step=4,790/7,554 ce=1.91557 lr=1.107e-05 steps/s=0.197 eta_h=3.90
[TRAIN] step=4,800/7,554 ce=1.91554 lr=1.102e-05 steps/s=0.197 eta_h=3.88
[TRAIN] step=4,810/7,554 ce=1.91557 lr=1.097e-05 steps/s=0.197 eta_h=3.87
[TRAIN] step=4,820/7,554 ce=1.91555 lr=1.092e-05 steps/s=0.197 eta_h=3.86
[TRAIN] step=4,830/7,554 ce=1.91555 lr=1.087e-05 steps/s=0.197 eta_h=3.84
[TRAIN] step=4,840/7,554 ce=1.91550 lr=1.082e-05 steps/s=0.197 eta_h=3.83
[TRAIN] step=4,850/7,554 ce=1.91546 lr=1.077e-05 steps/s=0.197 eta_h=3.81
[TRAIN] step=4,860/7,554 ce=1.91544 lr=1.071e-05 steps/s=0.197 eta_h=3.80
[TRAIN] step=4,870/7,554 ce=1.91542 lr=1.066e-05 steps/s=0.197 eta_h=3.78
[TRAIN] step=4,880/7,554 ce=1.91542 lr=1.061e-05 steps/s=0.197 eta_h=3.77
[TRAIN] step=4,890/7,554 ce=1.91540 lr=1.056e-05 steps/s=0.197 eta_h=3.76
[TRAIN] step=4,900/7,554 ce=1.91538 lr=1.051e-05 steps/s=0.197 eta_h=3.74
[TRAIN] step=4,910/7,554 ce=1.91538 lr=1.046e-05 steps/s=0.197 eta_h=3.73
[TRAIN] step=4,920/7,554 ce=1.91540 lr=1.041e-05 steps/s=0.197 eta_h=3.71
[TRAIN] step=4,930/7,554 ce=1.91541 lr=1.036e-05 steps/s=0.197 eta_h=3.70
[TRAIN] step=4,940/7,554 ce=1.91538 lr=1.031e-05 steps/s=0.197 eta_h=3.68
[TRAIN] step=4,950/7,554 ce=1.91536 lr=1.026e-05 steps/s=0.197 eta_h=3.67
[TRAIN] step=4,960/7,554 ce=1.91531 lr=1.021e-05 steps/s=0.197 eta_h=3.66
[TRAIN] step=4,970/7,554 ce=1.91528 lr=1.016e-05 steps/s=0.197 eta_h=3.64
[TRAIN] step=4,980/7,554 ce=1.91524 lr=1.011e-05 steps/s=0.197 eta_h=3.63
[TRAIN] step=4,990/7,554 ce=1.91522 lr=1.006e-05 steps/s=0.197 eta_h=3.61
[TRAIN] step=5,000/7,554 ce=1.91521 lr=1.001e-05 steps/s=0.197 eta_h=3.60
[VAL-mini] {"step": 5000, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.04858968939100006, "delta_bpc_from_baseline": -0.07010010392273047, "metrics": {"ce": 2.027603813580104, "ppl": 7.595863429933698, "bpc": 2.925213966739567, "front_ce": 2.0416395995684806, "middle_ce": 2.006406135495184, "back_ce": 2.0347536016866115}}
[VAL-old] {"step": 5000, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0015886511121476765, "delta_bpc_from_baseline": 0.00229193908119818, "metrics": {"ce": 1.736318894795009, "ppl": 5.676409455850153, "bpc": 2.5049786589225653, "front_ce": 1.7622845839815124, "middle_ce": 1.7312377086236848, "back_ce": 1.7154692901815458}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=5,000
[TRAIN] step=5,010/7,554 ce=1.91518 lr=9.960e-06 steps/s=0.197 eta_h=3.59
[TRAIN] step=5,020/7,554 ce=1.91515 lr=9.911e-06 steps/s=0.197 eta_h=3.57
[TRAIN] step=5,030/7,554 ce=1.91513 lr=9.861e-06 steps/s=0.197 eta_h=3.56
[TRAIN] step=5,040/7,554 ce=1.91513 lr=9.812e-06 steps/s=0.197 eta_h=3.55
[TRAIN] step=5,050/7,554 ce=1.91508 lr=9.763e-06 steps/s=0.197 eta_h=3.53
[TRAIN] step=5,060/7,554 ce=1.91506 lr=9.714e-06 steps/s=0.197 eta_h=3.52
[TRAIN] step=5,070/7,554 ce=1.91507 lr=9.665e-06 steps/s=0.197 eta_h=3.50
[TRAIN] step=5,080/7,554 ce=1.91506 lr=9.617e-06 steps/s=0.197 eta_h=3.49
[TRAIN] step=5,090/7,554 ce=1.91505 lr=9.568e-06 steps/s=0.197 eta_h=3.47
[TRAIN] step=5,100/7,554 ce=1.91506 lr=9.520e-06 steps/s=0.197 eta_h=3.46
[TRAIN] step=5,110/7,554 ce=1.91508 lr=9.471e-06 steps/s=0.197 eta_h=3.45
[TRAIN] step=5,120/7,554 ce=1.91506 lr=9.423e-06 steps/s=0.197 eta_h=3.43
[TRAIN] step=5,130/7,554 ce=1.91505 lr=9.375e-06 steps/s=0.197 eta_h=3.42
[TRAIN] step=5,140/7,554 ce=1.91503 lr=9.327e-06 steps/s=0.197 eta_h=3.40
[TRAIN] step=5,150/7,554 ce=1.91502 lr=9.279e-06 steps/s=0.197 eta_h=3.39
[TRAIN] step=5,160/7,554 ce=1.91499 lr=9.232e-06 steps/s=0.197 eta_h=3.37
[TRAIN] step=5,170/7,554 ce=1.91498 lr=9.184e-06 steps/s=0.197 eta_h=3.36
[TRAIN] step=5,180/7,554 ce=1.91498 lr=9.137e-06 steps/s=0.197 eta_h=3.35
[TRAIN] step=5,190/7,554 ce=1.91494 lr=9.089e-06 steps/s=0.197 eta_h=3.33
[TRAIN] step=5,200/7,554 ce=1.91496 lr=9.042e-06 steps/s=0.197 eta_h=3.32
[TRAIN] step=5,210/7,554 ce=1.91494 lr=8.995e-06 steps/s=0.197 eta_h=3.30
[TRAIN] step=5,220/7,554 ce=1.91495 lr=8.948e-06 steps/s=0.197 eta_h=3.29
[TRAIN] step=5,230/7,554 ce=1.91494 lr=8.901e-06 steps/s=0.197 eta_h=3.27
[TRAIN] step=5,240/7,554 ce=1.91491 lr=8.855e-06 steps/s=0.197 eta_h=3.26
[TRAIN] step=5,250/7,554 ce=1.91490 lr=8.808e-06 steps/s=0.197 eta_h=3.25
[VAL-mini] {"step": 5250, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.050024662699018396, "delta_bpc_from_baseline": -0.07217033279801699, "metrics": {"ce": 2.026168840272086, "ppl": 7.5849713854259875, "bpc": 2.9231437378642804, "front_ce": 2.03987073019721, "middle_ce": 2.004986965875929, "back_ce": 2.033636316407883}}
[VAL-old] {"step": 5250, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0013427393777030172, "delta_bpc_from_baseline": 0.0019371634414184769, "metrics": {"ce": 1.7360729830605643, "ppl": 5.6750137317749445, "bpc": 2.5046238832827856, "front_ce": 1.762086941768576, "middle_ce": 1.7309753187936754, "back_ce": 1.7151916019095226}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=5,250
[TRAIN] step=5,260/7,554 ce=1.91493 lr=8.762e-06 steps/s=0.197 eta_h=3.24
[TRAIN] step=5,270/7,554 ce=1.91492 lr=8.716e-06 steps/s=0.197 eta_h=3.22
[TRAIN] step=5,280/7,554 ce=1.91492 lr=8.670e-06 steps/s=0.197 eta_h=3.21
[TRAIN] step=5,290/7,554 ce=1.91490 lr=8.624e-06 steps/s=0.197 eta_h=3.19
[TRAIN] step=5,300/7,554 ce=1.91489 lr=8.578e-06 steps/s=0.197 eta_h=3.18
[TRAIN] step=5,310/7,554 ce=1.91488 lr=8.532e-06 steps/s=0.197 eta_h=3.16
[TRAIN] step=5,320/7,554 ce=1.91488 lr=8.486e-06 steps/s=0.197 eta_h=3.15
[TRAIN] step=5,330/7,554 ce=1.91487 lr=8.441e-06 steps/s=0.197 eta_h=3.14
[TRAIN] step=5,340/7,554 ce=1.91486 lr=8.396e-06 steps/s=0.197 eta_h=3.12
[TRAIN] step=5,350/7,554 ce=1.91484 lr=8.351e-06 steps/s=0.197 eta_h=3.11
[TRAIN] step=5,360/7,554 ce=1.91482 lr=8.306e-06 steps/s=0.197 eta_h=3.09
[TRAIN] step=5,370/7,554 ce=1.91479 lr=8.261e-06 steps/s=0.197 eta_h=3.08
[TRAIN] step=5,380/7,554 ce=1.91480 lr=8.216e-06 steps/s=0.197 eta_h=3.07
[TRAIN] step=5,390/7,554 ce=1.91482 lr=8.172e-06 steps/s=0.197 eta_h=3.05
[TRAIN] step=5,400/7,554 ce=1.91477 lr=8.127e-06 steps/s=0.197 eta_h=3.04
[TRAIN] step=5,410/7,554 ce=1.91473 lr=8.083e-06 steps/s=0.197 eta_h=3.02
[TRAIN] step=5,420/7,554 ce=1.91473 lr=8.039e-06 steps/s=0.197 eta_h=3.01
[TRAIN] step=5,430/7,554 ce=1.91471 lr=7.995e-06 steps/s=0.197 eta_h=2.99
[TRAIN] step=5,440/7,554 ce=1.91470 lr=7.951e-06 steps/s=0.197 eta_h=2.98
[TRAIN] step=5,450/7,554 ce=1.91471 lr=7.907e-06 steps/s=0.197 eta_h=2.97
[TRAIN] step=5,460/7,554 ce=1.91470 lr=7.864e-06 steps/s=0.197 eta_h=2.95
[TRAIN] step=5,470/7,554 ce=1.91469 lr=7.820e-06 steps/s=0.197 eta_h=2.94
[TRAIN] step=5,480/7,554 ce=1.91469 lr=7.777e-06 steps/s=0.197 eta_h=2.92
[TRAIN] step=5,490/7,554 ce=1.91471 lr=7.734e-06 steps/s=0.197 eta_h=2.91
[TRAIN] step=5,500/7,554 ce=1.91470 lr=7.691e-06 steps/s=0.197 eta_h=2.89
[VAL-mini] {"step": 5500, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.05059776987348297, "delta_bpc_from_baseline": -0.07299715167651488, "metrics": {"ce": 2.0255957330976213, "ppl": 7.580625629317841, "bpc": 2.9223169189857825, "front_ce": 2.039372583130496, "middle_ce": 2.0045566271297894, "back_ce": 2.032845640660927}}
[VAL-old] {"step": 5500, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.001517048903874052, "delta_bpc_from_baseline": 0.002188638930405329, "metrics": {"ce": 1.7362472925867354, "ppl": 5.676003026948826, "bpc": 2.5048753587717725, "front_ce": 1.7623088779161924, "middle_ce": 1.7312556702886994, "back_ce": 1.7152126082608532}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=5,500
[TRAIN] step=5,510/7,554 ce=1.91467 lr=7.649e-06 steps/s=0.197 eta_h=2.88
[TRAIN] step=5,520/7,554 ce=1.91463 lr=7.606e-06 steps/s=0.197 eta_h=2.87
[TRAIN] step=5,530/7,554 ce=1.91459 lr=7.563e-06 steps/s=0.197 eta_h=2.86
[TRAIN] step=5,540/7,554 ce=1.91457 lr=7.521e-06 steps/s=0.197 eta_h=2.84
[TRAIN] step=5,550/7,554 ce=1.91454 lr=7.479e-06 steps/s=0.197 eta_h=2.83
[TRAIN] step=5,560/7,554 ce=1.91453 lr=7.437e-06 steps/s=0.197 eta_h=2.81
[TRAIN] step=5,570/7,554 ce=1.91451 lr=7.395e-06 steps/s=0.197 eta_h=2.80
[TRAIN] step=5,580/7,554 ce=1.91447 lr=7.354e-06 steps/s=0.197 eta_h=2.78
[TRAIN] step=5,590/7,554 ce=1.91447 lr=7.312e-06 steps/s=0.197 eta_h=2.77
[TRAIN] step=5,600/7,554 ce=1.91445 lr=7.271e-06 steps/s=0.197 eta_h=2.76
[TRAIN] step=5,610/7,554 ce=1.91444 lr=7.230e-06 steps/s=0.197 eta_h=2.74
[TRAIN] step=5,620/7,554 ce=1.91440 lr=7.189e-06 steps/s=0.197 eta_h=2.73
[TRAIN] step=5,630/7,554 ce=1.91437 lr=7.148e-06 steps/s=0.197 eta_h=2.71
[TRAIN] step=5,640/7,554 ce=1.91433 lr=7.107e-06 steps/s=0.197 eta_h=2.70
[TRAIN] step=5,650/7,554 ce=1.91430 lr=7.067e-06 steps/s=0.197 eta_h=2.68
[TRAIN] step=5,660/7,554 ce=1.91428 lr=7.026e-06 steps/s=0.197 eta_h=2.67
[SAVE-milestone] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_75pct.pt step=5,666
[TRAIN] step=5,670/7,554 ce=1.91425 lr=6.986e-06 steps/s=0.197 eta_h=2.66
[TRAIN] step=5,680/7,554 ce=1.91425 lr=6.946e-06 steps/s=0.197 eta_h=2.64
[TRAIN] step=5,690/7,554 ce=1.91424 lr=6.906e-06 steps/s=0.197 eta_h=2.63
[TRAIN] step=5,700/7,554 ce=1.91421 lr=6.867e-06 steps/s=0.197 eta_h=2.61
[TRAIN] step=5,710/7,554 ce=1.91420 lr=6.827e-06 steps/s=0.197 eta_h=2.60
[TRAIN] step=5,720/7,554 ce=1.91419 lr=6.788e-06 steps/s=0.197 eta_h=2.58
[TRAIN] step=5,730/7,554 ce=1.91418 lr=6.749e-06 steps/s=0.197 eta_h=2.57
[TRAIN] step=5,740/7,554 ce=1.91417 lr=6.710e-06 steps/s=0.197 eta_h=2.56
[TRAIN] step=5,750/7,554 ce=1.91416 lr=6.671e-06 steps/s=0.197 eta_h=2.54
[VAL-mini] {"step": 5750, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.05111782891409744, "delta_bpc_from_baseline": -0.07374743827537866, "metrics": {"ce": 2.025075674057007, "ppl": 7.5766842813814455, "bpc": 2.9215666323869187, "front_ce": 2.038784033489387, "middle_ce": 2.0039620966567866, "back_ce": 2.032468559749948}}
[VAL-old] {"step": 5750, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0015297617231095906, "delta_bpc_from_baseline": 0.0022069796516719364, "metrics": {"ce": 1.736260005405971, "ppl": 5.676075185407956, "bpc": 2.504893699493039, "front_ce": 1.7622876894134574, "middle_ce": 1.7312575361037774, "back_ce": 1.7152699945762404}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=5,750
[TRAIN] step=5,760/7,554 ce=1.91415 lr=6.632e-06 steps/s=0.197 eta_h=2.53
[TRAIN] step=5,770/7,554 ce=1.91413 lr=6.594e-06 steps/s=0.197 eta_h=2.52
[TRAIN] step=5,780/7,554 ce=1.91410 lr=6.555e-06 steps/s=0.197 eta_h=2.50
[TRAIN] step=5,790/7,554 ce=1.91410 lr=6.517e-06 steps/s=0.197 eta_h=2.49
[TRAIN] step=5,800/7,554 ce=1.91407 lr=6.479e-06 steps/s=0.197 eta_h=2.47
[TRAIN] step=5,810/7,554 ce=1.91406 lr=6.441e-06 steps/s=0.197 eta_h=2.46
[TRAIN] step=5,820/7,554 ce=1.91403 lr=6.404e-06 steps/s=0.197 eta_h=2.45
[TRAIN] step=5,830/7,554 ce=1.91401 lr=6.366e-06 steps/s=0.197 eta_h=2.43
[TRAIN] step=5,840/7,554 ce=1.91398 lr=6.329e-06 steps/s=0.197 eta_h=2.42
[TRAIN] step=5,850/7,554 ce=1.91396 lr=6.292e-06 steps/s=0.197 eta_h=2.40
[TRAIN] step=5,860/7,554 ce=1.91398 lr=6.255e-06 steps/s=0.197 eta_h=2.39
[TRAIN] step=5,870/7,554 ce=1.91400 lr=6.218e-06 steps/s=0.197 eta_h=2.37
[TRAIN] step=5,880/7,554 ce=1.91399 lr=6.182e-06 steps/s=0.197 eta_h=2.36
[TRAIN] step=5,890/7,554 ce=1.91397 lr=6.145e-06 steps/s=0.197 eta_h=2.35
[TRAIN] step=5,900/7,554 ce=1.91394 lr=6.109e-06 steps/s=0.197 eta_h=2.33
[TRAIN] step=5,910/7,554 ce=1.91393 lr=6.073e-06 steps/s=0.197 eta_h=2.32
[TRAIN] step=5,920/7,554 ce=1.91390 lr=6.038e-06 steps/s=0.197 eta_h=2.30
[TRAIN] step=5,930/7,554 ce=1.91385 lr=6.002e-06 steps/s=0.197 eta_h=2.29
[TRAIN] step=5,940/7,554 ce=1.91385 lr=5.966e-06 steps/s=0.197 eta_h=2.27
[TRAIN] step=5,950/7,554 ce=1.91385 lr=5.931e-06 steps/s=0.197 eta_h=2.26
[TRAIN] step=5,960/7,554 ce=1.91384 lr=5.896e-06 steps/s=0.197 eta_h=2.25
[TRAIN] step=5,970/7,554 ce=1.91379 lr=5.861e-06 steps/s=0.197 eta_h=2.23
[TRAIN] step=5,980/7,554 ce=1.91380 lr=5.827e-06 steps/s=0.197 eta_h=2.22
[TRAIN] step=5,990/7,554 ce=1.91378 lr=5.792e-06 steps/s=0.197 eta_h=2.20
[TRAIN] step=6,000/7,554 ce=1.91377 lr=5.758e-06 steps/s=0.197 eta_h=2.19
[VAL-mini] {"step": 6000, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.05225626059940902, "delta_bpc_from_baseline": -0.07538984802216842, "metrics": {"ce": 2.0239372423716953, "ppl": 7.568063651855866, "bpc": 2.919924222640129, "front_ce": 2.037582704170265, "middle_ce": 2.002850224224966, "back_ce": 2.031366431194803}}
[VAL-old] {"step": 6000, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0012347017015730266, "delta_bpc_from_baseline": 0.0017812980218367969, "metrics": {"ce": 1.7359649453844344, "ppl": 5.674400649597941, "bpc": 2.504468017863204, "front_ce": 1.7621179066311374, "middle_ce": 1.7308973635061702, "back_ce": 1.7149148577431772}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=6,000
[TRAIN] step=6,010/7,554 ce=1.91375 lr=5.724e-06 steps/s=0.197 eta_h=2.18
[TRAIN] step=6,020/7,554 ce=1.91373 lr=5.690e-06 steps/s=0.197 eta_h=2.16
[TRAIN] step=6,030/7,554 ce=1.91373 lr=5.656e-06 steps/s=0.197 eta_h=2.15
[TRAIN] step=6,040/7,554 ce=1.91371 lr=5.622e-06 steps/s=0.197 eta_h=2.14
[TRAIN] step=6,050/7,554 ce=1.91369 lr=5.589e-06 steps/s=0.197 eta_h=2.12
[TRAIN] step=6,060/7,554 ce=1.91366 lr=5.556e-06 steps/s=0.197 eta_h=2.11
[TRAIN] step=6,070/7,554 ce=1.91367 lr=5.523e-06 steps/s=0.197 eta_h=2.09
[TRAIN] step=6,080/7,554 ce=1.91364 lr=5.490e-06 steps/s=0.197 eta_h=2.08
[TRAIN] step=6,090/7,554 ce=1.91362 lr=5.457e-06 steps/s=0.197 eta_h=2.06
[TRAIN] step=6,100/7,554 ce=1.91363 lr=5.425e-06 steps/s=0.197 eta_h=2.05
[TRAIN] step=6,110/7,554 ce=1.91364 lr=5.393e-06 steps/s=0.197 eta_h=2.04
[TRAIN] step=6,120/7,554 ce=1.91362 lr=5.361e-06 steps/s=0.197 eta_h=2.02
[TRAIN] step=6,130/7,554 ce=1.91364 lr=5.329e-06 steps/s=0.197 eta_h=2.01
[TRAIN] step=6,140/7,554 ce=1.91361 lr=5.297e-06 steps/s=0.197 eta_h=1.99
[TRAIN] step=6,150/7,554 ce=1.91358 lr=5.266e-06 steps/s=0.197 eta_h=1.98
[TRAIN] step=6,160/7,554 ce=1.91357 lr=5.235e-06 steps/s=0.197 eta_h=1.97
[TRAIN] step=6,170/7,554 ce=1.91356 lr=5.203e-06 steps/s=0.197 eta_h=1.95
[TRAIN] step=6,180/7,554 ce=1.91354 lr=5.173e-06 steps/s=0.197 eta_h=1.94
[TRAIN] step=6,190/7,554 ce=1.91353 lr=5.142e-06 steps/s=0.197 eta_h=1.92
[TRAIN] step=6,200/7,554 ce=1.91354 lr=5.112e-06 steps/s=0.197 eta_h=1.91
[TRAIN] step=6,210/7,554 ce=1.91351 lr=5.081e-06 steps/s=0.197 eta_h=1.89
[TRAIN] step=6,220/7,554 ce=1.91349 lr=5.051e-06 steps/s=0.197 eta_h=1.88
[TRAIN] step=6,230/7,554 ce=1.91350 lr=5.021e-06 steps/s=0.197 eta_h=1.87
[TRAIN] step=6,240/7,554 ce=1.91349 lr=4.992e-06 steps/s=0.197 eta_h=1.85
[TRAIN] step=6,250/7,554 ce=1.91349 lr=4.962e-06 steps/s=0.197 eta_h=1.84
[VAL-mini] {"step": 6250, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.05215733391898025, "delta_bpc_from_baseline": -0.0752471269909023, "metrics": {"ce": 2.024036169052124, "ppl": 7.568812372303821, "bpc": 2.920066943671395, "front_ce": 2.037940199451031, "middle_ce": 2.002930300918656, "back_ce": 2.031226193227098}}
[VAL-old] {"step": 6250, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0013239809444971495, "delta_bpc_from_baseline": 0.00191010074285769, "metrics": {"ce": 1.7360542246273585, "ppl": 5.674907278407367, "bpc": 2.504596820584225, "front_ce": 1.7622605136890508, "middle_ce": 1.7309557469046895, "back_ce": 1.714981697873527}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=6,250
[TRAIN] step=6,260/7,554 ce=1.91348 lr=4.933e-06 steps/s=0.197 eta_h=1.83
[TRAIN] step=6,270/7,554 ce=1.91346 lr=4.904e-06 steps/s=0.197 eta_h=1.81
[TRAIN] step=6,280/7,554 ce=1.91343 lr=4.875e-06 steps/s=0.197 eta_h=1.80
[TRAIN] step=6,290/7,554 ce=1.91341 lr=4.847e-06 steps/s=0.197 eta_h=1.78
[TRAIN] step=6,300/7,554 ce=1.91339 lr=4.818e-06 steps/s=0.197 eta_h=1.77
[TRAIN] step=6,310/7,554 ce=1.91338 lr=4.790e-06 steps/s=0.197 eta_h=1.75
[TRAIN] step=6,320/7,554 ce=1.91338 lr=4.762e-06 steps/s=0.197 eta_h=1.74
[TRAIN] step=6,330/7,554 ce=1.91336 lr=4.734e-06 steps/s=0.197 eta_h=1.73
[TRAIN] step=6,340/7,554 ce=1.91335 lr=4.706e-06 steps/s=0.197 eta_h=1.71
[TRAIN] step=6,350/7,554 ce=1.91335 lr=4.679e-06 steps/s=0.197 eta_h=1.70
[TRAIN] step=6,360/7,554 ce=1.91334 lr=4.652e-06 steps/s=0.197 eta_h=1.68
[TRAIN] step=6,370/7,554 ce=1.91333 lr=4.625e-06 steps/s=0.197 eta_h=1.67
[TRAIN] step=6,380/7,554 ce=1.91330 lr=4.598e-06 steps/s=0.197 eta_h=1.66
[TRAIN] step=6,390/7,554 ce=1.91329 lr=4.571e-06 steps/s=0.197 eta_h=1.64
[TRAIN] step=6,400/7,554 ce=1.91330 lr=4.545e-06 steps/s=0.197 eta_h=1.63
[TRAIN] step=6,410/7,554 ce=1.91327 lr=4.519e-06 steps/s=0.197 eta_h=1.61
[TRAIN] step=6,420/7,554 ce=1.91325 lr=4.493e-06 steps/s=0.197 eta_h=1.60
[TRAIN] step=6,430/7,554 ce=1.91322 lr=4.467e-06 steps/s=0.197 eta_h=1.58
[TRAIN] step=6,440/7,554 ce=1.91321 lr=4.442e-06 steps/s=0.197 eta_h=1.57
[TRAIN] step=6,450/7,554 ce=1.91322 lr=4.416e-06 steps/s=0.197 eta_h=1.56
[TRAIN] step=6,460/7,554 ce=1.91322 lr=4.391e-06 steps/s=0.197 eta_h=1.54
[TRAIN] step=6,470/7,554 ce=1.91320 lr=4.367e-06 steps/s=0.197 eta_h=1.53
[TRAIN] step=6,480/7,554 ce=1.91319 lr=4.342e-06 steps/s=0.197 eta_h=1.51
[TRAIN] step=6,490/7,554 ce=1.91319 lr=4.317e-06 steps/s=0.197 eta_h=1.50
[TRAIN] step=6,500/7,554 ce=1.91317 lr=4.293e-06 steps/s=0.197 eta_h=1.49
[VAL-mini] {"step": 6500, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.05263265541621642, "delta_bpc_from_baseline": -0.07593287095779289, "metrics": {"ce": 2.023560847554888, "ppl": 7.565215607952144, "bpc": 2.9193811997045045, "front_ce": 2.0376098479457836, "middle_ce": 2.0024709014636985, "back_ce": 2.030589968065753}}
[VAL-old] {"step": 6500, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0013093692915779886, "delta_bpc_from_baseline": 0.0018890205836519236, "metrics": {"ce": 1.7360396129744393, "ppl": 5.674824359237661, "bpc": 2.504575740425019, "front_ce": 1.7622461622484165, "middle_ce": 1.7309532293322898, "back_ce": 1.7149548036198952}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=6,500
[TRAIN] step=6,510/7,554 ce=1.91315 lr=4.269e-06 steps/s=0.197 eta_h=1.47
[TRAIN] step=6,520/7,554 ce=1.91311 lr=4.245e-06 steps/s=0.197 eta_h=1.46
[TRAIN] step=6,530/7,554 ce=1.91311 lr=4.222e-06 steps/s=0.197 eta_h=1.44
[TRAIN] step=6,540/7,554 ce=1.91310 lr=4.198e-06 steps/s=0.197 eta_h=1.43
[TRAIN] step=6,550/7,554 ce=1.91311 lr=4.175e-06 steps/s=0.197 eta_h=1.42
[TRAIN] step=6,560/7,554 ce=1.91313 lr=4.152e-06 steps/s=0.197 eta_h=1.40
[TRAIN] step=6,570/7,554 ce=1.91312 lr=4.129e-06 steps/s=0.197 eta_h=1.39
[TRAIN] step=6,580/7,554 ce=1.91310 lr=4.107e-06 steps/s=0.197 eta_h=1.37
[TRAIN] step=6,590/7,554 ce=1.91309 lr=4.085e-06 steps/s=0.197 eta_h=1.36
[TRAIN] step=6,600/7,554 ce=1.91306 lr=4.063e-06 steps/s=0.197 eta_h=1.35
[TRAIN] step=6,610/7,554 ce=1.91307 lr=4.041e-06 steps/s=0.197 eta_h=1.33
[TRAIN] step=6,620/7,554 ce=1.91307 lr=4.019e-06 steps/s=0.197 eta_h=1.32
[TRAIN] step=6,630/7,554 ce=1.91307 lr=3.998e-06 steps/s=0.197 eta_h=1.30
[TRAIN] step=6,640/7,554 ce=1.91307 lr=3.976e-06 steps/s=0.197 eta_h=1.29
[TRAIN] step=6,650/7,554 ce=1.91305 lr=3.955e-06 steps/s=0.197 eta_h=1.27
[TRAIN] step=6,660/7,554 ce=1.91301 lr=3.935e-06 steps/s=0.197 eta_h=1.26
[TRAIN] step=6,670/7,554 ce=1.91298 lr=3.914e-06 steps/s=0.197 eta_h=1.25
[TRAIN] step=6,680/7,554 ce=1.91301 lr=3.894e-06 steps/s=0.197 eta_h=1.23
[TRAIN] step=6,690/7,554 ce=1.91300 lr=3.874e-06 steps/s=0.197 eta_h=1.22
[TRAIN] step=6,700/7,554 ce=1.91297 lr=3.854e-06 steps/s=0.197 eta_h=1.20
[TRAIN] step=6,710/7,554 ce=1.91298 lr=3.834e-06 steps/s=0.197 eta_h=1.19
[TRAIN] step=6,720/7,554 ce=1.91298 lr=3.815e-06 steps/s=0.197 eta_h=1.18
[TRAIN] step=6,730/7,554 ce=1.91297 lr=3.795e-06 steps/s=0.197 eta_h=1.16
[TRAIN] step=6,740/7,554 ce=1.91297 lr=3.776e-06 steps/s=0.197 eta_h=1.15
[TRAIN] step=6,750/7,554 ce=1.91296 lr=3.758e-06 steps/s=0.197 eta_h=1.13
[VAL-mini] {"step": 6750, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.05317025525229324, "delta_bpc_from_baseline": -0.07670846357528349, "metrics": {"ce": 2.023023247718811, "ppl": 7.561149642310581, "bpc": 2.918605607087014, "front_ce": 2.0370748702006125, "middle_ce": 2.0019074764283658, "back_ce": 2.0300755580532113}}
[VAL-old] {"step": 6750, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.001177966594696045, "delta_bpc_from_baseline": 0.0016994465645008283, "metrics": {"ce": 1.7359082102775574, "ppl": 5.674078721003036, "bpc": 2.504386166405868, "front_ce": 1.762112775639673, "middle_ce": 1.7308222197208372, "back_ce": 1.7148249635728308}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=6,750
[TRAIN] step=6,760/7,554 ce=1.91295 lr=3.739e-06 steps/s=0.197 eta_h=1.12
[TRAIN] step=6,770/7,554 ce=1.91292 lr=3.721e-06 steps/s=0.197 eta_h=1.11
[TRAIN] step=6,780/7,554 ce=1.91293 lr=3.703e-06 steps/s=0.197 eta_h=1.09
[TRAIN] step=6,790/7,554 ce=1.91291 lr=3.685e-06 steps/s=0.197 eta_h=1.08
[TRAIN] step=6,800/7,554 ce=1.91290 lr=3.667e-06 steps/s=0.197 eta_h=1.06
[TRAIN] step=6,810/7,554 ce=1.91289 lr=3.650e-06 steps/s=0.197 eta_h=1.05
[TRAIN] step=6,820/7,554 ce=1.91287 lr=3.632e-06 steps/s=0.197 eta_h=1.04
[TRAIN] step=6,830/7,554 ce=1.91285 lr=3.615e-06 steps/s=0.197 eta_h=1.02
[TRAIN] step=6,840/7,554 ce=1.91285 lr=3.599e-06 steps/s=0.197 eta_h=1.01
[TRAIN] step=6,850/7,554 ce=1.91285 lr=3.582e-06 steps/s=0.197 eta_h=0.99
[TRAIN] step=6,860/7,554 ce=1.91283 lr=3.566e-06 steps/s=0.197 eta_h=0.98
[TRAIN] step=6,870/7,554 ce=1.91281 lr=3.550e-06 steps/s=0.197 eta_h=0.96
[TRAIN] step=6,880/7,554 ce=1.91279 lr=3.534e-06 steps/s=0.197 eta_h=0.95
[TRAIN] step=6,890/7,554 ce=1.91276 lr=3.518e-06 steps/s=0.197 eta_h=0.94
[TRAIN] step=6,900/7,554 ce=1.91275 lr=3.503e-06 steps/s=0.197 eta_h=0.92
[TRAIN] step=6,910/7,554 ce=1.91276 lr=3.488e-06 steps/s=0.197 eta_h=0.91
[TRAIN] step=6,920/7,554 ce=1.91275 lr=3.473e-06 steps/s=0.197 eta_h=0.89
[TRAIN] step=6,930/7,554 ce=1.91275 lr=3.458e-06 steps/s=0.197 eta_h=0.88
[TRAIN] step=6,940/7,554 ce=1.91274 lr=3.444e-06 steps/s=0.197 eta_h=0.87
[TRAIN] step=6,950/7,554 ce=1.91274 lr=3.429e-06 steps/s=0.197 eta_h=0.85
[TRAIN] step=6,960/7,554 ce=1.91272 lr=3.415e-06 steps/s=0.197 eta_h=0.84
[TRAIN] step=6,970/7,554 ce=1.91270 lr=3.401e-06 steps/s=0.197 eta_h=0.82
[TRAIN] step=6,980/7,554 ce=1.91269 lr=3.388e-06 steps/s=0.197 eta_h=0.81
[TRAIN] step=6,990/7,554 ce=1.91269 lr=3.375e-06 steps/s=0.197 eta_h=0.79
[TRAIN] step=7,000/7,554 ce=1.91271 lr=3.361e-06 steps/s=0.197 eta_h=0.78
[VAL-mini] {"step": 7000, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.05381436007363449, "delta_bpc_from_baseline": -0.07763771040684553, "metrics": {"ce": 2.02237914289747, "ppl": 7.556281037485327, "bpc": 2.917676360255452, "front_ce": 2.036449873267706, "middle_ce": 2.001396575365434, "back_ce": 2.0292794728358854}}
[VAL-old] {"step": 7000, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0011442729404993468, "delta_bpc_from_baseline": 0.0016508368966818843, "metrics": {"ce": 1.7358745166233607, "ppl": 5.673887543777473, "bpc": 2.504337556738049, "front_ce": 1.7620051398349168, "middle_ce": 1.7308154529462907, "back_ce": 1.7148381682941347}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=7,000
[TRAIN] step=7,010/7,554 ce=1.91269 lr=3.349e-06 steps/s=0.197 eta_h=0.77
[TRAIN] step=7,020/7,554 ce=1.91269 lr=3.336e-06 steps/s=0.197 eta_h=0.75
[TRAIN] step=7,030/7,554 ce=1.91268 lr=3.324e-06 steps/s=0.197 eta_h=0.74
[TRAIN] step=7,040/7,554 ce=1.91268 lr=3.311e-06 steps/s=0.197 eta_h=0.73
[TRAIN] step=7,050/7,554 ce=1.91267 lr=3.299e-06 steps/s=0.197 eta_h=0.71
[TRAIN] step=7,060/7,554 ce=1.91266 lr=3.288e-06 steps/s=0.197 eta_h=0.70
[TRAIN] step=7,070/7,554 ce=1.91266 lr=3.276e-06 steps/s=0.197 eta_h=0.68
[TRAIN] step=7,080/7,554 ce=1.91266 lr=3.265e-06 steps/s=0.197 eta_h=0.67
[TRAIN] step=7,090/7,554 ce=1.91265 lr=3.254e-06 steps/s=0.197 eta_h=0.65
[TRAIN] step=7,100/7,554 ce=1.91262 lr=3.243e-06 steps/s=0.197 eta_h=0.64
[TRAIN] step=7,110/7,554 ce=1.91260 lr=3.233e-06 steps/s=0.197 eta_h=0.63
[TRAIN] step=7,120/7,554 ce=1.91259 lr=3.222e-06 steps/s=0.197 eta_h=0.61
[TRAIN] step=7,130/7,554 ce=1.91257 lr=3.212e-06 steps/s=0.197 eta_h=0.60
[TRAIN] step=7,140/7,554 ce=1.91254 lr=3.202e-06 steps/s=0.197 eta_h=0.58
[TRAIN] step=7,150/7,554 ce=1.91256 lr=3.193e-06 steps/s=0.197 eta_h=0.57
[TRAIN] step=7,160/7,554 ce=1.91256 lr=3.183e-06 steps/s=0.197 eta_h=0.56
[TRAIN] step=7,170/7,554 ce=1.91256 lr=3.174e-06 steps/s=0.197 eta_h=0.54
[TRAIN] step=7,180/7,554 ce=1.91252 lr=3.165e-06 steps/s=0.197 eta_h=0.53
[TRAIN] step=7,190/7,554 ce=1.91249 lr=3.156e-06 steps/s=0.197 eta_h=0.51
[TRAIN] step=7,200/7,554 ce=1.91249 lr=3.148e-06 steps/s=0.197 eta_h=0.50
[TRAIN] step=7,210/7,554 ce=1.91248 lr=3.140e-06 steps/s=0.197 eta_h=0.48
[TRAIN] step=7,220/7,554 ce=1.91245 lr=3.132e-06 steps/s=0.197 eta_h=0.47
[TRAIN] step=7,230/7,554 ce=1.91244 lr=3.124e-06 steps/s=0.197 eta_h=0.46
[TRAIN] step=7,240/7,554 ce=1.91244 lr=3.116e-06 steps/s=0.197 eta_h=0.44
[TRAIN] step=7,250/7,554 ce=1.91244 lr=3.109e-06 steps/s=0.197 eta_h=0.43
[VAL-mini] {"step": 7250, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.05397144385746566, "delta_bpc_from_baseline": -0.07786433440278273, "metrics": {"ce": 2.0222220591136386, "ppl": 7.555094161490194, "bpc": 2.9174497362595146, "front_ce": 2.0363455665371126, "middle_ce": 2.001128025789756, "back_ce": 2.029181056198069}}
[VAL-old] {"step": 7250, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0010484712464469137, "delta_bpc_from_baseline": 0.0015126242677636625, "metrics": {"ce": 1.7357787149293082, "ppl": 5.673344001775455, "bpc": 2.504199344109131, "front_ce": 1.7619215807123998, "middle_ce": 1.7306961046790756, "back_ce": 1.7147537346268975}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=7,250
[TRAIN] step=7,260/7,554 ce=1.91245 lr=3.102e-06 steps/s=0.197 eta_h=0.41
[TRAIN] step=7,270/7,554 ce=1.91244 lr=3.095e-06 steps/s=0.197 eta_h=0.40
[TRAIN] step=7,280/7,554 ce=1.91241 lr=3.089e-06 steps/s=0.197 eta_h=0.39
[TRAIN] step=7,290/7,554 ce=1.91241 lr=3.082e-06 steps/s=0.197 eta_h=0.37
[TRAIN] step=7,300/7,554 ce=1.91240 lr=3.076e-06 steps/s=0.197 eta_h=0.36
[TRAIN] step=7,310/7,554 ce=1.91240 lr=3.070e-06 steps/s=0.197 eta_h=0.34
[TRAIN] step=7,320/7,554 ce=1.91239 lr=3.065e-06 steps/s=0.197 eta_h=0.33
[TRAIN] step=7,330/7,554 ce=1.91237 lr=3.059e-06 steps/s=0.197 eta_h=0.32
[TRAIN] step=7,340/7,554 ce=1.91236 lr=3.054e-06 steps/s=0.197 eta_h=0.30
[TRAIN] step=7,350/7,554 ce=1.91238 lr=3.049e-06 steps/s=0.197 eta_h=0.29
[TRAIN] step=7,360/7,554 ce=1.91235 lr=3.045e-06 steps/s=0.197 eta_h=0.27
[TRAIN] step=7,370/7,554 ce=1.91237 lr=3.040e-06 steps/s=0.197 eta_h=0.26
[TRAIN] step=7,380/7,554 ce=1.91235 lr=3.036e-06 steps/s=0.197 eta_h=0.25
[TRAIN] step=7,390/7,554 ce=1.91236 lr=3.032e-06 steps/s=0.197 eta_h=0.23
[TRAIN] step=7,400/7,554 ce=1.91235 lr=3.028e-06 steps/s=0.197 eta_h=0.22
[TRAIN] step=7,410/7,554 ce=1.91235 lr=3.025e-06 steps/s=0.197 eta_h=0.20
[TRAIN] step=7,420/7,554 ce=1.91234 lr=3.021e-06 steps/s=0.197 eta_h=0.19
[TRAIN] step=7,430/7,554 ce=1.91234 lr=3.018e-06 steps/s=0.197 eta_h=0.17
[TRAIN] step=7,440/7,554 ce=1.91234 lr=3.015e-06 steps/s=0.197 eta_h=0.16
[TRAIN] step=7,450/7,554 ce=1.91234 lr=3.013e-06 steps/s=0.197 eta_h=0.15
[TRAIN] step=7,460/7,554 ce=1.91233 lr=3.010e-06 steps/s=0.197 eta_h=0.13
[TRAIN] step=7,470/7,554 ce=1.91230 lr=3.008e-06 steps/s=0.197 eta_h=0.12
[TRAIN] step=7,480/7,554 ce=1.91230 lr=3.006e-06 steps/s=0.197 eta_h=0.10
[TRAIN] step=7,490/7,554 ce=1.91231 lr=3.005e-06 steps/s=0.197 eta_h=0.09
[TRAIN] step=7,500/7,554 ce=1.91232 lr=3.003e-06 steps/s=0.197 eta_h=0.08
[VAL-mini] {"step": 7500, "trigger": "interval", "windows": 128, "eval_batch_size_used": 16, "baseline_step": 0, "delta_ce_from_baseline": -0.05404210090637207, "delta_bpc_from_baseline": -0.07796627097684361, "metrics": {"ce": 2.022151402064732, "ppl": 7.554560359691185, "bpc": 2.9173477996854538, "front_ce": 2.03629958569704, "middle_ce": 2.0009713740005366, "back_ce": 2.029171564108552}}
[VAL-old] {"step": 7500, "trigger": "interval", "windows": 256, "delta_ce_from_baseline": 0.0011089784758431254, "delta_bpc_from_baseline": 0.001599917747551416, "metrics": {"ce": 1.7358392221587045, "ppl": 5.673687290488033, "bpc": 2.5042866375889186, "front_ce": 1.7619014017945358, "middle_ce": 1.730799229300801, "back_ce": 1.7148521576438063}}
[SAVE-latest] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1_latest.pt step=7,500
[TRAIN] step=7,510/7,554 ce=1.91231 lr=3.002e-06 steps/s=0.197 eta_h=0.06
[TRAIN] step=7,520/7,554 ce=1.91230 lr=3.001e-06 steps/s=0.197 eta_h=0.05
[TRAIN] step=7,530/7,554 ce=1.91228 lr=3.001e-06 steps/s=0.197 eta_h=0.03
[TRAIN] step=7,540/7,554 ce=1.91228 lr=3.000e-06 steps/s=0.197 eta_h=0.02
[TRAIN] step=7,550/7,554 ce=1.91226 lr=3.000e-06 steps/s=0.197 eta_h=0.01
[VAL-old-after] {"ce": 1.7358822652271815, "ppl": 5.673931508654507, "bpc": 2.504348735610355, "front_ce": 1.7619235998821419, "middle_ce": 1.7308362325032551, "back_ce": 1.7149221107712558}
[GEN-after] {"new_characters": 128, "records": [{"prompt": "오늘 연구실에서 우리는", "generated": " 이 연구를 통해 우리가 어떤 사람들이 어떤 사람인지를 알아보고 그 사람의 연구 결과를 분석하는 데 도움을 줄 수 있다고 생각한다. 그러나 이 연구 결과는 우리가 연구 결과를 통해 얻은 결과를 바탕으로 한 것이다. 이 연구는 우리", "trigram_repeat_rate": 0.26190476190476186, "unique_character_ratio": 0.390625}, {"prompt": "사람이 언어의 의미를 이해한다는 것은", "generated": " 그 자체로 의미가 있다. 언어는 언어의 기능을 통해 이해되고 이해되는 것이다. 언어는 언어의 기능을 통해 이해되고 이해되는 것이다. 언어는 언어의 기능을 통해 이해되고 이해된다. 언어는 언어의 기능을 통해 이해된다. 언어는 언어", "trigram_repeat_rate": 0.6666666666666667, "unique_character_ratio": 0.1875}, {"prompt": "인공지능이 긴 문맥을 기억하려면", "generated": " 인공지능(에이아이) 기술이 필요하다. 인공지능(에이아이) 기술은 인공지능(에이아이) 기술을 이용하여 인공지능(에이아이) 기술을 이용하여 인공지능(에이아이)을 이용하여 인공지능(에이아이)을 이용하여 인공지능(에이아이)을 이용하여 ", "trigram_repeat_rate": 0.7301587301587302, "unique_character_ratio": 0.1640625}, {"prompt": "옛날 어느 작은 마을에", "generated": " 사는 한 여인이 살고 있었다. 그녀는 그 마을에 살고 있었다. 그녀는 그 마을에 살고 있었다. 그녀는 그 마을에 살고 있었다. 그녀는 그 마을에 살고 있었다. 그녀는 그 마을에 살고 있었다. 그녀는 그 마을에 살고 있었다. 그녀", "trigram_repeat_rate": 0.7857142857142857, "unique_character_ratio": 0.140625}], "mean_trigram_repeat_rate": 0.6111111111111112, "mean_unique_character_ratio": 0.220703125}
[FINITE-ROLE] {"mean_exact_replay_accuracy": 0.9499999999999998, "minimum_exact_replay_accuracy": 0.95, "mean_control_gap": 0.3499999999999999, "mean_pair_flip_accuracy": 0.9499999999999998} passed=True
[VAL-after] {"ce": 2.0188416625772203, "ppl": 7.529598065091182, "bpc": 2.9125728549401857, "front_ce": 2.044533823802443, "middle_ce": 2.0054571097420286, "back_ce": 2.0065545653021055}
[DECAY-after] {"ceiling_w": -0.000386800882008898, "raw_w_max": 0.6320195198059082, "median_half_life": 0.7703510522842407, "p90_half_life": 1792.0, "max_half_life": 1792.0, "fraction_at_or_above_ceiling": 0.1341145783662796}
[ROLE-after] {"parameter_count": 513, "weight_l2": 5.79182243347168, "weight_abs_max": 0.8753443956375122, "bias": -0.07212123274803162}
[SAVE-final] /content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1.pt

# AD mechanism: component AUCs vs error composition

| cell | total AUC | doc-mean AUC | within AUC | between AUC | between-share(|err|,all docs) | SD(1-sim) | Spearman(risk,doc-err) | mixture-pred |
|---|---|---|---|---|---|---|---|
| seen_same | 0.664 [0.640,0.687] | 0.646 [0.619,0.673] | 0.650 [0.601,0.699] | 0.732 [0.688,0.778] | 0.746 [0.725,0.767] | 0.148 | 0.353 [0.184,0.507] | 0.702 vs obs(subset) 0.655 (n=21) |
| unseen_same | 0.568 [0.527,0.610] | 0.568 [0.529,0.608] | 0.559 [0.511,0.608] | 0.584 [0.510,0.652] | 0.757 [0.732,0.782] | 0.134 | 0.190 [0.022,0.342] | 0.570 vs obs(subset) 0.565 (n=31) |
| unseen_future | 0.494 [0.458,0.526] | 0.491 [0.456,0.525] | 0.502 [0.460,0.549] | 0.473 [0.427,0.522] | 0.810 [0.795,0.826] | 0.128 | 0.092 [-0.006,0.194] | 0.516 vs obs(subset) 0.519 (n=30) |

## coupling (does the growth of the document layer predict the AD drop?)

- A_to_B: Spearman(delta between-share, delta AUC) = 0.222 over 39 targets; mean delta AUC = -0.096
- B_to_C: Spearman(delta between-share, delta AUC) = 0.009 over 39 targets; mean delta AUC = -0.074

## below-chance cells (AUC < 0.45)

- ABL1_unseen_same: AUC 0.428, CI [0.264372966928707, 0.6605882352941177], n=69, docs=20, consistent with noise
- AKT1_unseen_same: AUC 0.440, CI [0.34603279532967035, 0.6209764373994792], n=347, docs=15, consistent with noise
- AKT1_unseen_future: AUC 0.205, CI [0.02235695339143615, 0.5], n=38, docs=14, consistent with noise
- AURKA_unseen_same: AUC 0.354, CI [0.12366071428571429, 0.49496070906432754], n=663, docs=6, STABLE below chance
- BRAF_unseen_same: AUC 0.441, CI [0.3466562585499316, 0.6003439482567952], n=235, docs=21, consistent with noise
- BRAF_unseen_future: AUC 0.394, CI [0.22358854902027783, 0.6729500272331155], n=132, docs=30, consistent with noise
- CDK4_unseen_future: AUC 0.341, CI [0.2694883561005773, 0.6094650191389319], n=368, docs=38, consistent with noise
- CDK9_unseen_same: AUC 0.363, CI [0.25154220779220776, 0.5091435185185185], n=394, docs=15, consistent with noise
- CDK9_unseen_future: AUC 0.426, CI [0.3207016284042614, 0.526174568167358], n=441, docs=43, consistent with noise
- CHK1_unseen_same: AUC 0.384, CI [0.2259771054015476, 0.6376756304683477], n=133, docs=14, consistent with noise
- ERK2_unseen_future: AUC 0.338, CI [0.18516251488685986, 0.5199363551950252], n=224, docs=20, consistent with noise
- FXA_unseen_future: AUC 0.339, CI [0.2024331910183428, 0.49030597383486535], n=146, docs=15, STABLE below chance
- GR_unseen_future: AUC 0.442, CI [0.0, 0.7551020408163265], n=40, docs=6, consistent with noise
- IGF1R_unseen_future: AUC 0.273, CI [0.07979166666666669, 0.5307692307692308], n=36, docs=11, consistent with noise
- JAK3_unseen_future: AUC 0.416, CI [0.32598254478644256, 0.5577673615861553], n=1299, docs=96, consistent with noise
- PDE5A_unseen_future: AUC 0.445, CI [0.2864966185278685, 0.6762039077969141], n=198, docs=34, consistent with noise
- PIK3CB_unseen_same: AUC 0.384, CI [0.2894024305885731, 0.6657482348569305], n=173, docs=18, consistent with noise
- PIK3CD_unseen_future: AUC 0.443, CI [0.32163284451231766, 0.6194692551574266], n=1127, docs=94, consistent with noise
- SYK_unseen_same: AUC 0.324, CI [0.2106505188970527, 0.7190302272820597], n=928, docs=15, consistent with noise
- THROMBIN_unseen_future: AUC 0.350, CI [0.2383406200317965, 0.49947915816535976], n=252, docs=14, STABLE below chance

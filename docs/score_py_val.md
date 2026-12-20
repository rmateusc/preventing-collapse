# score.py validation results (2026-12-20)

The course's `score.py` (from Brightspace, unmodified, at the repository root), run on the frozen
embeddings our probe had cached, through `scripts/score_all.sh` (#6). MSE on the **validation**
split of z-scored (α, ζ); lower is better. `score.py` fits on train, picks the ridge penalty λ and
the number of neighbours k on validation, and prints validation MSE. No test numbers are in this file.

- **Where they ran:** rm7535's caches, on Cloud Bursting (OOD, `final` runs) and on Torch (SVReg
  screens, VICReg epochs, random init). The raw tables are in
  `/scratch/rm7535/preventing-collapse/score/score_val_20261220-160510.txt` (OOD) and
  `score_val_20261220-161517.txt` (Torch). They are also logged to wandb as run `score-py-val-rm7535`.
- **Encoder names:** `<run name>-e<epoch>`, where `e29` is the last epoch of a 30-epoch run and `e5`
  the last of a 6-epoch screen. "Train run" is the wandb id of the training run.
- **One seed each.** Three seeds of one configuration (`svreg-tok-eig`, Rafael's probe) differed by
  0.005 in linear MSE and 0.13 in kNN MSE.

## How to read it

1. **Mean+std pooling cannot tell learning from no learning.** The random encoder scores 0.131 linear,
   and the scale-collapsed SVReg screen (`svreg-pool-l1`, std 0.002) scores 0.132. The per-channel
   standard deviation over space carries the amplitude of the fields, which α and ζ set. Use
   mean+std pooling for the submitted .npz, and mean pooling to compare criteria.
2. **With mean pooling, VICReg after 30 epochs is no better than a random encoder** (0.295 / 0.319
   against 0.287 / 0.302). Its best checkpoint is epoch 5 (0.213 / 0.252); it gets worse as its clip
   vector collapses.
3. **Two-scale is the only family clearly better than random with mean pooling** (linear 0.122 to
   0.202, kNN 0.136 to 0.180 at 30 epochs).

Still missing: teammates' encoders (conjoint-60ep, conjoint-b8-u4, the 16-frame runs, SIGReg-pooled,
vicreg-full) and the upstream SIGReg and no-regulariser baselines, which need a probe first.

## Mean pooling (128 features): the method comparison

Sorted by linear + kNN.

| Encoder | Train run | Linear α | Linear ζ | **Linear** | λ | kNN α | kNN ζ | **kNN** | k |
|---|---|---|---|---|---|---|---|---|---|
| rm7535-final-conjoint-b8-s0-e29 | `6pmh4n2q` | 0.0361 | 0.2615 | **0.1488** | 10 | 0.0258 | 0.2468 | **0.1363** | 5 |
| rm7535-final-twoscale-u4-s0-e29 | `08zjw2cq` | 0.0154 | 0.2289 | **0.1221** | 0.01 | 0.0192 | 0.3405 | **0.1798** | 50 |
| rm7535-final-twoscale-n025-s0-e29 | `p2liq23y` | 0.0360 | 0.2847 | **0.1604** | 1 | 0.0211 | 0.2676 | **0.1443** | 10 |
| rm7535-final-twoscale-n0-s0-e29 | `oyaspbnq` | 0.0525 | 0.3320 | **0.1922** | 1 | 0.0247 | 0.2505 | **0.1376** | 10 |
| rm7535-final-twoscale-s0-e29 | `72cntvej` | 0.0427 | 0.3609 | **0.2018** | 10 | 0.0306 | 0.2887 | **0.1596** | 5 |
| rm7535-final-twoscale-b16-s0-e29 | `vumg9170` | 0.0412 | 0.4097 | **0.2255** | 0.001 | 0.0223 | 0.3956 | **0.2089** | 10 |
| rm7535-vicreg-s0-e9 | `miluvtza` | 0.0690 | 0.3913 | **0.2302** | 0.001 | 0.0651 | 0.3837 | **0.2244** | 10 |
| rm7535-final-byol-6ep-s0-e5 | `wlee9rp9` | 0.0521 | 0.3210 | **0.1866** | 0.1 | 0.0612 | 0.4874 | **0.2743** | 10 |
| rm7535-vicreg-s0-e5 | `miluvtza` | 0.0728 | 0.3537 | **0.2132** | 10 | 0.0648 | 0.4393 | **0.2520** | 5 |
| rm7535-final-infonce-pool-b16-6ep-s0-e5 | `zuyx21yd` | 0.0861 | 0.3976 | **0.2418** | 0.001 | 0.0406 | 0.4175 | **0.2290** | 10 |
| rm7535-vicreg-s0-e15 | `miluvtza` | 0.0858 | 0.4259 | **0.2558** | 0.001 | 0.0875 | 0.3568 | **0.2221** | 10 |
| rm7535-svreg-pool-t03-l10-6ep-s0-e5 | `3mu92tsx` | 0.0469 | 0.3797 | **0.2133** | 0.001 | 0.0304 | 0.5027 | **0.2665** | 20 |
| rm7535-final-aninfonce-pool-b16-6ep-s0-e5 | `h2nwnt0g` | 0.0850 | 0.4122 | **0.2486** | 0.001 | 0.0481 | 0.4617 | **0.2549** | 10 |
| rm7535-svreg-both-l10-6ep-s0-e5 | `9qjnpv0q` | 0.0248 | 0.3857 | **0.2053** | 0.001 | 0.0484 | 0.5871 | **0.3178** | 10 |
| rm7535-svreg-pool-l100-6ep-s0-e5 | `d7k7x8ls` | 0.0215 | 0.4173 | **0.2194** | 0.001 | 0.0307 | 0.5973 | **0.3140** | 20 |
| rm7535-svreg-pool-l10-6ep-s0-e5 | `liwkcpkb` | 0.0344 | 0.4197 | **0.2270** | 0.001 | 0.0302 | 0.6050 | **0.3176** | 20 |
| rm7535-vicreg-s0-e3 | `miluvtza` | 0.0822 | 0.3791 | **0.2307** | 10 | 0.1103 | 0.5482 | **0.3293** | 20 |
| rm7535-vicreg-6ep-s0-e5 | `ndnq77sb` | 0.0805 | 0.3724 | **0.2264** | 10 | 0.0953 | 0.5810 | **0.3382** | 20 |
| rm7535-final-twoscale-6ep-s0-e5 | `s2wecc4e` | 0.0683 | 0.4379 | **0.2531** | 1 | 0.0849 | 0.5664 | **0.3256** | 10 |
| randominit-seed42 |  | 0.1360 | 0.4370 | **0.2865** | 0.1 | 0.0712 | 0.5329 | **0.3020** | 10 |
| rm7535-final-twoscale-b16-6ep-s0-e5 | `yv66qvlh` | 0.0600 | 0.5799 | **0.3200** | 0.1 | 0.0547 | 0.5221 | **0.2884** | 10 |
| rm7535-vicreg-s0-e29 | `miluvtza` | 0.1184 | 0.4717 | **0.2950** | 10 | 0.1326 | 0.5054 | **0.3190** | 10 |
| rm7535-svreg-both-axes-l10-6ep-s0-e5 | `awmw0yss` | 0.0735 | 0.4205 | **0.2470** | 0.001 | 0.0777 | 0.6690 | **0.3733** | 5 |
| rm7535-final-vicreg-n0-s0-e29 | `8yaxrpud` | 0.1306 | 0.5764 | **0.3535** | 10 | 0.1074 | 0.4747 | **0.2911** | 10 |
| rm7535-final-svreg-clip-b16-6ep-s0-e5 | `nsxi3xk6` | 0.0782 | 0.4335 | **0.2559** | 0.001 | 0.2564 | 0.5581 | **0.4072** | 10 |
| rm7535-vicreg-s0-e1 | `miluvtza` | 0.1678 | 0.4847 | **0.3262** | 10 | 0.0694 | 0.6052 | **0.3373** | 20 |
| rm7535-svreg-pool-l1-6ep-s0-e5 | `xfv1t734` | 0.0955 | 0.5562 | **0.3259** | 1 | 0.1191 | 0.5651 | **0.3421** | 10 |
| rm7535-svreg-pool-axes-l10-6ep-s0-e5 | `8b1hfc82` | 0.0730 | 0.4822 | **0.2776** | 0.001 | 0.0625 | 0.7361 | **0.3993** | 10 |
| rm7535-svreg-tok-l10-6ep-s0-e5 | `j8yzcinv` | 0.1167 | 0.4020 | **0.2594** | 0.001 | 0.3180 | 0.6835 | **0.5008** | 50 |
| rm7535-svreg-tok-axes-l10-6ep-s0-e5 | `urpa6ys8` | 0.1390 | 0.3611 | **0.2501** | 0.01 | 0.3177 | 0.7775 | **0.5476** | 10 |

## Mean + std pooling (256 features): the leaderboard candidates

Sorted by linear + kNN.

| Encoder | Train run | Linear α | Linear ζ | **Linear** | λ | kNN α | kNN ζ | **kNN** | k |
|---|---|---|---|---|---|---|---|---|---|
| rm7535-final-twoscale-n025-s0-e29 | `p2liq23y` | 0.0331 | 0.2474 | **0.1402** | 1 | 0.0280 | 0.1986 | **0.1133** | 10 |
| rm7535-final-twoscale-u4-s0-e29 | `08zjw2cq` | 0.0153 | 0.2092 | **0.1123** | 0.01 | 0.0219 | 0.2807 | **0.1513** | 20 |
| rm7535-vicreg-s0-e1 | `miluvtza` | 0.0252 | 0.2244 | **0.1248** | 100 | 0.0317 | 0.2646 | **0.1482** | 10 |
| rm7535-svreg-pool-l1-6ep-s0-e5 | `xfv1t734` | 0.0281 | 0.2356 | **0.1318** | 100 | 0.0490 | 0.2457 | **0.1474** | 5 |
| rm7535-final-conjoint-b8-s0-e29 | `6pmh4n2q` | 0.0355 | 0.2594 | **0.1474** | 10 | 0.0317 | 0.2332 | **0.1325** | 10 |
| rm7535-final-twoscale-b16-6ep-s0-e5 | `yv66qvlh` | 0.0269 | 0.2869 | **0.1569** | 1 | 0.0235 | 0.2360 | **0.1297** | 10 |
| rm7535-final-svreg-clip-b16-6ep-s0-e5 | `nsxi3xk6` | 0.0298 | 0.2728 | **0.1513** | 0.001 | 0.0522 | 0.2259 | **0.1391** | 10 |
| rm7535-final-twoscale-s0-e29 | `72cntvej` | 0.0367 | 0.2964 | **0.1666** | 10 | 0.0243 | 0.2326 | **0.1285** | 5 |
| rm7535-final-twoscale-n0-s0-e29 | `oyaspbnq` | 0.0500 | 0.3050 | **0.1775** | 1 | 0.0285 | 0.2149 | **0.1217** | 10 |
| rm7535-final-twoscale-6ep-s0-e5 | `s2wecc4e` | 0.0267 | 0.2833 | **0.1550** | 10 | 0.0330 | 0.2583 | **0.1456** | 10 |
| randominit-seed42 |  | 0.0215 | 0.2407 | **0.1311** | 10 | 0.0255 | 0.3309 | **0.1782** | 10 |
| rm7535-vicreg-s0-e5 | `miluvtza` | 0.0445 | 0.2754 | **0.1600** | 10 | 0.0454 | 0.2630 | **0.1542** | 5 |
| rm7535-vicreg-s0-e9 | `miluvtza` | 0.0556 | 0.3345 | **0.1951** | 10 | 0.0551 | 0.2244 | **0.1397** | 10 |
| rm7535-vicreg-6ep-s0-e5 | `ndnq77sb` | 0.0357 | 0.2835 | **0.1596** | 10 | 0.0432 | 0.3112 | **0.1772** | 10 |
| rm7535-vicreg-s0-e3 | `miluvtza` | 0.0366 | 0.3046 | **0.1706** | 10 | 0.0431 | 0.2918 | **0.1675** | 10 |
| rm7535-final-byol-6ep-s0-e5 | `wlee9rp9` | 0.0280 | 0.2453 | **0.1367** | 0.1 | 0.0482 | 0.3833 | **0.2157** | 10 |
| rm7535-svreg-pool-t03-l10-6ep-s0-e5 | `3mu92tsx` | 0.0425 | 0.3378 | **0.1902** | 0.001 | 0.0301 | 0.3637 | **0.1969** | 10 |
| rm7535-final-aninfonce-pool-b16-6ep-s0-e5 | `h2nwnt0g` | 0.0692 | 0.3051 | **0.1871** | 0.01 | 0.0460 | 0.3555 | **0.2007** | 10 |
| rm7535-svreg-pool-l10-6ep-s0-e5 | `liwkcpkb` | 0.0293 | 0.3202 | **0.1747** | 0.001 | 0.0318 | 0.4029 | **0.2174** | 10 |
| rm7535-final-infonce-pool-b16-6ep-s0-e5 | `zuyx21yd` | 0.0743 | 0.3338 | **0.2040** | 0.01 | 0.0388 | 0.3519 | **0.1953** | 10 |
| rm7535-final-twoscale-b16-s0-e29 | `vumg9170` | 0.0395 | 0.3564 | **0.1980** | 10 | 0.0220 | 0.4168 | **0.2194** | 10 |
| rm7535-vicreg-s0-e15 | `miluvtza` | 0.0768 | 0.4041 | **0.2405** | 1 | 0.0823 | 0.2867 | **0.1845** | 10 |
| rm7535-svreg-both-l10-6ep-s0-e5 | `9qjnpv0q` | 0.0230 | 0.3095 | **0.1663** | 0.001 | 0.0614 | 0.4606 | **0.2610** | 10 |
| rm7535-svreg-pool-l100-6ep-s0-e5 | `d7k7x8ls` | 0.0189 | 0.3572 | **0.1880** | 0.001 | 0.0208 | 0.5481 | **0.2845** | 10 |
| rm7535-svreg-tok-l10-6ep-s0-e5 | `j8yzcinv` | 0.0628 | 0.3362 | **0.1995** | 0.1 | 0.1519 | 0.4271 | **0.2895** | 10 |
| rm7535-vicreg-s0-e29 | `miluvtza` | 0.1061 | 0.4071 | **0.2566** | 10 | 0.1264 | 0.3418 | **0.2341** | 20 |
| rm7535-svreg-both-axes-l10-6ep-s0-e5 | `awmw0yss` | 0.0658 | 0.3847 | **0.2253** | 0.001 | 0.0838 | 0.6817 | **0.3828** | 50 |
| rm7535-svreg-tok-axes-l10-6ep-s0-e5 | `urpa6ys8` | 0.0515 | 0.3001 | **0.1758** | 0.001 | 0.1846 | 0.7077 | **0.4462** | 50 |
| rm7535-final-vicreg-n0-s0-e29 | `8yaxrpud` | 0.1243 | 0.5144 | **0.3194** | 10 | 0.1230 | 0.5049 | **0.3140** | 10 |
| rm7535-svreg-pool-axes-l10-6ep-s0-e5 | `8b1hfc82` | 0.0705 | 0.4464 | **0.2585** | 0.01 | 0.0786 | 0.7180 | **0.3983** | 20 |

# Beyond the Canopy — Ghost Population Offline Evaluation Report

- **Generated (UTC):** `2026-12-21T20:07:46.156630+00:00`
- **Offline Verified:** `True` (Runtime: `6.936s`)
- **Zero-Leakage Check:** `PASS (0 BLIND labels used in training)`

## 1. Data Hygiene Summary
- Unique sites: `120` (`60` CAL / `60` BLIND)
- Unique surveys: `5760` (deduped `104` rows; `443` zero-minute outages preserved as `LLR = 0.0`)
- Orphan joins remaining: `0`

## 2. Strict 5-Fold GroupKFold Validation (60 CAL Sites)
| Model | ROC AUC | Brier Score | Log-Loss | 10-Bin ECE | Accuracy @0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Baseline | `0.8903` | `0.2915` | `1.1065` | `0.3443` | `0.545` |
| Static Bayes | `0.9555` | `0.0814` | `0.2639` | `0.0091` | `0.8875` |
| **Generative Royle-Link Dynamic HMM** | **`0.9783`** | **`0.0561`** | **`0.1864`** | **`0.0126`** | **`0.9221`** |

- **Local Extinction Validation (`W0=1 -> W3=0` on CAL):** `ROC-AUC = 0.9516`, `Recall = 0.8614`, `F1 = 0.722`, `Regional Trend MAE = 0.0109`

## 3. Regional Counterfactual Attribution (`CAL` vs `BLIND`)
| Split | Region | True Ecological Δ | Naive Observed Δ | Bias Gap | Extinctions | Ghosts | Phantom Booms |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BLIND | CENTRAL | `-0.1270` | `-0.0600` | `+0.0670` | 63 | 28 | 26 |
| BLIND | NORTH | `-0.1086` | `-0.1650` | `-0.0564` | 60 | 27 | 18 |
| BLIND | SOUTH | `-0.0418` | `+0.1150` | `+0.1568` | 41 | 15 | 51 |
| CAL | CENTRAL | `-0.0989` | `-0.0800` | `+0.0189` | 52 | 25 | 24 |
| CAL | NORTH | `-0.0659` | `-0.0650` | `+0.0009` | 52 | 34 | 15 |
| CAL | SOUTH | `-0.0071` | `+0.1450` | `+0.1521` | 36 | 16 | 54 |

## 4. Exact 0-1 MILP Field-Verification Plan (`BLIND` Pool, Budget <= 30, >= 2/Region)
- **Sites Selected:** `20` | **Total Cost:** `30 / 30` | **Regional Counts:** `{'CENTRAL': 4, 'NORTH': 8, 'SOUTH': 8}`
- **VoI Gain vs Random:** `+111.85%` | **VoI Gain vs Naive:** `+17.97%`

### 5-Way Strategy Ablation
| Strategy | Sites | Cost | Total VoI | Extinction Risk Covered | Ghost Sites Covered |
| :--- | :---: | :---: | :---: | :---: | :---: |
| milp_optimal_bias_corrected | 20 | 30 | `10.5937` | `108.4792` | 13 |
| greedy_voi_per_cost | 20 | 30 | `10.5937` | `108.4792` | 13 |
| uncertainty_only_milp | 19 | 30 | `10.1104` | `94.5669` | 14 |
| naive_decline_chaser | 18 | 30 | `8.9798` | `107.5814` | 11 |
| random_feasible_mean | 10.7 | 30.0 | `5.0007` | `54.8244` | 6.4 |

### Selected BLIND Sites Dispatch Table
| Site ID | Region | Cost | VoI Score | Primary Mission | Target Species | Recommended Protocol |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| SITE-113 | CENTRAL | 3 | `0.6706` | `VERIFY_EXTINCTION` | SP07(dual_audio_camera), SP04(camera), SP01(dual_audio_camera) | Deploy field team: verify habitat loss & deploy dual_audio_camera for SP07 (ground_mammal, wt=4) & SP04. |
| SITE-041 | CENTRAL | 1 | `0.5930` | `RECOVER_GHOST_POPULATION` | SP07(dual_audio_camera), SP09(camera), SP03(camera) | Deploy field team: replace degraded sensor hardware (W3 outage rate 25%) & re-survey SP07 (ground_mammal, wt=4) & SP09. |
| SITE-040 | CENTRAL | 1 | `0.5165` | `VERIFY_EXTINCTION` | SP09(camera), SP07(dual_audio_camera), SP08(audio) | Deploy field team: verify habitat loss & deploy camera for SP09 (nocturnal_mammal, wt=3) & SP07. |
| SITE-001 | CENTRAL | 2 | `0.4572` | `RECOVER_GHOST_POPULATION` | SP07(dual_audio_camera), SP01(dual_audio_camera), SP03(camera) | Deploy field team: restore survey effort (-14% effort shift) & re-survey SP07 (ground_mammal, wt=4) & SP01. |
| SITE-114 | NORTH | 1 | `0.7505` | `VERIFY_EXTINCTION` | SP01(dual_audio_camera), SP07(dual_audio_camera), SP04(camera) | Deploy field team: verify habitat loss & deploy dual_audio_camera for SP01 (canopy_bird, wt=3) & SP07. |
| SITE-062 | NORTH | 1 | `0.7011` | `VERIFY_EXTINCTION` | SP04(camera), SP07(dual_audio_camera), SP03(camera) | Deploy field team: verify habitat loss & deploy camera for SP04 (nocturnal_mammal, wt=4) & SP07. |
| SITE-039 | NORTH | 2 | `0.5820` | `VERIFY_EXTINCTION` | SP01(dual_audio_camera), SP04(camera), SP07(dual_audio_camera) | Deploy field team: verify habitat loss & deploy dual_audio_camera for SP01 (canopy_bird, wt=3) & SP04. |
| SITE-047 | NORTH | 2 | `0.5536` | `VERIFY_EXTINCTION` | SP07(dual_audio_camera), SP01(dual_audio_camera), SP03(camera) | Deploy field team: verify habitat loss & deploy dual_audio_camera for SP07 (ground_mammal, wt=4) & SP01. |
| SITE-026 | NORTH | 1 | `0.5363` | `RECOVER_GHOST_POPULATION` | SP09(camera), SP04(camera), SP07(dual_audio_camera) | Deploy field team: replace degraded sensor hardware (W3 outage rate 25%) & re-survey SP09 (nocturnal_mammal, wt=3) & SP04. |
| SITE-015 | NORTH | 2 | `0.5065` | `VERIFY_EXTINCTION` | SP04(camera), SP01(dual_audio_camera), SP03(camera) | Deploy field team: verify habitat loss & deploy camera for SP04 (nocturnal_mammal, wt=4) & SP01. |
| SITE-004 | NORTH | 1 | `0.4772` | `AUDIT_F2_PHANTOM_BIAS` | SP04(camera), SP01(dual_audio_camera), SP03(camera) | Deploy field team: audit/calibrate Firmware F2 false positives (33% F2) targeting SP04 (nocturnal_mammal, wt=4) & SP01. |
| SITE-077 | NORTH | 1 | `0.4004` | `RECOVER_GHOST_POPULATION` | SP04(camera), SP09(camera), SP08(audio) | Deploy field team: replace degraded sensor hardware (W3 outage rate 25%) & re-survey SP04 (nocturnal_mammal, wt=4) & SP09. |
| SITE-072 | SOUTH | 3 | `0.6598` | `VERIFY_EXTINCTION` | SP01(dual_audio_camera), SP04(camera), SP05(camera) | Deploy field team: verify habitat loss & deploy dual_audio_camera for SP01 (canopy_bird, wt=3) & SP04. |
| SITE-031 | SOUTH | 2 | `0.6236` | `VERIFY_EXTINCTION` | SP07(dual_audio_camera), SP08(audio), SP03(camera) | Deploy field team: verify habitat loss & deploy dual_audio_camera for SP07 (ground_mammal, wt=4) & SP08. |
| SITE-099 | SOUTH | 1 | `0.6010` | `RECOVER_GHOST_POPULATION` | SP07(dual_audio_camera), SP04(camera), SP01(dual_audio_camera) | Deploy field team: replace degraded sensor hardware (W3 outage rate 17%) & re-survey SP07 (ground_mammal, wt=4) & SP04. |
| SITE-088 | SOUTH | 1 | `0.4669` | `AUDIT_F2_PHANTOM_BIAS` | SP04(camera), SP08(audio), SP09(camera) | Deploy field team: audit/calibrate Firmware F2 false positives (100% F2) targeting SP04 (nocturnal_mammal, wt=4) & SP08. |
| SITE-096 | SOUTH | 1 | `0.4025` | `VERIFY_EXTINCTION` | SP04(camera), SP07(dual_audio_camera), SP03(camera) | Deploy field team: verify habitat loss & deploy camera for SP04 (nocturnal_mammal, wt=4) & SP07. |
| SITE-009 | SOUTH | 1 | `0.3791` | `AUDIT_F2_PHANTOM_BIAS` | SP04(camera), SP03(camera), SP09(camera) | Deploy field team: audit/calibrate Firmware F2 false positives (100% F2) targeting SP04 (nocturnal_mammal, wt=4) & SP03. |
| SITE-028 | SOUTH | 2 | `0.3778` | `AUDIT_F2_PHANTOM_BIAS` | SP09(camera), SP07(dual_audio_camera), SP03(camera) | Deploy field team: audit/calibrate Firmware F2 false positives (100% F2) targeting SP09 (nocturnal_mammal, wt=3) & SP07. |
| SITE-083 | SOUTH | 1 | `0.3383` | `AUDIT_F2_PHANTOM_BIAS` | SP07(dual_audio_camera), SP04(camera), SP09(camera) | Deploy field team: audit/calibrate Firmware F2 false positives (100% F2) targeting SP07 (ground_mammal, wt=4) & SP04. |

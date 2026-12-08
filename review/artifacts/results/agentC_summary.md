
### v2 default, per dataset

| group | n | CER (ws) mean/median | CER relaxed | CER order-free | WER | WER relaxed | BoW recall relaxed | BoW precision relaxed | BoW recall (no punct) | runtime s | mean line conf |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 / funsd | 20 | 0.125 / 0.091 | 0.123 / 0.090 | 0.216 / 0.186 | 0.349 / 0.310 | 0.346 / 0.308 | 0.721 / 0.740 | 0.760 / 0.789 | 0.749 / 0.774 | 16.273 / 16.511 | 0.825 / 0.841 |
| v2 / sroie | 20 | 0.255 / 0.237 | 0.035 / 0.028 | 0.091 / 0.085 | 0.408 / 0.409 | 0.126 / 0.106 | 0.907 / 0.923 | 0.904 / 0.921 | 0.932 / 0.955 | 9.801 / 8.603 | 0.900 / 0.913 |
| v2 / cord | 20 | 0.144 / 0.063 | 0.143 / 0.063 | 0.129 / 0.054 | 0.316 / 0.193 | 0.313 / 0.193 | 0.919 / 0.977 | 0.840 / 0.872 | 0.921 / 1.000 | 9.286 / 10.741 | 0.888 / 0.912 |
| v2 / doclaynet | 9 | 0.337 / 0.166 | 0.335 / 0.166 | 0.132 / 0.101 | 0.486 / 0.563 | 0.485 / 0.563 | 0.834 / 0.882 | 0.892 / 0.925 | 0.856 / 0.910 | 20.252 / 21.384 | 0.906 / 0.908 |
| v2 / bundled | 5 | 0.023 / 0.022 | 0.019 / 0.019 | 0.071 / 0.054 | 0.196 / 0.167 | 0.176 / 0.115 | 0.824 / 0.885 | 0.872 / 0.900 | 0.831 / 0.900 | 7.053 / 6.502 | 0.856 / 0.896 |
| v2 / all real (4 datasets) | 69 | 0.196 / 0.152 | 0.131 / 0.055 | 0.144 / 0.113 | 0.375 / 0.327 | 0.291 / 0.196 | 0.847 / 0.910 | 0.842 / 0.875 | 0.866 / 0.926 | 12.891 / 11.610 | 0.876 / 0.886 |

### variant comparison on the common subset (23 images)

| group | n | CER (ws) mean/median | CER relaxed | CER order-free | WER | WER relaxed | BoW recall relaxed | BoW precision relaxed | BoW recall (no punct) | runtime s | mean line conf |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 (subset) | 23 | 0.186 / 0.066 | 0.138 / 0.042 | 0.142 / 0.114 | 0.385 / 0.292 | 0.322 / 0.169 | 0.840 / 0.892 | 0.835 / 0.885 | 0.856 / 0.913 | 11.698 / 9.426 | 0.872 / 0.896 |
| v2_noscanner (subset) | 23 | 0.174 / 0.066 | 0.127 / 0.040 | 0.142 / 0.114 | 0.371 / 0.292 | 0.308 / 0.167 | 0.836 / 0.892 | 0.831 / 0.885 | 0.856 / 0.913 | 7.646 / 6.584 | 0.866 / 0.890 |
| v1 (subset) | 23 | 0.223 / 0.110 | 0.176 / 0.053 | 0.177 / 0.141 | 0.424 / 0.302 | 0.365 / 0.231 | 0.795 / 0.885 | 0.788 / 0.869 | 0.811 / 0.913 | 9.448 / 6.429 | 0.849 / 0.888 |
| v2 / funsd | 4 | 0.108 / 0.083 | 0.107 / 0.081 | 0.241 / 0.176 | 0.338 / 0.290 | 0.332 / 0.277 | 0.708 / 0.752 | 0.762 / 0.802 | 0.751 / 0.803 | 12.807 / 14.099 | 0.849 / 0.837 |
| v2 / sroie | 4 | 0.295 / 0.302 | 0.031 / 0.033 | 0.106 / 0.107 | 0.452 / 0.429 | 0.123 / 0.119 | 0.918 / 0.916 | 0.903 / 0.909 | 0.933 / 0.926 | 10.067 / 9.284 | 0.902 / 0.901 |
| v2 / cord | 6 | 0.186 / 0.112 | 0.186 / 0.112 | 0.170 / 0.109 | 0.470 / 0.261 | 0.470 / 0.261 | 0.871 / 0.979 | 0.770 / 0.851 | 0.868 / 0.979 | 7.603 / 6.524 | 0.864 / 0.908 |
| v2 / doclaynet | 4 | 0.357 / 0.337 | 0.354 / 0.332 | 0.124 / 0.126 | 0.473 / 0.437 | 0.471 / 0.436 | 0.867 / 0.875 | 0.890 / 0.908 | 0.898 / 0.916 | 24.168 / 23.898 | 0.896 / 0.895 |
| v2 / bundled | 5 | 0.023 / 0.022 | 0.019 / 0.019 | 0.071 / 0.054 | 0.196 / 0.167 | 0.176 / 0.115 | 0.824 / 0.885 | 0.872 / 0.900 | 0.831 / 0.900 | 7.053 / 6.502 | 0.856 / 0.896 |
| v2_noscanner / funsd | 4 | 0.108 / 0.083 | 0.107 / 0.081 | 0.241 / 0.176 | 0.338 / 0.290 | 0.332 / 0.277 | 0.708 / 0.752 | 0.762 / 0.802 | 0.751 / 0.803 | 9.023 / 8.742 | 0.849 / 0.837 |
| v2_noscanner / sroie | 4 | 0.295 / 0.302 | 0.031 / 0.033 | 0.106 / 0.107 | 0.452 / 0.429 | 0.123 / 0.119 | 0.918 / 0.916 | 0.903 / 0.909 | 0.933 / 0.926 | 6.928 / 6.928 | 0.902 / 0.901 |
| v2_noscanner / cord | 6 | 0.142 / 0.080 | 0.142 / 0.080 | 0.172 / 0.109 | 0.416 / 0.221 | 0.416 / 0.221 | 0.858 / 0.979 | 0.756 / 0.818 | 0.868 / 0.979 | 5.933 / 5.854 | 0.840 / 0.884 |
| v2_noscanner / doclaynet | 4 | 0.357 / 0.337 | 0.354 / 0.332 | 0.124 / 0.126 | 0.473 / 0.437 | 0.471 / 0.436 | 0.867 / 0.875 | 0.890 / 0.908 | 0.898 / 0.916 | 12.128 / 12.264 | 0.896 / 0.895 |
| v2_noscanner / bundled | 5 | 0.023 / 0.022 | 0.019 / 0.019 | 0.071 / 0.054 | 0.196 / 0.167 | 0.176 / 0.115 | 0.824 / 0.885 | 0.872 / 0.900 | 0.831 / 0.900 | 5.588 / 5.319 | 0.856 / 0.896 |
| v1 / funsd | 4 | 0.106 / 0.082 | 0.105 / 0.080 | 0.240 / 0.175 | 0.329 / 0.283 | 0.324 / 0.273 | 0.706 / 0.756 | 0.767 / 0.807 | 0.748 / 0.805 | 9.139 / 9.134 | 0.827 / 0.815 |
| v1 / sroie | 4 | 0.293 / 0.302 | 0.030 / 0.032 | 0.105 / 0.107 | 0.450 / 0.429 | 0.121 / 0.114 | 0.918 / 0.916 | 0.905 / 0.909 | 0.933 / 0.926 | 7.454 / 5.852 | 0.902 / 0.903 |
| v1 / cord | 6 | 0.186 / 0.112 | 0.186 / 0.112 | 0.170 / 0.109 | 0.470 / 0.261 | 0.470 / 0.261 | 0.871 / 0.979 | 0.770 / 0.851 | 0.868 / 0.979 | 7.324 / 5.540 | 0.863 / 0.908 |
| v1 / doclaynet | 4 | 0.357 / 0.337 | 0.354 / 0.332 | 0.124 / 0.126 | 0.473 / 0.437 | 0.471 / 0.436 | 0.867 / 0.875 | 0.890 / 0.908 | 0.898 / 0.916 | 17.670 / 16.822 | 0.896 / 0.895 |
| v1 / bundled | 5 | 0.197 / 0.039 | 0.197 / 0.039 | 0.235 / 0.130 | 0.383 / 0.300 | 0.383 / 0.300 | 0.617 / 0.700 | 0.650 / 0.700 | 0.625 / 0.700 | 7.264 / 5.657 | 0.771 / 0.776 |

Paired per-image relaxed CER differences on the subset:
- v2_noscanner - v2: mean -0.0115; v2_noscanner better on 1, worse on 1, equal on 21; biggest gains [(-0.3191489361702128, 'cord_test_035'), (0.0, 'cord_test_000'), (0.0, 'cord_test_025')]; biggest losses [(0.0, 'synthetic_photo_200004'), (0.0, 'turned_page'), (0.05555555555555555, 'cord_test_065')]
- v1 - v2: mean +0.0380; v1 better on 3, worse on 2, equal on 18; biggest gains [(-0.008123476848090977, 'funsd_test_15'), (-0.0050167224080267525, 'sroie_test_069'), (-0.0014869888475836437, 'funsd_test_00')]; biggest losses [(0.0, 'synthetic_photo_200004'), (0.07407407407407407, 'handwriting_note'), (0.8153846153846154, 'turned_page')]

### Worst 10 (v2, relaxed CER)

- doclaynet_test_4002: CER relaxed 0.732, order-free 0.165, WER relaxed 0.944, BoW R/P 0.892/0.804, lines 60 (GT 203), words 1003 (GT 904), turns 0, scanner used False
- doclaynet_test_3202: CER relaxed 0.684, order-free 0.048, WER relaxed 0.851, BoW R/P 0.936/0.961, lines 48 (GT 134), words 639 (GT 656), turns 0, scanner used False
- doclaynet_test_2802: CER relaxed 0.635, order-free 0.101, WER relaxed 0.785, BoW R/P 0.882/0.939, lines 51 (GT 133), words 622 (GT 662), turns 0, scanner used False
- doclaynet_test_3200: CER relaxed 0.601, order-free 0.181, WER relaxed 0.727, BoW R/P 0.787/0.891, lines 50 (GT 155), words 560 (GT 634), turns 0, scanner used False
- cord_test_080: CER relaxed 0.477, order-free 0.116, WER relaxed 0.667, BoW R/P 0.933/0.737, lines 11 (GT 7), words 19 (GT 15), turns 0, scanner used False
- cord_test_050: CER relaxed 0.474, order-free 0.557, WER relaxed 1.571, BoW R/P 0.500/0.241, lines 14 (GT 6), words 29 (GT 14), turns 0, scanner used False
- funsd_test_19: CER relaxed 0.394, order-free 0.507, WER relaxed 0.787, BoW R/P 0.532/0.441, lines 24 (GT 22), words 170 (GT 141), turns 0, scanner used False
- cord_test_035: CER relaxed 0.348, order-free 0.028, WER relaxed 0.522, BoW R/P 1.000/0.958, lines 11 (GT 7), words 24 (GT 23), turns 0, scanner used True
- cord_test_095: CER relaxed 0.344, order-free 0.128, WER relaxed 0.435, BoW R/P 0.957/0.846, lines 14 (GT 7), words 26 (GT 23), turns 0, scanner used False
- funsd_test_16: CER relaxed 0.285, order-free 0.296, WER relaxed 0.512, BoW R/P 0.612/0.651, lines 32 (GT 26), words 281 (GT 299), turns 0, scanner used False

### Violations

- v1 funsd_test_10: 1: ['line 18 has empty text']
- v1 funsd_test_15: 1: ['line 26 has empty text']
- v1 sroie_test_069: 1: ['line 1 has empty text']

### Errors


### Notes counts

{('v2', 'word has line=None (text'): 0, ('v2', 'images with notes'): 5, ('v2_noscanner', 'word has line=None (text'): 0, ('v2_noscanner', 'images with notes'): 2}

### Preprocessing / scanner

- v2: quarter_turns {0: 73, 1: 1}; flipped 1; scanner {(False, 'no page found'): 21, (False, 'the crop does not read better than the whole photo'): 43, (False, 'crop would lose text (96% of words inside)'): 1, (False, 'crop would lose text (77% of words inside)'): 1, (False, 'crop would lose text (53% of words inside)'): 1, (False, 'crop would lose text (88% of words inside)'): 2, (True, 'page found and all text inside'): 2, (False, 'crop would lose text (91% of words inside)'): 1, (False, 'crop would lose text (97% of words inside)'): 1, (False, 'crop would lose text (60% of words inside)'): 1}; handwritten lines 38/1692 in 19 images; low-conf lines 43; confirm_numbers lines 67; max RSS MB 2344.1
  turned images: [('turned_page', 1)]
  images with handwritten lines: ['funsd_test_00', 'funsd_test_03', 'funsd_test_05', 'funsd_test_06', 'funsd_test_07', 'funsd_test_08', 'funsd_test_12', 'funsd_test_15', 'funsd_test_19', 'sroie_test_000', 'sroie_test_069', 'sroie_test_104', 'sroie_test_121', 'sroie_test_156', 'sroie_test_277', 'sroie_test_329', 'cord_test_000', 'cord_test_045', 'handwriting_note']
- v2_noscanner: quarter_turns {0: 22, 1: 1}; flipped 1; scanner {(False, 'scanner stage disabled'): 23}; handwritten lines 12/485 in 7 images; low-conf lines 13; confirm_numbers lines 14; max RSS MB 2020.6
  turned images: [('turned_page', 1)]
  images with handwritten lines: ['funsd_test_00', 'funsd_test_05', 'funsd_test_15', 'sroie_test_000', 'sroie_test_069', 'cord_test_000', 'handwriting_note']
- v1: quarter_turns {None: 23}; flipped 0; scanner {(False, 'no page found'): 7, (False, 'the crop does not read better than the whole photo'): 9, (False, 'crop would lose text (96% of words inside)'): 1, (False, 'crop would lose text (77% of words inside)'): 1, (False, 'crop would lose text (97% of words inside)'): 1, (False, 'crop would lose text (60% of words inside)'): 1, (False, 'crop would lose text (88% of words inside)'): 1, (True, 'page found and all text inside'): 2}; handwritten lines 0/494 in 0 images; low-conf lines 0; confirm_numbers lines 0; max RSS MB 1720.1
  turned images: []
  images with handwritten lines: []

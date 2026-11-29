package tests

import w "../wotan/core"
import st "../wotan/stats"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:strconv"
import "core:strings"

// Linear mixed models of wotan/stats.
//
// - The dietox data (72 pigs weighed weekly; geepack, shipped with
//   statsmodels' tests): random intercept and random slope on Time, REML and
//   ML. They reproduce lme4's printed fits.
// - Expected values from an independent 50-digit mpmath implementation: the
//   marginal likelihood with a dense Cholesky of each group's covariance,
//   optimised by Newton steps to a gradient below 1e-22. Coefficients,
//   standard errors, scale, random-effects covariance, llf, AIC, BIC, random
//   effects and fitted values (relative 1e-9; the fits agree to 4e-14 except
//   random effects near 1e6, which carry the rounding of the intercept).
// - Generated designs (rebuilt here from an integer hash): unbalanced groups
//   near 1e6, two correlated random slopes, a slope without intercepts, a
//   variance on its boundary 0.
// - The DataFrame entry, prediction, the likelihood-ratio test, the summary,
//   and the conventions.

@(private = "file")
W_DIETOX_RI_REML := []f64 {
	15.723523069364756,
	6.942505005068894,
	0.7880537356202235,
	0.033387274230751905,
	11.366918544988245,
	40.39395237079588,
	-2404.775337139431,
	4817.550674278862,
	4836.5830522965725,
	-1.2130372282878823,
	0.8795513099658944,
	21.45299084614577,
	99.91313444015738,
}

@(private = "file")
W_DIETOX_RS_REML := []f64 {
	15.738650219167738,
	6.939014124345129,
	0.5501252461194892,
	0.07982539542517804,
	6.037450180251841,
	19.493452752671526,
	0.2938320791093181,
	0.2938320791093181,
	0.41606197699491393,
	-2217.0474591454836,
	4446.094918290967,
	4474.643485317533,
	-0.6289310428581001,
	-0.09080835286264798,
	-2.318894829951235,
	0.5071496636451,
	21.95792494779212,
	102.77372084509925,
}

@(private = "file")
W_DIETOX_RI_ML := []f64 {
	15.723517146294776,
	6.942506371931198,
	0.7829397023659665,
	0.03336610365046828,
	11.352510591558909,
	39.820972519050706,
	-2402.9324520974083,
	4813.8649041948165,
	4832.897282212528,
	-1.212676040872136,
	0.8792844291836254,
	21.453347477353837,
	99.91287803865278,
}

@(private = "file")
W_DIETOX_RS_ML := []f64 {
	15.738626463035912,
	6.939019606529397,
	0.5462930021937996,
	0.07926953009245112,
	6.037440185410501,
	19.190935938177862,
	0.2935684026138207,
	0.2935684026138207,
	0.409694958958997,
	-2215.7527930564966,
	4443.505586112993,
	4472.054153139559,
	-0.6287338048886256,
	-0.0908086909703884,
	-2.3093134150199575,
	0.5058250336881398,
	21.958103573706296,
	102.7674487306264,
}

@(private = "file")
W_A := []f64 {
	1000002.0199161512,
	0.507637867850243,
	-0.2999685428456808,
	0.1257053025809677,
	0.026746505137901982,
	0.02221666624890832,
	0.10793098401139763,
	0.2925189289425967,
	-68.94162222630774,
	147.8832444526155,
	161.77886191817313,
	-0.4681843699149704,
	0.8106712544479162,
	1000001.20540502,
	1000003.4687279783,
}

@(private = "file")
W_B := []f64 {
	0.9692619814499104,
	1.0730678373508222,
	-0.9343202995193746,
	0.29394512050028676,
	0.06414671626954563,
	0.10347360920006915,
	0.10644279220301248,
	0.11743051699091518,
	0.05070784279868986,
	0.09423562760002668,
	0.04373922507535458,
	-0.008294412707118838,
	0.04373922507535458,
	0.09593570859891772,
	-0.03522155511606498,
	-0.008294412707118838,
	-0.03522155511606498,
	0.013742480755427992,
	-36.059908669927715,
	94.11981733985543,
	128.01526535468452,
	0.15217534097869612,
	0.30547235133824957,
	-0.11080176022995901,
	-0.2640793625032691,
	0.0797885198136025,
	-0.0606917041379535,
	0.6552941895862685,
	0.6399984418593914,
}

@(private = "file")
W_C := []f64 {
	2.1396308208101127,
	0.7277402384049938,
	0.09754000250389744,
	0.19859200328673013,
	0.07292574118875556,
	0.0659103364074658,
	-17.608328819146077,
	43.216657638292155,
	52.32332211435638,
	0.0027605331003096984,
	0.012508781072328815,
	-1.1209992361657868,
	-1.9848138548230003,
}

@(private = "file")
W_D := []f64 {
	1.9,
	0.4,
	0.3886549003665686,
	0.20774478269463736,
	2.1578947368421053,
	1.3590393328784996e-71,
	-72.33364415476808,
	152.66728830953616,
	159.4228061259919,
	1.3614580950642135e-122,
	1.3614580950642135e-122,
	1.9,
	3.1,
}

// the dietox data (geepack, as shipped with statsmodels' tests): pig, week, weight
@(private = "file")
DIETOX := `4601 1 26.5  4601 2 27.59999  4601 3 36.5  4601 4 40.29999  4601 5 49.09998  4601 6 55.39999
4601 7 59.59998  4601 8 67.0  4601 9 76.59998  4601 10 86.5  4601 11 91.59998  4601 12 98.59998
4643 1 27.0  4643 2 31.79999  4643 3 39.0  4643 4 44.79999  4643 5 50.89999  4643 6 57.39999
4643 7 62.5  4643 8 71.69995  4643 9 78.19995  4643 10 85.79999  4643 11 91.79999  4643 12 100.19995
4756 1 17.0  4756 2 19.0  4756 3 23.59999  4756 4 30.0  4756 5 36.29999  4756 6 42.39999
4756 7 50.5  4756 8 57.59998  4756 9 66.59998  4756 10 74.19995  4756 11 83.0  4756 12 89.29999
4757 1 26.89999  4757 2 32.29999  4757 3 38.59998  4757 4 46.0  4757 5 57.79999  4757 6 58.59998
4757 7 65.89996  4757 8 71.19995  4757 9 79.39996  4757 10 81.0  4757 11 91.69995  4757 12 91.0
4854 1 29.0  4854 2 32.69998  4854 3 38.29999  4854 4 45.5  4854 5 48.59998  4854 6 56.0
4854 7 62.59998  4854 8 70.19995  4854 9 73.79999  4854 10 80.29999  4854 11 85.5  4854 12 93.09998
4856 1 32.0  4856 2 35.19998  4856 3 41.5  4856 4 47.69998  4856 5 53.79999  4856 6 61.59998
4856 7 70.0  4856 8 79.09998  4856 9 85.69995  4856 10 92.5  4856 11 101.09998  4856 12 109.0
5497 1 21.2  5497 2 25.79999  5497 3 29.39999  5497 4 36.79999  5497 5 43.19998  5497 6 51.09998
5497 7 59.29999  5497 8 66.0  5497 9 72.79999  5497 10 78.59998  5497 11 93.79999  5497 12 95.19995
5502 1 29.59999  5502 2 34.19998  5502 3 43.0  5502 4 50.0  5502 5 57.0  5502 6 63.5
5502 7 72.69995  5502 8 78.69995  5502 9 84.89996  5502 10 91.0  5502 11 96.39996  5502 12 100.19995
5524 1 22.39999  5524 2 25.2  5524 3 30.0  5524 4 36.5  5524 5 43.29999  5524 6 50.0
5524 7 58.09998  5524 8 63.0  5524 9 70.69995  5524 10 78.09998  5524 11 83.5  5528 1 24.0
5528 2 28.2  5528 3 35.29999  5528 4 42.69998  5528 5 48.19998  5528 6 53.19998  5528 7 64.79999
5528 8 71.5  5528 9 76.09998  5528 10 86.09998  5528 11 92.5  5581 1 27.0  5581 2 30.0
5581 3 37.79999  5581 4 43.29999  5581 5 51.5  5581 6 57.0  5581 7 63.69998  5581 8 70.5
5581 9 80.39996  5581 10 92.0  5581 11 100.0  5581 12 106.09998  5850 1 22.79999  5850 2 27.0
5850 3 33.89999  5850 4 37.69998  5850 5 41.39999  5850 6 48.19998  5850 7 53.69998  5850 8 62.59998
5850 9 70.39996  5850 10 78.5  5850 11 85.89996  5850 12 94.0  5852 1 23.79999  5852 2 30.0
5852 3 37.09998  5852 4 43.19998  5852 5 50.39999  5852 6 60.19998  5852 7 67.0  5852 8 75.0
5852 9 82.39996  5852 10 91.19995  5852 11 101.79999  5852 12 109.59998  6058 1 27.39999  6058 2 32.19998
6058 3 37.89999  6058 4 45.89999  6058 5 51.19998  6058 6 57.09998  6058 7 69.0  6058 8 76.79999
6058 9 83.09998  6058 10 91.59998  6058 11 100.5  6058 12 105.29999  6207 1 27.09999  6207 2 30.29999
6207 3 38.19998  6207 4 43.19998  6207 5 52.5  6207 6 59.0  6207 7 67.29999  6207 8 74.19995
6207 9 81.19995  6207 10 87.5  6207 11 94.39996  6207 12 101.39996  6211 1 24.5  6211 2 31.59999
6211 3 37.39999  6211 4 46.39999  6211 5 53.59998  6211 6 61.19998  6211 7 70.09998  6211 8 77.5
6211 9 86.19995  6211 10 89.19995  6211 11 96.89996  6211 12 104.5  6284 1 23.09999  6284 2 26.0
6284 3 30.09999  6284 4 40.69998  6284 5 46.59998  6284 6 52.09998  6284 7 60.5  6284 8 73.5
6284 9 77.29999  6284 10 86.89996  6284 11 90.0  6284 12 96.39996  6287 1 21.5  6287 2 24.59999
6287 3 28.5  6287 4 39.09998  6287 5 45.29999  6287 6 53.0  6287 7 59.59998  6287 8 69.5
6287 9 75.19995  6287 10 84.89996  6287 11 93.39996  6287 12 99.29999  6433 1 32.19998  6433 2 36.39999
6433 3 41.79999  6433 4 48.19998  6433 5 55.89999  6433 6 60.09998  6433 7 68.5  6433 8 77.79999
6433 9 86.39996  6433 10 96.69995  6433 11 111.09998  6433 12 115.39996  6910 1 24.2  6910 2 29.2
6910 3 36.19998  6910 4 43.09998  6910 5 49.19998  6910 6 57.0  6910 7 63.0  6910 8 70.89996
6910 9 80.0  6910 10 87.19995  6910 11 94.69995  6910 12 100.59998  6912 1 24.5  6912 2 28.39999
6912 3 35.0  6912 4 41.89999  6912 5 49.0  6912 6 55.59998  6912 7 64.09998  6912 8 71.19995
6912 9 80.5  6912 10 90.19995  6912 11 98.89996  6912 12 103.79999  8195 1 25.29999  8195 2 31.59999
8195 3 34.0  8195 4 35.19998  8195 5 37.29999  8195 6 40.79999  8195 7 47.69998  8195 8 57.0
8195 9 64.59998  8195 10 71.19995  8195 11 80.5  8195 12 85.89996  8271 1 24.0  8271 2 28.89999
8271 3 35.79999  8271 4 44.0  8271 5 47.5  8271 6 56.39999  8271 7 63.69998  8271 8 70.29999
8271 9 78.0  8271 10 89.19995  8271 11 96.29999  8271 12 99.79999  4602 1 28.29999  4602 2 30.09999
4602 3 38.29999  4602 4 44.5  4602 5 51.59998  4602 6 57.59998  4602 7 65.0  4602 8 73.0
4602 9 82.29999  4602 10 91.0  4602 11 99.69995  4602 12 106.69995  4605 1 31.5  4605 2 34.79999
4605 3 40.69998  4605 4 47.69998  4605 5 55.89999  4605 6 62.19998  4605 7 70.69995  4605 8 78.0
4605 9 86.19995  4605 10 94.69995  4605 11 102.0  4605 12 109.19995  4645 1 27.7  4645 2 33.59998
4645 3 44.0  4645 4 46.69998  4645 5 54.79999  4645 6 61.0  4645 7 69.79999  4645 8 76.0
4645 9 83.59998  4645 10 88.19995  4645 11 96.79999  4645 12 102.29999  4759 1 22.59999  4759 2 28.5
4759 3 32.69998  4759 4 39.89999  4759 5 47.59998  4759 6 53.79999  4759 7 63.0  4759 8 67.19995
4759 9 74.09998  4759 10 80.0  4759 11 89.39996  4759 12 93.5  4813 1 27.29999  4813 2 32.39999
4813 3 38.29999  4813 4 45.79999  4813 5 53.79999  4813 6 60.0  4813 7 68.69995  4813 8 75.79999
4813 9 80.79999  4813 10 86.79999  4813 11 91.39996  4813 12 99.79999  4814 1 26.2  4814 2 31.09999
4814 3 34.59998  4814 4 41.19998  4814 5 49.19998  4814 6 55.59998  4814 7 62.59998  4814 8 72.09998
4814 9 77.5  4814 10 83.79999  4814 11 93.39996  4814 12 98.39996  4858 1 28.0  4858 2 31.2
4858 3 38.79999  4858 4 44.69998  4858 5 53.59998  4858 6 59.19998  4858 7 67.09998  4858 8 76.39996
4858 9 83.79999  4858 10 71.59998  4858 11 97.39996  4858 12 107.09998  5392 1 24.59999  5392 2 25.79999
5392 3 28.59999  5392 4 30.39999  5392 5 36.09998  5392 6 36.09998  5392 7 49.29999  5392 8 57.89999
5392 9 63.0  5392 10 75.69995  5392 11 81.39996  5392 12 88.69995  5500 1 17.0  5500 2 19.0
5500 3 23.0  5500 4 29.39999  5500 5 34.59998  5500 6 40.59998  5500 7 46.59998  5500 8 54.0
5500 9 62.5  5500 10 70.0  5500 11 78.29999  5500 12 83.19995  5862 1 22.0  5862 2 25.79999
5862 3 29.2  5862 4 35.79999  5862 5 41.09998  5862 6 50.0  5862 7 55.19998  5862 8 62.19998
5862 9 69.79999  5862 10 76.39996  5862 11 83.19995  5862 12 93.19995  5865 1 22.0  5865 2 27.0
5865 3 32.89999  5865 4 38.0  5865 5 46.19998  5865 6 53.5  5865 7 58.59998  5865 8 68.19995
5865 9 71.0  5865 10 80.79999  5865 11 84.5  5865 12 90.0  6055 1 26.2  6055 2 30.39999
6055 3 37.39999  6055 4 43.0  6055 5 49.5  6055 6 55.09998  6055 7 64.19995  6055 8 75.59998
6055 9 83.29999  6055 10 87.39996  6055 11 94.69995  6055 12 98.39996  6208 1 26.79999  6208 2 31.09999
6208 3 37.79999  6208 4 44.59998  6208 5 50.5  6208 6 58.29999  6208 7 68.29999  6208 8 75.09998
6208 9 84.39996  6208 10 87.29999  6208 11 96.39996  6208 12 104.39996  6288 1 24.09999  6288 2 28.09999
6288 3 32.5  6288 4 40.59998  6288 5 46.0  6288 6 53.79999  6288 7 61.19998  6288 8 71.89996
6288 9 79.5  6288 10 87.39996  6288 11 93.29999  6288 12 101.59998  6432 1 25.09999  6432 2 23.2
6432 3 28.89999  6432 4 36.79999  6432 5 44.19998  6432 6 52.79999  6432 7 62.19998  6432 8 69.39996
6432 9 78.09998  6432 10 88.79999  6432 11 102.39996  6432 12 106.79999  6909 1 24.7  6909 2 28.89999
6909 3 34.59998  6909 4 42.19998  6909 5 48.19998  6909 6 54.39999  6909 7 62.5  6909 8 69.79999
6909 9 78.59998  6909 10 87.0  6909 11 96.39996  6909 12 103.19995  8049 1 22.0  8049 2 26.59999
8049 3 33.09998  8049 4 38.39999  8049 5 46.59998  8049 6 52.29999  8049 7 61.5  8049 8 69.29999
8049 9 74.19995  8049 10 80.19995  8049 11 87.19995  8049 12 94.79999  8051 1 30.59999  8051 2 37.59998
8051 3 42.79999  8051 4 47.39999  8051 5 56.59998  8051 6 62.39999  8051 7 71.79999  8051 8 78.0
8051 9 86.79999  8051 10 94.19995  8051 11 101.89996  8051 12 112.5  8141 1 24.2  8141 2 25.39999
8141 3 30.7  8141 4 35.59998  8141 5 42.79999  8141 6 49.5  8141 7 57.19998  8141 8 65.59998
8141 9 72.39996  8141 10 81.19995  8141 11 85.19995  8141 12 90.19995  8142 1 25.2  8142 2 29.79999
8142 3 35.69998  8142 4 42.0  8142 5 50.0  8142 6 55.89999  8142 7 63.5  8142 8 70.0
8142 9 79.5  8142 10 83.59998  8142 11 89.39996  8142 12 98.5  8144 1 23.5  8144 2 25.89999
8144 3 32.19998  8144 4 32.39999  8144 5 29.79999  8144 6 32.79999  8144 7 41.0  8144 8 50.0
8144 9 56.89999  8144 10 64.79999  8144 11 72.09998  8144 12 81.39996  8191 1 26.59999  8191 2 33.0
8191 3 38.19998  8191 4 46.39999  8191 5 53.19998  8191 6 59.59998  8191 7 66.19995  8191 8 72.59998
8191 9 80.09998  8191 10 89.0  8191 11 97.69995  8191 12 103.0  8193 1 29.29999  8193 2 34.0
8193 3 39.0  8193 4 45.39999  8193 5 51.79999  8193 6 58.79999  8193 7 62.59998  8193 8 71.59998
8193 9 76.69995  8193 10 81.69995  8193 11 86.39996  8193 12 92.09998  8273 1 25.0  8273 2 30.09999
8273 3 37.09998  8273 4 46.0  8273 5 53.59998  8273 6 61.09998  8273 7 69.0  8273 8 78.19995
8273 9 87.09998  8273 10 94.39996  8273 11 102.5  8273 12 107.5  8437 1 27.0  8437 2 30.0
8437 3 35.39999  8437 4 41.0  8437 5 48.59998  8437 6 56.39999  8437 7 63.0  8437 8 75.5
8437 9 77.79999  8437 10 85.79999  8437 11 95.0  8437 12 101.39996  4603 1 27.59999  4603 2 30.59999
4603 3 38.69998  4603 4 47.19998  4603 5 54.09998  4603 6 61.5  4603 7 68.5  4603 8 75.19995
4603 9 81.69995  4603 10 90.19995  4603 11 98.39996  4603 12 105.39996  4641 1 27.09999  4641 2 33.0
4641 3 42.5  4641 4 50.09998  4641 5 56.5  4641 6 63.0  4641 7 72.5  4641 8 80.5
4641 9 92.0  4641 10 100.0  4641 11 108.39996  4641 12 117.0  4760 1 15.0  4760 2 19.39999
4760 3 21.39999  4760 4 25.29999  4760 5 31.89999  4760 6 37.59998  4760 7 43.69998  4760 8 48.89999
4760 9 53.69998  4760 10 59.29999  4760 11 64.89996  4760 12 65.79999  4815 1 24.89999  4815 2 29.7
4815 3 33.79999  4815 4 38.79999  4815 5 48.29999  4815 6 52.89999  4815 7 65.0  4815 8 70.39996
4815 9 76.79999  4815 10 83.29999  4815 11 95.0  4815 12 102.69995  4817 1 24.59999  4817 2 28.0
4817 3 34.59998  4817 4 41.5  4817 5 49.69998  4817 6 56.5  4817 7 66.89996  4817 8 75.79999
4817 9 84.59998  4817 10 91.0  4817 11 98.79999  4817 12 107.19995  4857 1 26.0  4857 2 34.5
4857 3 40.39999  4857 4 45.0  4857 5 53.5  4857 6 60.19998  4857 7 68.59998  4857 8 73.39996
4857 9 78.5  4857 10 86.0  4857 11 90.59998  4857 12 97.19995  5389 1 24.29999  5389 2 28.39999
5389 3 36.0  5389 4 40.29999  5389 5 46.19998  5389 6 51.89999  5389 7 58.09998  5389 8 62.59998
5389 9 68.19995  5389 10 78.39996  5389 11 87.5  5389 12 90.39996  5501 1 30.0  5501 2 34.69998
5501 3 42.79999  5501 4 48.39999  5501 5 53.29999  5501 6 60.0  5501 7 71.09998  5501 8 77.39996
5501 9 86.0  5501 10 94.5  5501 11 102.0  5501 12 104.59998  5527 1 26.59999  5527 2 28.2
5527 3 38.39999  5527 4 45.79999  5527 5 54.89999  5527 6 60.09998  5527 7 56.89999  5527 8 64.89996
5527 9 74.0  5527 10 81.89996  5527 11 90.89996  5578 1 27.09999  5578 2 34.69998  5578 3 40.69998
5578 4 47.59998  5578 5 56.5  5578 6 64.0  5578 7 72.29999  5578 8 82.0  5578 9 88.0
5578 10 95.09998  5578 11 104.0  5578 12 105.69995  5582 1 29.5  5582 2 31.39999  5582 3 39.39999
5582 4 44.79999  5582 5 50.29999  5582 6 57.0  5582 7 65.59998  5582 8 72.39996  5582 9 80.19995
5582 10 90.39996  5582 11 95.0  5582 12 99.09998  5851 1 22.29999  5851 2 24.7  5851 3 30.39999
5851 4 36.89999  5851 5 44.09998  5851 6 52.79999  5851 7 60.29999  5851 8 67.79999  5851 9 75.39996
5851 10 87.59998  5851 11 93.0  5851 12 101.39996  5866 1 22.0  5866 2 24.79999  5866 3 30.0
5866 4 35.79999  5866 5 42.29999  5866 6 50.89999  5866 7 57.79999  5866 8 64.79999  5866 9 71.79999
5866 10 75.0  5866 11 83.79999  5866 12 92.09998  6056 1 32.5  6056 2 38.79999  6056 3 47.79999
6056 4 54.5  6056 5 63.0  6056 6 70.09998  6056 7 76.59998  6056 8 86.19995  6056 9 95.79999
6056 10 101.39996  6056 11 112.29999  6056 12 112.0  6057 1 27.0  6057 2 32.39999  6057 3 38.19998
6057 4 44.69998  6057 5 53.19998  6057 6 62.39999  6057 7 70.5  6057 8 72.79999  6057 9 86.59998
6057 10 93.29999  6057 11 103.0  6057 12 104.19995  6430 1 34.19998  6430 2 42.09998  6430 3 50.09998
6430 4 57.59998  6430 5 62.29999  6430 6 66.0  6430 7 76.09998  6430 8 81.5  6430 9 84.29999
6430 10 97.89996  6430 11 108.59998  6430 12 109.0  8050 1 26.79999  8050 2 33.59998  8050 3 42.09998
8050 4 47.89999  8050 5 56.19998  8050 6 63.39999  8050 7 71.79999  8050 8 80.0  8050 9 87.59998
8050 10 94.89996  8050 11 101.0  8050 12 112.0  8053 1 21.89999  8053 2 26.79999  8053 3 34.69998
8053 4 41.29999  8053 5 48.69998  8053 6 57.89999  8053 7 65.39996  8053 8 71.29999  8053 9 80.59998
8053 10 88.39996  8053 11 96.29999  8053 12 103.5  8139 1 24.0  8139 2 26.79999  8139 3 33.0
8139 4 39.09998  8139 5 46.39999  8139 6 54.0  8139 7 61.59998  8139 8 68.79999  8139 9 72.19995
8139 10 77.19995  8139 11 83.79999  8139 12 90.79999  8192 1 35.39999  8192 2 42.29999  8192 3 49.5
8192 4 58.69998  8192 5 66.59998  8192 6 71.39996  8192 7 78.79999  8192 8 85.5  8192 9 91.29999
8192 10 97.79999  8192 11 108.0  8192 12 113.0  8269 1 22.09999  8269 2 26.29999  8269 3 33.29999
8269 4 38.0  8269 5 39.59998  8269 6 41.39999  8269 7 46.29999  8269 8 52.39999  8269 9 59.39999
8269 10 66.69995  8269 11 73.89996  8269 12 76.79999  8270 1 23.7  8270 2 28.79999  8270 3 35.09998
8270 4 43.0  8270 5 49.09998  8270 6 58.79999  8270 7 65.39996  8270 8 68.5  8270 9 79.0
8270 10 90.69995  8270 11 98.0  8270 12 104.0  8439 1 27.29999  8439 2 31.2  8439 3 37.0
8439 4 43.89999  8439 5 49.79999  8439 6 57.19998  8439 7 65.19995  8439 8 73.19995  8439 9 78.79999
8439 10 87.39996  8439 11 95.0  8439 12 100.5  8442 1 25.7  8442 2 28.7  8442 3 33.39999
8442 4 40.0  8442 5 46.69998  8442 6 56.59998  8442 7 65.19995  8442 8 73.19995  8442 9 81.69995
8442 10 90.29999  8442 11 96.0  8442 12 103.5`

@(private = "file")
_Dietox :: struct {
	weight, time: []f64,
	pig:          []int,
}

@(private = "file")
_dietox :: proc() -> (d: _Dietox) {
	f := strings.fields(DIETOX, context.temp_allocator)
	n := len(f) / 3
	d.weight = make([]f64, n, context.temp_allocator)
	d.time = make([]f64, n, context.temp_allocator)
	d.pig = make([]int, n, context.temp_allocator)
	for i in 0 ..< n {
		d.pig[i], _ = strconv.parse_int(f[3 * i])
		d.time[i], _ = strconv.parse_f64(f[3 * i + 1])
		d.weight[i], _ = strconv.parse_f64(f[3 * i + 2])
	}
	return d
}

// deterministic data from an integer hash (the references were computed on
// the same values)
@(private = "file")
_u :: proc(k: int) -> f64 {return f64((k * 2654435761) % 4294967296) / 4294967296 - 0.5}

@(private = "file")
_e :: proc(k: int) -> f64 {return _u(3 * k) + _u(3 * k + 1) + _u(3 * k + 2)}

@(private = "file")
_Gen :: struct {
	y: [dynamic]f64,
	x: [4][dynamic]f64,
	g: [dynamic]int,
}

@(private = "file")
_gen_a :: proc() -> (d: _Gen) {
	d.y = make([dynamic]f64, context.temp_allocator)
	for &c in d.x {c = make([dynamic]f64, context.temp_allocator)}
	d.g = make([dynamic]int, context.temp_allocator)
	i := 0
	for gg in 0 ..< 20 {
		b := 1.5 * _e(5000 + gg)
		for _ in 0 ..< 2 + (gg * 7) % 9 {
			x1, x2 := 4 * _u(1000 + i), f64(i % 5 - 2)
			append(&d.y, 1e6 + 2 + 0.5 * x1 - 0.3 * x2 + b + _e(i))
			append(&d.x[0], x1)
			append(&d.x[1], x2)
			append(&d.g, (gg * 37) % 101 - 50)
			i += 1
		}
	}
	return d
}

@(private = "file")
_gen_b :: proc() -> (d: _Gen) {
	d.y = make([dynamic]f64, context.temp_allocator)
	for &c in d.x {c = make([dynamic]f64, context.temp_allocator)}
	d.g = make([dynamic]int, context.temp_allocator)
	i := 0
	for gg in 0 ..< 25 {
		b0 := _e(6000 + gg)
		b1 := 0.5 * _e(7000 + gg) + 0.3 * b0
		b2 := 0.3 * _e(8000 + gg)
		for _ in 0 ..< 5 + gg % 4 {
			x1, x2, x3 := 2 * _u(2000 + i), 2 * _u(3000 + i), _u(4000 + i)
			append(&d.y, 1 + x1 - x2 + 0.5 * x3 + b0 + b1 * x1 + b2 * x2 + 0.7 * _e(i))
			append(&d.x[0], x1)
			append(&d.x[1], x2)
			append(&d.x[2], x3)
			append(&d.g, gg)
			i += 1
		}
	}
	return d
}

@(private = "file")
_gen_c :: proc() -> (d: _Gen) {
	d.y = make([dynamic]f64, context.temp_allocator)
	for &c in d.x {c = make([dynamic]f64, context.temp_allocator)}
	d.g = make([dynamic]int, context.temp_allocator)
	i := 0
	for gg in 0 ..< 12 {
		b := 0.8 * _e(9000 + gg)
		for _ in 0 ..< 6 {
			x1, x2 := 3 * _u(10000 + i), _u(11000 + i)
			append(&d.y, 2 * x1 + x2 + b * x1 + _e(i))
			append(&d.x[0], x1)
			append(&d.x[1], x2)
			append(&d.g, gg)
			i += 1
		}
	}
	return d
}

@(private = "file")
_gen_d :: proc() -> (d: _Gen) {
	d.y = make([dynamic]f64, context.temp_allocator)
	for &c in d.x {c = make([dynamic]f64, context.temp_allocator)}
	d.g = make([dynamic]int, context.temp_allocator)
	dev := [4]f64{1, -1, 2, -2}
	for gg in 0 ..< 10 {
		for j in 0 ..< 4 {
			append(&d.y, 1 + f64(j) + dev[j])
			append(&d.x[0], f64(j))
			append(&d.g, gg)
		}
	}
	return d
}

// worst relative error of a fit against an expected layout: params, std
// errors, scale, the random-effects covariance, llf, aic, bic, the random
// effects of the first and the last group, the first and the last fitted
// value. Parameters are measured against max(|value|, standard error), the
// covariance against the product of the standard deviations, random effects
// against their standard deviation, fitted values against max(|value|, sigma).
@(private = "file")
_mx_err :: proc(r: st.Mixed_Result, ok: bool, want: []f64) -> f64 {
	if !ok {return math.inf_f64(1)}
	p, q := len(r.params), len(r.random_names)
	if len(want) != 2 * p + 1 + q * q + 3 + 2 * q + 2 {return math.inf_f64(1)}
	worst := 0.0
	rel :: proc(worst: ^f64, got, want, scale: f64) {worst^ = max(worst^, abs(got - want) / scale)}
	for j in 0 ..< p {
		se := want[p + j]
		rel(&worst, r.params[j], want[j], max(abs(want[j]), se))
		rel(&worst, r.std_errors[j], se, se)
	}
	k := 2 * p
	scale := want[k]
	rel(&worst, r.scale, scale, scale)
	k += 1
	sd := make([]f64, q, context.temp_allocator)
	for a in 0 ..< q {sd[a] = math.sqrt(max(want[k + a * q + a], 0))}
	for a in 0 ..< q {
		for b in 0 ..< q {
			rel(
				&worst,
				r.cov_random[a * q + b],
				want[k + a * q + b],
				max(sd[a] * sd[b], 1e-6 * scale),
			)
		}
	}
	k += q * q
	rel(&worst, r.log_likelihood, want[k], abs(want[k]))
	rel(&worst, r.aic, want[k + 1], abs(want[k + 1]))
	rel(&worst, r.bic, want[k + 2], abs(want[k + 2]))
	k += 3
	last := (r.n_groups - 1) * q
	for a in 0 ..< q {
		s := max(sd[a], 1e-3 * math.sqrt(scale))
		rel(&worst, r.random_effects[a], want[k + a], s)
		rel(&worst, r.random_effects[last + a], want[k + q + a], s)
	}
	k += 2 * q
	sig := math.sqrt(scale)
	rel(&worst, r.fitted[0], want[k], max(abs(want[k]), sig))
	rel(&worst, r.fitted[r.n - 1], want[k + 1], max(abs(want[k + 1]), sig))
	return worst
}

@(private = "file")
_MTally :: struct {
	worst: f64,
	name:  string,
}

@(private = "file")
_mnote :: proc(t: ^_MTally, err: f64, name: string) {
	if !(err <= t.worst) {
		t.worst = err
		t.name = name
	}
}

stats_mixed_test :: proc(allocator: mem.Allocator) {
	seed_test(#procedure)
	fmt.println("\n=== Linear mixed models ===")
	context.allocator = allocator
	passed, total := 0, 0
	expect :: proc(passed, total: ^int, ok: bool, name: string) {
		total^ += 1
		if ok {passed^ += 1}
		fmt.printf("%s %s\n", "OK  " if ok else "FAIL", name)
	}
	report :: proc(passed, total: ^int, t: _MTally, tol: f64, what: string) {
		bad := !(t.worst <= tol)
		expect(
			passed,
			total,
			!bad,
			fmt.tprintf(
				"%s (worst %.1e%s%s)",
				what,
				t.worst,
				", " if bad else "",
				t.name if bad else "",
			),
		)
	}
	ta := context.temp_allocator
	dx := _dietox()
	time_ := [][]f64{dx.time}
	tname := []string{"Time"}

	// 1. dietox: lme4's published fits and the 50-digit references
	{
		t: _MTally
		r, ok := st.mixed_lm(dx.weight, time_, tname, dx.pig, allocator = ta)
		_mnote(&t, _mx_err(r, ok, W_DIETOX_RI_REML), "random intercept, REML")
		// lmer(Weight ~ Time + (1 | Pig), dietox) and (1 + Time | Pig), as printed
		// by R (bobyqa's optimum: the covariance agrees to 2e-7)
		r_ok :=
			ok &&
			abs(r.params[0] - 15.723523) < 1e-6 &&
			abs(r.std_errors[1] - 0.03338727) < 1e-8 &&
			abs(r.cov_random[0] - 40.39395) < 1e-5 &&
			abs(r.log_likelihood - -2404.775) < 1e-3
		r, ok = st.mixed_lm(dx.weight, time_, tname, dx.pig, time_, tname, allocator = ta)
		_mnote(&t, _mx_err(r, ok, W_DIETOX_RS_REML), "random slope, REML")
		r_ok =
			r_ok &&
			ok &&
			abs(r.params[1] - 6.939014) < 1e-6 &&
			abs(r.std_errors[0] - 0.5501253) < 1e-7 &&
			abs(r.cov_random[1] - 0.2938323) < 1e-6 &&
			abs(r.log_likelihood - -2217.047) < 1e-3
		r, ok = st.mixed_lm(
			dx.weight,
			time_,
			tname,
			dx.pig,
			options = {method = .ML},
			allocator = ta,
		)
		_mnote(&t, _mx_err(r, ok, W_DIETOX_RI_ML), "random intercept, ML")
		r, ok = st.mixed_lm(
			dx.weight,
			time_,
			tname,
			dx.pig,
			time_,
			tname,
			{method = .ML},
			allocator = ta,
		)
		_mnote(&t, _mx_err(r, ok, W_DIETOX_RS_ML), "random slope, ML")
		report(
			&passed,
			&total,
			t,
			1e-9,
			"dietox (72 pigs, 861 weights): random intercept and random slope, REML and ML, against 50-digit fits: coefficients, standard errors, scale, random-effects covariance, llf, AIC, BIC, random effects, fitted values",
		)
		expect(&passed, &total, r_ok, "dietox reproduces lme4's printed REML fits")
	}

	// 2. generated designs
	{
		t: _MTally
		a := _gen_a()
		r, ok := st.mixed_lm(a.y[:], {a.x[0][:], a.x[1][:]}, {"x1", "x2"}, a.g[:], allocator = ta)
		_mnote(&t, _mx_err(r, ok, W_A), "unbalanced, near 1e6")
		ids_ok := ok && r.n_groups == 20 && r.group_ids[0] == -50 && r.group_names[0] == "-50"
		b := _gen_b()
		r, ok = st.mixed_lm(
			b.y[:],
			{b.x[0][:], b.x[1][:], b.x[2][:]},
			{"x1", "x2", "x3"},
			b.g[:],
			{b.x[0][:], b.x[1][:]},
			{"x1", "x2"},
			allocator = ta,
		)
		_mnote(&t, _mx_err(r, ok, W_B), "intercept and two slopes")
		c := _gen_c()
		r, ok = st.mixed_lm(
			c.y[:],
			{c.x[0][:], c.x[1][:]},
			{"x1", "x2"},
			c.g[:],
			{c.x[0][:]},
			{"x1"},
			{method = .ML, no_intercept = true, no_random_intercept = true},
			allocator = ta,
		)
		_mnote(&t, _mx_err(r, ok, W_C), "random slope only, no intercept, ML")
		d := _gen_d()
		r, ok = st.mixed_lm(d.y[:], {d.x[0][:]}, {"x"}, d.g[:], allocator = ta)
		_mnote(&t, _mx_err(r, ok, W_D), "identical groups")
		bound_ok := ok && r.cov_random[0] == 0 && r.converged
		report(
			&passed,
			&total,
			t,
			1e-9,
			"generated designs against 50-digit fits: unbalanced groups near 1e6 with ids not 0..G-1, an intercept with two correlated random slopes, a random slope without intercepts (ML), identical groups (variance 0)",
		)
		expect(
			&passed,
			&total,
			ids_ok && bound_ok,
			"group ids sorted with their names; a variance on the boundary is 0 and the fit converged",
		)
	}

	// 3. DataFrame input, prediction, likelihood-ratio test, summary
	{
		df := w.dataframe_new()
		defer w.destroy_dataframe(&df)
		n := len(dx.weight)
		wc := w.column_new("Weight", .Float, n + 1)
		tc := w.column_new("Time", .Float, n + 1)
		pc := w.column_new("Pig", .Int, n + 1)
		cu := make([]string, n + 1, ta)
		for i in 0 ..< n {
			w.append_float(&wc, dx.weight[i])
			w.append_float(&tc, dx.time[i])
			w.append_int(&pc, dx.pig[i])
			cu[i] = "low" if dx.pig[i] % 3 == 0 else "high"
		}
		w.append_null(&wc)
		w.append_float(&tc, 1)
		w.append_int(&pc, 1)
		cu[n] = "low"
		w.add_column(&df, wc)
		w.add_column(&df, tc)
		w.add_column(&df, pc)
		w.add_column(&df, w.column_from_strings("Cu", cu))
		r, ok := st.mixed_from_df(&df, "Weight", {"Time"}, "Pig", {"Time"})
		defer st.mixed_destroy(&r)
		df_ok :=
			ok &&
			r.n == n &&
			r.group_names[0] == "4601" &&
			r.group_ids[0] == 0 &&
			_mx_err(r, ok, W_DIETOX_RS_REML) <= 1e-9
		f, fok := st.mixed_from_df(&df, "Weight", {"Time", "Cu"}, "Pig", allocator = ta)
		df_ok = df_ok && fok && len(f.names) == 3 && f.names[2] == "Cu[T.low]"
		_, bad := st.mixed_from_df(&df, "Weight", {"Time"}, "Nope", allocator = ta)
		expect(
			&passed,
			&total,
			df_ok && !bad,
			"mixed_from_df: an Int group column (names are its labels), a random slope, a String factor in treatment coding, a null row left out; a missing column gives ok = false",
		)

		pg := make([]int, 3, ta)
		pt := []f64{1, 2, 3}
		for &v in pg {v = 0}
		p1, pok := st.mixed_predict(&r, {pt}, pg, {pt}, ta)
		p0, _ := st.mixed_predict(&r, {pt}, allocator = ta)
		p9, _ := st.mixed_predict(&r, {pt}, []int{-7, -7, -7}, {pt}, ta)
		// pig 4601 (code 0) is the first 12 rows of the data
		pred_ok :=
			pok &&
			abs(p1[0] - r.fitted[0]) <= 1e-12 * abs(r.fitted[0]) &&
			abs(p1[2] - r.fitted[2]) <= 1e-12 * abs(r.fitted[2]) &&
			abs(p0[1] - (r.params[0] + 2 * r.params[1])) <= 1e-13 * p0[1] &&
			p9[1] == p0[1]
		expect(
			&passed,
			&total,
			pred_ok,
			"mixed_predict reproduces the fitted values with the group's random effects, gives X beta without groups and for an unknown group",
		)

		ri, _ := st.mixed_lm(
			dx.weight,
			time_,
			tname,
			dx.pig,
			options = {method = .ML},
			allocator = ta,
		)
		rs, _ := st.mixed_lm(
			dx.weight,
			time_,
			tname,
			dx.pig,
			time_,
			tname,
			{method = .ML},
			allocator = ta,
		)
		lr, lok := st.mixed_lr_test(&ri, &rs)
		_, back := st.mixed_lr_test(&rs, &ri)
		r0, _ := st.mixed_lm(dx.weight, {}, {}, dx.pig, options = {method = .ML}, allocator = ta)
		lf, fok2 := st.mixed_lr_test(&r0, &ri)
		reml_a, _ := st.mixed_lm(dx.weight, time_, tname, dx.pig, allocator = ta)
		reml_b, _ := st.mixed_lm(dx.weight, {}, {}, dx.pig, allocator = ta)
		_, mixed_bad := st.mixed_lr_test(&reml_b, &reml_a)
		lr_ok :=
			lok &&
			!back &&
			lr.df == 2 &&
			lr.statistic == 2 * (rs.log_likelihood - ri.log_likelihood) &&
			lr.p_value == st.chi_squared_sf(st.Chi_Squared{2}, lr.statistic) &&
			fok2 &&
			lf.df == 1 &&
			lf.statistic > 1000 &&
			!mixed_bad
		s := st.mixed_summary(&r, ta)
		sum_ok :=
			strings.contains(s, "Linear mixed model (REML)") &&
			strings.contains(s, "Time Var") &&
			strings.contains(s, "Intercept x Time Cov") &&
			strings.contains(s, "Residual")
		expect(
			&passed,
			&total,
			lr_ok && sum_ok,
			"mixed_lr_test (random slope: 2 df; Time: 1 df; reversed models or REML fits with different fixed effects give ok = false), mixed_summary",
		)
	}

	// 4. conventions
	{
		y := []f64{1, 2, 3, 4, 5, 6}
		x := []f64{1, 3, 2, 5, 4, 6}
		g := []int{1, 1, 2, 2, 3, 3}
		_, b1 := st.mixed_lm(y, {x[:5]}, {"x"}, g, allocator = ta)
		_, b2 := st.mixed_lm(y, {x}, {"x"}, []int{1, 1, 1, 1, 1, 1}, allocator = ta) // one group
		_, b3 := st.mixed_lm([]f64{1, 2, math.nan_f64(), 4, 5, 6}, {x}, {"x"}, g, allocator = ta)
		_, b4 := st.mixed_lm(y, {x, x}, {"a", "b"}, g, allocator = ta) // collinear
		_, b5 := st.mixed_lm(
			y,
			{x},
			{"x"},
			g,
			options = {no_random_intercept = true},
			allocator = ta,
		) // no random effect
		_, b6 := st.mixed_lm(y[:2], {x[:2]}, {"x"}, []int{1, 2}, allocator = ta) // no residual df
		_, b7 := st.mixed_lm(y, {x}, {"x", "z"}, g, allocator = ta)
		_, b8 := st.mixed_lm(y, {x}, {"x"}, g, options = {confidence = 1.5}, allocator = ta)
		expect(
			&passed,
			&total,
			!b1 && !b2 && !b3 && !b4 && !b5 && !b6 && !b7 && !b8,
			"invalid input gives ok = false (8 cases)",
		)
	}

	fmt.printf("Linear mixed models: %d/%d passed\n", passed, total)
	record_failures(total - passed)
}

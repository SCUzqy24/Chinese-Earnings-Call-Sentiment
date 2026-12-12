
use 原始数据,clear
xtset id year


//控制变量整理
//Size	
gen Size=ln(资产总计)
label var Size "公司规模"

//Age	
gen Age=ln(year-real(substr(上市日期, 1, 4))+1)
label Age "上市年限"


//Lev 
gen Lev=负债合计/资产总计
label var Lev "资产负债率"


//ROA	
gen ROA= 总资产净利润率ROA
label var ROA "总资产净利润率"


//Dturn	
gen Dturn=月均超额换手率
label var Dturn "月均超额换手率"

//TobinQ
gen TobinQ=托宾Q值
label var TobinQ "托宾Q值"


//BM	
xtset id year
replace 年个股总市值=L.年个股总市值 if 年个股总市值==.
gen BM=资产总计/年个股总市值
label var BM "账面市值比"

//INST	
gen INST=机构持股比例合计/100
label var INST "机构投资者持股比例"

//SOE 
gen SOE=regexm(股权性质, "国有") if 股权性质!=""
label var SOE "股权性质"

//ANALYST
ren 分析师跟踪人数 ANALYST1
gen ANALYST = ln(1+ANALYST1)

//行业代码
gen Industry=substr(行业代码, 1, 1)
label var Industry "行业"

//省份	Province 
gen Province=所属省份
label var Province "注册地所属省份"

//城市	City 
gen City=所属城市
label var City "注册地所属城市"

merge 1:1 id year using EPS.dta,nogen keep(1 3) keepusing(EPS)
keep if year>=2017 & year<=2022


//合并Tone
merge 1:1 id year using SBfinetunedTone.dta,nogen keep(1 3) keepusing(Tone)
rename Tone Tone1
merge 1:1 id year using SB_Tone.dta,nogen keep(1 3) keepusing(Tone)
rename Tone Tone2
merge 1:1 id year using LM_Tone.dta,nogen keep(1 3) keepusing(Tone)
rename Tone Tone3
merge 1:1 id year using DU_Tone.dta,nogen keep(1 3) keepusing(Tone)
rename Tone Tone4
merge 1:1 id year using FB_Tone.dta,nogen keep(1 3) keepusing(Tone)
rename Tone Tone5
merge 1:1 id year using DeepSeek_Tone.dta,nogen keep(1 3) keepusing(Tone)
rename Tone Tone6
merge 1:1 id year using CAR[-1,1].dta, nogen keep(1 3) keepusing(CAR1)
merge 1:1 id year using CAR[-60,-2].dta, nogen keep(1 3) keepusing(CAR1CV)



egen Tone1_std = std(Tone1)
rename Tone1_std SBfinetunedTone_std
egen Tone2_std = std(Tone2)
rename Tone2_std SBTone_std
egen Tone3_std = std(Tone3)
rename Tone3_std  LMTone_std
egen Tone4_std = std(Tone4)
rename Tone4_std  DUTone_std
egen Tone5_std = std(Tone5)
rename Tone5_std  FBTone_std
egen Tone6_std = std(Tone6)
rename Tone6_std  DeepSeekTone_std
gen CAR1_pct = CAR1 * 100


xtset id year
encode Industry, gen(Industry_num)
egen nmiss_common = rowmiss( ///
    id year Industry_num CAR1_pct ///
    Tone1 Tone2 Tone3 Tone4 Tone5 Tone6 ///
    Size Age SOE ROA Lev TobinQ Dturn BM ///
    INST Analyst EPS CAR1CV)

	

gen byte common_sample = (nmiss_common == 0)
count if common_sample == 1
keep if common_sample == 1
drop nmiss_common common_sample



reghdfe CAR1_pct   SBfinetunedTone_std Size Age SOE  ROA Lev TobinQ Dturn BM INST Analyst EPS CAR1CV, a(year Industry_num) vce(cluster id)
reghdfe CAR1_pct   SBTone_std Size Age SOE  ROA Lev TobinQ Dturn BM INST Analyst EPS CAR1CV, a(year Industry_num) vce(cluster id)
reghdfe CAR1_pct   LMTone_std Size Age SOE  ROA Lev TobinQ Dturn BM INST Analyst EPS CAR1CV, a(year Industry_num) vce(cluster id)
reghdfe CAR1_pct   DUTone_std Size Age SOE  ROA Lev TobinQ Dturn BM INST Analyst EPS CAR1CV, a(year Industry_num) vce(cluster id)
reghdfe CAR1_pct   FBTone_std Size Age SOE  ROA Lev TobinQ Dturn BM INST Analyst EPS CAR1CV, a(year Industry_num) vce(cluster id)
reghdfe CAR1_pct   DeepSeekTone_std Size Age SOE  ROA Lev TobinQ Dturn BM INST Analyst EPS CAR1CV, a(year Industry_num) vce(cluster id)
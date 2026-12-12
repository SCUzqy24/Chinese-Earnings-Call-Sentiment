
*= 事件日期 
use 业绩说明会基本情况文件.dta, clear
gen stkcd=real(证券代码)
keep stkcd 证券代码 year 召开日期
order stkcd 证券代码 year 召开日期
save data.dta

import excel 综合日市场回报率文件.xlsx , firstrow clear
keep if 综合市场类型==53  
save Rm.dta
//53 = 综合A股市场回报（All A-share market return）（1=上证市场，2=深圳市场）

use 日个股回报率.dta, clear
merge m:1 交易日期 using Rm.dta", nogen keep(1 3) keepusing(考虑现金红利再投资的综合日市场回报率流通市值加权平均法)
rename 考虑现金红利再投资的日个股回报率 R
rename 考虑现金红利再投资的综合日市场回报率流通市值加权平均法 Rm
keep stkcd year 交易日期 R Rm
save 交易数据.dta,replace

use data.dta
joinby stkcd using 交易数据.dta


*= 交易日期转化
sort stkcd 召开日期 交易日期 
by stkcd 召开日期: gen date_num=_n


* 将字符格式变化日期格式 
gen trade_date=date(交易日期,"YMD") 
format trade_date %td
gen event_date=date(召开日期,"YMD")  
format event_date %td

 
 
* 部分公司事报告日期不是在交易日 以往后推最近的一个交易日
gen 间隔时间=trade_date-event_date
* 报告日期之前的不包含在内
replace 间隔时间=. if 间隔时间<0  
egen min_dif = min(间隔时间),  by(stkcd event_date)

gen target=date_num if 间隔时间==min_dif & 间隔时间!=.
egen td=mean(target), by(stkcd event_date)

drop 间隔时间 min_dif target

* 计算和公告日期间隔多少个交易日
gen dif=date_num-td

	
* 事件窗口期[-1, 1]
bys 证券代码 event_date: gen event_window=1 if dif>=-1 & dif<=1
* 估计窗口期[-255, -61]
bys 证券代码 event_date: gen estimation_window=1 if dif>=-255 & dif<=-61
replace event_window=0 if event_window==.
replace estimation_window=0 if estimation_window==.
drop if event_window==0 & estimation_window==0

* 剔除估计窗口期不足的  
bys 证券代码 event_date: egen estimation_num=sum(estimation_window)
drop if estimation_num<195*0.8


egen id=group(证券代码 event_date)
gen predicted_return=.

* 获取总共有多少个事件MaxID  
* global 定义的是全局
sum id
global MaxID=r(max)



* 计算估计收益率 
	forvalues j=1(1)$MaxID {
		qui reg R Rm if id==`j' & estimation_window==1 
		predict temp if id==`j' 
		replace predicted_return=temp if id==`j' & event_window==1
		drop temp
	} 

* 异常收益率AR
keep if event_window==1
gen AR=R-predicted_return  
save AR[-255,-61].dta

*------------------------------------------------------------------------------	
* 构建业绩说明会召开前后的1个交易日内的累计超额收益率指标
clear
use AR[-255,-61].dta"
bys stkcd year: egen CAR1=sum(AR) if dif>=-1 & dif<=1

* 将 CAR 汇总至公司—年度层面
collapse (mean) CAR*, by(stkcd year)
label var CAR1 "CAR[-1,1]"
rename stkcd id
gen year_num = real(year)
drop year
rename year_num year
save CAR[-1,1].dta
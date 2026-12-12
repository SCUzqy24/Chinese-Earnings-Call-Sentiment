# 表 2：数据来源与变量构建

## 中文说明

市场反应分析主要依赖以下三类基础数据。

第一，**业绩说明会基本信息**，包括证券代码、会计年度和业绩说明会召开日期，来源于作者根据公开信息收集并整理形成的业绩说明会数据集。

第二，**股票市场交易数据**，来源于 CSMAR 与 Wind 数据库，主要包括考虑现金红利再投资的个股日收益率和市场日收益率。上述数据用于估计市场模型并构建累计异常收益率（CAR）。具体而言，本文采用市场模型估计预期收益率，并以实际收益率与预期收益率之差计算异常收益率，进而对指定事件窗口内的异常收益率进行加总，得到累计异常收益率（CAR）。

第三，**公司层面的财务、公司治理及分析师相关数据**，来源于 CSMAR 和 Wind 数据库，主要包括财务报表项目、每股收益、股权结构、公司特征以及分析师相关信息。本文根据各项变量的具体定义，对相应控制变量进行计算、整理或提取。

本代码仓库提供 Table 2 市场反应检验的相关回归代码，并对实证分析所涉及的原始数据来源、具体指标及获取渠道进行了说明。其中，相关数据主要来源于 CSMAR 和 Wind 数据库。研究者可根据仓库提供的数据来源说明，通过所在机构订阅的相应数据库或其他合法授权渠道获取所需数据。

---

## English Description

### Table 2. Data Sources and Variable Construction

The market reaction analysis draws on three categories of data.

First, **earnings briefing information**, including stock codes, fiscal years, and briefing dates, comes from a dataset compiled by the authors using publicly available information.

Second, **stock market trading data**, including daily stock returns and market returns adjusted for cash dividend reinvestment, are obtained from the CSMAR and Wind databases. These data are used to estimate the market model and construct cumulative abnormal returns (CAR). Specifically, expected returns are estimated using the market model, and abnormal returns are calculated as the difference between actual and expected returns. CAR is then computed as the sum of abnormal returns over the specified event window.

Third, **firm-level financial, corporate governance, and analyst-related data** are obtained from the CSMAR and Wind databases. These data include financial statement items, earnings per share, ownership structure, firm characteristics, and analyst information. Control variables are calculated or extracted based on the corresponding variable definitions.

The code repository provides the regression code for the market reaction tests reported in Table 2, together with documentation of the underlying data sources, measures, and access channels. The underlying data are primarily obtained from the CSMAR and Wind databases. Researchers can obtain the required data through database subscriptions held by their institutions or other legally authorized channels, using the source information provided in the repository.

---

## 数据获取与使用说明

本仓库提供市场反应检验的相关程序及数据来源说明，不提供 CSMAR、Wind 等商业数据库的原始数据。研究者应通过所在机构订阅的数据库或其他合法授权渠道获取所需数据，并遵守相应数据库的使用许可及数据管理规定。

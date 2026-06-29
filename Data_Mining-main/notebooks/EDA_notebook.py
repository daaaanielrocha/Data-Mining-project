# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown] id="AIup7_4IzZxY"
# # Amazing International Airlines Inc.
# ## Exploratory Data Analysis

# %% [markdown] id="-j2-5kKMl-z3"
# This is the 1st delivery of the project for AIAI, that constitutes the foundation for further segmeentation of their customers.
# Focal points:
#
#
# *   Uncover meaningful patterns
# *   Identify limitations
# *   Generating inital hypothesis about customer groups
#
# Key tasks:
# 1.   Descriptive statistics and distribution analysis, trends and anomalies; hint at which variables appear important for segmentation
# 2.   Assess data quality
# 3.   *"Identify preliminary behavioral signals that suggest distinct types of customers"*
# 4.   Develop new features and justify their use: how they capture insightful aspects of customer behavior? Why they show potential for clustering?
#
#

# %% [markdown] id="BbplMAdkoWXi"
# ## Importing data

# %% executionInfo={"elapsed": 459, "status": "ok", "timestamp": 1758985396827, "user": {"displayName": "Maria Carvalho", "userId": "09493910208261282909"}, "user_tz": -60} id="zTkYXpEV0Mk0"

from pathlib import Path

import pandas as pd

# %% executionInfo={"elapsed": 3036, "status": "ok", "timestamp": 1758985402577, "user": {"displayName": "Maria Carvalho", "userId": "09493910208261282909"}, "user_tz": -60} id="6e0m470pIL_z"
DATA = Path("data")

df_flights = pd.read_csv(DATA / "DM_AIAI_CustomerDB.csv")
df_customer = pd.read_csv(DATA / "DM_AIAI_FlightsDB.csv")

# %% [markdown] id="SsEv6d3qohsy"
# # Task 1: Descriptive statistics and data visualization

# %% [markdown] id="63qhy7JXCYcT"
# ## Customer DB
# ###Metadata
# *   Loyalty#: Unique customer identifier for loyalty program members
# *   First Name: Customer’s first name
# *   Last Name: Customer’s last name
# *   Customer Name: Customer’s full name (concatenated)
# *   Country: Customer’s country of residence
# *   Province or State: Customer’s province or state
# *   City: Customer’s city of residence
# *   Latitude: Geographic latitude coordinate of customer location
# *   Longitude: Geographic longitude coordinate of customer location
# *   Postal: code Customer’s postal/ZIP code
# *   Gender: Customer’s gender
# *   Education: Customer’s highest education level (Bachelor, College, etc.)
# *   Location Code: Urban/Suburban/Rural classification of customer residence
# *   Income: Customer’s annual income
# *   Marital Status: Customer’s marital status (Married, Single, Divorced)
# *   LoyaltyStatus: Current tier status in loyalty program (Star > Nova > Aurora)
# *   EnrollmentDateOpening: Date when customer joined the loyalty program
# *   CancellationDate: Date when customer left the program
# *   Customer Lifetime Value: Total calculated monetary value of customer relationship
# *   EnrollmentType: Method of joining loyalty program
#
#
#
#

# %% [markdown] id="vuJLm_HTIKvC"
# ### Initial investigation: Rows, Nulls and Data Types

# %% [markdown] id="jjsqjuHED7Qe"
# The customer database includes 16921 customers and 21 features, as described above.

# %% colab={"base_uri": "https://localhost:8080/"} executionInfo={"elapsed": 10, "status": "ok", "timestamp": 1758555132195, "user": {"displayName": "Maria Carvalho", "userId": "09493910208261282909"}, "user_tz": -60} id="BHUHHyAo1hHI" outputId="ba20a252-b857-4cb0-863a-3634adb78eb4"
df_customer.shape

# %% colab={"base_uri": "https://localhost:8080/"} executionInfo={"elapsed": 50, "status": "ok", "timestamp": 1758555240241, "user": {"displayName": "Maria Carvalho", "userId": "09493910208261282909"}, "user_tz": -60} id="myrGxzJCD0md" outputId="8d809fca-7291-43b8-aaed-0207e715e5a5"
df_customer.info()

# %% [markdown] id="Li6CHTFBFlMe"
#
#
# *   *CancellationDate* has many missing values (14611 nulls). By consulting the metadata, this variable corresponds to the date when the customer left the loyalty program, thus we can assume the absence of this date is justified by the majority of the custumers being part of the program.
# *   There's an index column called *Unnamed*.
# *   *Income* has also 20 missing values.
#
#

# %% colab={"base_uri": "https://localhost:8080/", "height": 372} executionInfo={"elapsed": 62, "status": "ok", "timestamp": 1758556248605, "user": {"displayName": "Maria Carvalho", "userId": "09493910208261282909"}, "user_tz": -60} id="odLFQz4hGQwA" outputId="b16ab1c9-7aae-4818-c29c-1c18000ce124"
df_customer.head()

# %% [markdown] id="NRkAsc1YIWS3"
# ### Descriptive Statistics

# %% [markdown] id="nhmCMBdbKO82"
# To analyze the values of the numeric variables. It is relevant to look at *Income* and *Customer Lifetime Value*.

# %% colab={"base_uri": "https://localhost:8080/", "height": 297} executionInfo={"elapsed": 50, "status": "ok", "timestamp": 1758556631614, "user": {"displayName": "Maria Carvalho", "userId": "09493910208261282909"}, "user_tz": -60} id="V0VK_f7UJJDY" outputId="7d8f67d7-f5fb-4b80-bd23-a3e9bcaa4c66"
df_customer.describe()

# %% [markdown] id="B88KPZ71pRsW"
# *   The average *Income* is around 38 000. Comparing this value with the median (34 161), we conclude its distribution is slightly right skewed (mean > median), but mostly centered (can be approximed to a normal distribution).
# *   *Customer Lifetime Value*'s mean value is around 8000. The median is around 5800, thus it is also identifiable a right skewed distribution of this variable.

# %% colab={"base_uri": "https://localhost:8080/", "height": 514} executionInfo={"elapsed": 100, "status": "ok", "timestamp": 1758557142396, "user": {"displayName": "Maria Carvalho", "userId": "09493910208261282909"}, "user_tz": -60} id="dRErVUsIKjQl" outputId="3bc360d8-fb75-48e9-a548-345e20a02fc7"
df_customer.describe(include="object").T

# %% [markdown] id="niNXVTMCqCFu"
# Analyzing the frequencies and most common categories (categorical variables) there's a few aspescts to note:
# *   All customers are from Canada (all of the 16921 rows have country Canada), distributed across 11 provinces/states.
# *   Around **62,6% of the customers** (10 586 customers) has a **Bachelor's degree**, as the highest level of eduction attained.
# *   Arounf 58% of the customers are married.
#
#

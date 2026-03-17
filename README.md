# Medical Insurance Cost Prediction: Multiple Linear Regression & Actuarial Risk Analysis

[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Medical%20Insurance%20Cost-20BEFF.svg?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/mirichoi0218/insurance)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An applied machine learning and actuarial analytics project to model and forecast individual healthcare insurance expenditures based on demographic, physiological, lifestyle, and geographic risk factors using Multiple Linear Regression.

---

## Kaggle Dataset Origin & Citation

The primary dataset utilized in this project is sourced directly from Kaggle:
- **Dataset Reference**: [**Medical Cost Personal Datasets on Kaggle (by Miri Choi)**](https://www.kaggle.com/datasets/mirichoi0218/insurance) (`insurance.csv`)
- **Dataset Scope**: 1,338 individual patient health insurance beneficiary records detailing primary clinical attributes, lifestyle indicators, and annual medical charges ($ USD).
- **Target Variable**: `charges` (Annual medical care expenses billed to the health insurance plan).

---

## Executive Summary

Accurate medical cost forecasting is fundamental to health insurance underwriting, premium pricing, and actuarial risk pool solvency. Health expenditures exhibit extreme variance driven by physiological metrics, age-related morbidity, and behavioral choices (such as tobacco consumption).

This project develops an end-to-end data processing and Multiple Linear Regression pipeline to model individual medical charges:
- **Data Integrity & Outlier Audit**: Conducted statistical distribution checks, eliminated redundant records, and examined high-cost medical expenditure outliers using the Interquartile Range (IQR) method.
- **Actuarial Risk Drivers**: Identifies **smoking status as the single largest financial determinant of healthcare costs**, resulting in an expected increase of over $24,000 in annual claims per individual.
- **Multivariate Modeling**: Combines biometric indicators (Body Mass Index), age progression, dependent family size, and regional cost-of-living adjustments into an interpretable regression engine.

---

## Mathematical Formulation

The Multiple Linear Regression (MLR) framework models individual healthcare expenditure ($y$) as a function of continuous biometric predictors and dummy-encoded categorical indicators:

$$\text{Charges}_i = \beta_0 + \beta_{\text{age}} \cdot \text{Age}_i + \beta_{\text{bmi}} \cdot \text{BMI}_i + \beta_{\text{children}} \cdot \text{Children}_i + \beta_{\text{smoker}} \cdot \text{Smoker}_{\text{yes}, i} + \sum_{j=1}^{k} \gamma_j \cdot \text{Region}_{ij} + \epsilon_i$$

Where:
- $\beta_0$: Base intercept representing the baseline annual expenditure for a young, non-smoking individual with baseline BMI.
- $\beta_{\text{age}}, \beta_{\text{bmi}}, \beta_{\text{children}}$: Marginal cost increases per unit increase in age, BMI, and dependent count.
- $\beta_{\text{smoker}}$: Binary coefficient capturing the substantial health risk surcharge associated with active smoking.
- $\gamma_j$: Regional fixed effects capturing geographical variation in hospital and medical pricing.
- $\epsilon_i \sim \mathcal{N}(0, \sigma^2)$: Random disturbance term.

---

## Dataset & Feature Dictionary

| Feature Name | Type | Measurement / Categories | Description |
| :--- | :--- | :--- | :--- |
| `age` | Numerical | $18 - 64$ years | Age of primary beneficiary |
| `sex` | Binary Categorical | `female`, `male` | Biological sex of insurance contractor |
| `bmi` | Numerical | $15.96 - 53.13 \text{ kg/m}^2$ | Body Mass Index ($\text{weight} / \text{height}^2$) |
| `children` | Numerical | $0 - 5$ | Number of dependent children covered by plan |
| `smoker` | Binary Categorical | `yes`, `no` | Active smoking / tobacco consumption status |
| `region` | Categorical | `northeast`, `northwest`, `southeast`, `southwest` | Beneficiary residential area in the US |
| **`charges`** | Numerical Target | $\$1,121.87 - \$63,770.43$ | **Target Variable**: Annual medical expenses billed |

### Summary Statistics
- **Mean Beneficiary Age**: 39.2 years
- **Mean Body Mass Index (BMI)**: 30.66 (Overweight / Class 1 Obesity threshold)
- **Mean Annual Charges**: $13,270.42 (Median: $9,382.03, reflecting right-skewed medical claims)
- **Smoker Prevalence**: ~20.5% active smokers in cohort

---

## Tools & Libraries

- **Programming Language**: Python 3.10+
- **Data Manipulation**: `pandas`, `numpy`
- **Visualization**: `matplotlib`, `seaborn`
- **Statistical Modeling**: `scikit-learn` (`LinearRegression`, `train_test_split`, `mean_absolute_error`, `mean_squared_error`, `r2_score`), `scipy.stats`
- **Environment**: Jupyter Notebook, Docker

---

## End-to-End Methodology

```mermaid
flowchart TD
    A[Raw Data Ingestion: insurance.csv] --> B[Data Cleaning & Deduplication: 1337 Records]
    B --> C[Statistical Outlier Inspection: IQR Method]
    C --> D[Exploratory Data Analysis: Smoker vs BMI Interaction]
    D --> E[Categorical Dummy Encoding & Train/Test Split]
    E --> F[Ordinary Least Squares Model Estimation]
    F --> G[Actuarial Coefficient Attribution & Risk Analysis]
    G --> H[Residual Diagnostics & Financial Validation]
```

### 1. Exploratory Data & Outlier Analysis
- Audited right-skewed medical cost distribution:
  - $Q_1 = \$4,746.34$
  - $Q_3 = \$16,657.72$
  - $\text{IQR} = \$11,911.37$
  - $\text{Upper Outlier Boundary} = Q_3 + 1.5 \times \text{IQR} = \$34,524.78$
- High-cost outlier patients predominantly consist of individuals combining **obesity ($\text{BMI} > 30$) with active smoking**.

### 2. Biometric vs. Behavioral Impact
- Univariate models relying solely on BMI explain less than 1% of total charge variance, whereas multivariate models incorporating smoking status and age capture the vast majority of predictable financial variance.

---

## Actuarial Insights & Risk Coefficients

Key takeaways from the empirical regression estimation:

1. **Catastrophic Impact of Smoking**:
   - Active tobacco consumption increases annual expected claims by over **+$24,000**, dwarfing all other demographic indicators.
2. **BMI Interaction with Tobacco**:
   - For non-smokers, increased BMI yields a moderate, gradual increase in claims. For active smokers, elevated BMI triggers severe exponential cost acceleration due to compounded cardiovascular risk.
3. **Age Morbidity Curve**:
   - Each year of biological aging contributes approximately +$250 to +$300 in expected baseline medical claims.
4. **Dependent Children Burden**:
   - Additional dependent children contribute incremental pediatric and dependent healthcare claims.

---

## Underwriting & Policy Recommendations

- **Risk-Adjusted Premium Tiering**:
  - Implement structured actuarial premium tiers that directly reflect the exponential cost risk of smoking and severe obesity.
- **Preventative Health Incentives**:
  - Introduce smoking cessation programs and wellness credits, as eliminating active smoking yields the highest financial return on health investment.
- **Dependent Pool Management**:
  - Structure family tier premiums based on dependent counts to ensure long-term underwriting profitability.

---

## Repository File Structure

```text
Medical-Insurance-Cost-Multiple-Linear-Regression/
│
├── Medical-Insurance-Cost-Multiple-Linear-Regression.ipynb  # Primary reproducible notebook
├── insurance.csv                                               # Cleaned benchmark dataset (Root)
├── data/
│   └── insurance.csv                                           # Benchmark dataset (Data folder)
├── requirements.txt                                            # Environment dependencies
└── README.md                                                   # Project documentation & analysis report
```

---

## How to Run Locally

### 1. Clone Repository & Navigate
```bash
git clone https://github.com/Ramyasripalle/Medical-Insurance-Cost-Multiple-Linear-Regression.git
cd Medical-Insurance-Cost-Multiple-Linear-Regression
```

### 2. Create and Activate Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Launch Interactive Analysis
```bash
jupyter notebook Medical-Insurance-Cost-Multiple-Linear-Regression.ipynb
```

---

## License & Citation
This project is open-source under the [MIT License](LICENSE). Dataset credited to [Miri Choi on Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance).

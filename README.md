# 🛒 E-commerce Customer Segmentation & Market Basket Analysis

An end-to-end Machine Learning project that analyzes e-commerce transaction data to understand customer purchasing behavior, segment customers based on their value, and discover products frequently purchased together.

## 🚀 Live Demo

**[View Live Streamlit App](https://ecommerce-customer.streamlit.app/)**

## 📌 Project Overview

This project uses the **UCI Online Retail Dataset** to analyze customer transactions and generate meaningful business insights.

The main goal is to help businesses understand their customers, identify valuable customer groups, and discover product purchasing patterns that can support better marketing and sales strategies.

The project combines Exploratory Data Analysis (EDA), RFM Analysis, K-Means Clustering, and Market Basket Analysis in an interactive Streamlit dashboard.

## 🎯 Project Objectives

- Understand customer purchasing behavior.
- Identify high-value and inactive customers.
- Segment customers based on purchasing patterns.
- Discover products frequently purchased together.
- Analyze sales and revenue trends.
- Generate actionable business insights.

## ✨ Key Features

### 📊 Exploratory Data Analysis (EDA)
- Analyze transaction data.
- Explore sales and revenue trends.
- Identify top-selling products.
- Analyze country-wise sales.
- Understand monthly and daily revenue patterns.

### 👥 RFM Analysis
Analyze customers using three important metrics:

- **Recency:** How recently a customer made a purchase.
- **Frequency:** How often a customer makes purchases.
- **Monetary:** How much money a customer spends.

### 🤖 Customer Segmentation
- Apply K-Means Clustering.
- Group customers based on RFM values.
- Identify different customer behavior patterns.
- Generate meaningful customer segment labels.

### 🛍️ Market Basket Analysis
- Apply the Apriori algorithm.
- Identify frequently purchased product combinations.
- Generate association rules.
- Analyze Support, Confidence, and Lift.

### 📈 Interactive Dashboard
- Explore customer segments.
- View business and sales insights.
- Analyze product associations.
- Visualize important results through charts and tables.

## 🧠 Machine Learning Techniques

| Technique | Purpose |
|---|---|
| RFM Analysis | Customer behavior analysis |
| K-Means Clustering | Customer segmentation |
| Apriori Algorithm | Frequent itemset mining |
| Association Rules | Discover product relationships |

## 🛠️ Technology Stack

| Category | Tools |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Market Basket Analysis | Mlxtend |
| Dashboard | Streamlit |
| Development Environment | Google Colab, VS Code |
| Version Control | Git & GitHub |

## 📂 Dataset

**UCI Online Retail Dataset**

Source: [UCI Machine Learning Repository – Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)

The dataset contains transactional records from a UK-based online retail business.

It includes information such as:

- Invoice Number
- Stock Code
- Product Description
- Quantity
- Invoice Date
- Unit Price
- Customer ID
- Country

## 🔍 Key Business Insights

Some findings from the analysis:

- **Highest Revenue Month:** November 2011.
- **Lowest Revenue Month:** February 2011.
- **Highest Revenue Day:** Thursday.
- Customer segmentation helps distinguish inactive, regular, and other customer groups.
- Market Basket Analysis identifies products that are frequently purchased together.

## ⚙️ Run the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/anjumaAlam/ML_Project_Ecommerce.git
```

### 2. Navigate to the Project Folder

```bash
cd ML_Project_Ecommerce
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## 📁 Project Structure

```text
ML_Project_Ecommerce/
│
├── data/
│   ├── customer_segments.csv
│   ├── market_basket_rules.csv
│   └── frequent_products.csv
│
├── test/
│
├── app.py
├── ecommerce_customer_analysis.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

## 📚 Learning Outcomes

Through this project, I gained practical experience in:

- Data Cleaning and Preprocessing
- Exploratory Data Analysis
- Feature Engineering
- RFM Analysis
- Unsupervised Machine Learning
- K-Means Clustering
- Association Rule Mining
- Data Visualization
- Building Interactive Dashboards with Streamlit
- Deploying Machine Learning Applications

## 🔮 Future Improvements

- Develop a personalized product recommendation system.
- Add customer lifetime value prediction.
- Improve customer retention analysis.
- Add more interactive dashboard features.

## 👩‍💻 Author

**Anjuma Alam**

Computer Science & Engineering Student

GitHub: [anjumaAlam](https://github.com/anjumaAlam)

---

*This project was developed for learning and practical application of Machine Learning and Data Analytics.*

import streamlit as st

import pandas as pd

import numpy as np

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(

    page_title="Campus Meal Demand Analysis",

    page_icon="🍽️",

    layout="wide"

)

# Load Dataset

@st.cache_data

def load_data():

    try:

        return pd.read_csv("DATA/campus_meal_demand.csv")

    except FileNotFoundError:

        return pd.read_csv("data/campus_meal_demand.csv")

df = load_data()

# Header

st.title("🍽️ Campus Meal Demand Analysis")

st.markdown(

    "### Understanding Campus Cafeteria Consumption Patterns"

)

st.write(

    "This project analyses campus meal demand using "

    "Python, Data Analysis and Machine Learning."

)

st.divider()

# Sidebar

st.sidebar.title("Project Navigation")

page = st.sidebar.radio(

    "Select a section",

    [

        "Dashboard",

        "Dataset",

        "Data Analysis",

        "Visualizations",

        "Machine Learning"

    ]

)

# Dashboard

if page == "Dashboard":

    st.subheader("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", len(df))

    col2.metric(

        "Meals Prepared",

        f"{df['Quantity_Prepared'].sum():,}"

    )

    col3.metric(

        "Meals Sold",

        f"{df['Quantity_Sold'].sum():,}"

    )

    col4.metric(

        "Total Revenue",

        f"₦{df['Revenue_NGN'].sum():,}"

    )

    st.divider()

    st.subheader("Project Objectives")

    st.write("""

    - Analyse campus meal demand.

    - Identify the most popular food items.

    - Examine breakfast, lunch and dinner consumption.

    - Calculate revenue and remaining meals.

    - Use Linear Regression to predict meal sales.

    """)

    st.subheader("Dataset Preview")

    st.dataframe(df.head(10), use_container_width=True)

# Dataset

elif page == "Dataset":

    st.subheader("Campus Meal Dataset")

    st.write("The project uses a simulated dataset of 60 records.")

    st.dataframe(df, use_container_width=True)

    st.subheader("Dataset Information")

    st.write("Number of Rows:", df.shape[0])

    st.write("Number of Columns:", df.shape[1])

    st.subheader("Statistical Summary")

    st.dataframe(df.describe(), use_container_width=True)

# Data Analysis

elif page == "Data Analysis":

    st.subheader("Food Sales Analysis")

    food_sales = df.groupby("Food_Item")[

        "Quantity_Sold"

    ].sum()

    st.bar_chart(food_sales)

    st.write("Most Popular Food:", food_sales.idxmax())

    st.divider()

    st.subheader("Meal Demand Analysis")

    meal_sales = df.groupby("Meal_Type")[

        "Quantity_Sold"

    ].sum()

    st.bar_chart(meal_sales)

    st.write("Highest Demand Period:", meal_sales.idxmax())

    st.divider()

    st.subheader("Food Wastage Analysis")

    wastage = (

        df["Quantity_Remaining"].sum()

        / df["Quantity_Prepared"].sum()

    ) * 100

    st.metric("Food Wastage", f"{wastage:.2f}%")

# Visualizations

elif page == "Visualizations":

    st.subheader("Data Visualizations")

    fig, ax = plt.subplots()

    food_sales = df.groupby("Food_Item")[

        "Quantity_Sold"

    ].sum()

    food_sales.plot(kind="bar", ax=ax)

    ax.set_title("Sales by Food Item")

    ax.set_ylabel("Quantity Sold")

    st.pyplot(fig)

    plt.close(fig)

    fig, ax = plt.subplots()

    meal_sales = df.groupby("Meal_Type")[

        "Quantity_Sold"

    ].sum()

    meal_sales.plot(

        kind="pie",

        autopct="%1.1f%%",

        ax=ax

    )

    ax.set_ylabel("")

    ax.set_title("Meal Type Distribution")

    st.pyplot(fig)

    plt.close(fig)

    fig, ax = plt.subplots()

    daily_sales = df.groupby("Date")[

        "Quantity_Sold"

    ].sum()

    daily_sales.plot(ax=ax, marker="o")

    ax.set_title("Daily Meal Sales")

    ax.set_ylabel("Meals Sold")

    plt.xticks(rotation=45)

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

# Machine Learning

elif page == "Machine Learning":

    st.subheader("Linear Regression Model")

    st.write(

        "The model uses Quantity Prepared to predict "

        "Quantity Sold."

    )

    X = df[["Quantity_Prepared"]]

    y = df["Quantity_Sold"]

    X_train, X_test, y_train, y_test = train_test_split(

        X, y, test_size=0.2, random_state=42

    )

    model = LinearRegression()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    r2 = r2_score(y_test, predictions)

    col1, col2 = st.columns(2)

    col1.metric("Mean Absolute Error", round(mae, 2))

    col2.metric("R² Score", round(r2, 2))

    st.subheader("Actual vs Predicted Sales")

    fig, ax = plt.subplots()

    ax.scatter(y_test, predictions)

    ax.plot(

        [y_test.min(), y_test.max()],

        [y_test.min(), y_test.max()],

        linestyle="--"

    )

    ax.set_xlabel("Actual Meals Sold")

    ax.set_ylabel("Predicted Meals Sold")

    ax.set_title("Actual vs Predicted Meal Sales")

    st.pyplot(fig)

    plt.close(fig)

    st.success("Linear Regression model trained successfully!")

st.divider()

st.caption(

    "Campus Meal Demand Analysis | Python, Pandas, "

    "NumPy, Matplotlib and Scikit-learn"

)

Campus Meal Demand Analysis

1. Project Overview

Campus Meal Demand Analysis is a data analysis and machine learning project designed to examine meal consumption patterns within a university cafeteria.

The project focuses on analysing meal sales, identifying popular food items, examining revenue generation and monitoring remaining meals. It also applies Linear Regression to predict meal sales and evaluate the performance of the prediction models.

2. Project Objectives

The main objectives of this project are to:

* Analyse meal demand within a university campus.
* Identify the most popular food items.
* Examine demand across breakfast, lunch and dinner.
* Calculate total revenue and remaining meals.
* Identify sales patterns through data visualisation.
* Develop and evaluate a machine learning model for predicting meal sales.

3. Technologies Used

The following tools and libraries were used:

* Python: Main programming language.
* NumPy: Numerical operations and calculations.
* Pandas: Dataset creation, organisation and analysis.
* Matplotlib: Data visualisation and graphical representation.
* Scikit-learn: Building and evaluating the machine learning models.

4. Dataset Description

The project uses a simulated dataset containing 60 records representing campus cafeteria meal transactions.

The dataset contains the following columns:

* Date
* Day
* Meal Type
* Food Item
* Quantity Prepared
* Quantity Sold
* Quantity Remaining
* Unit Price
* Revenue

The dataset was generated for educational and analytical purposes and does not represent actual cafeteria transaction records.

5. Project Methodology

The project was completed using the following stages:

1. Dataset Creation: Generated a dataset containing 60 records.
2. Data Inspection: Examined the dataset structure, columns, data types and statistical information.
3. Data Cleaning: Checked for missing values, duplicate records and invalid entries.
4. Exploratory Data Analysis: Analysed meal sales, food preferences, revenue and remaining meals.
5. Data Visualisation: Created charts to illustrate meal demand and sales patterns.
6. Machine Learning: Developed Linear Regression models to predict meal sales.
7. Model Evaluation: Evaluated the models using Mean Absolute Error (MAE) and R² Score.

6. Data Visualisations

Matplotlib was used to create visual representations of the dataset.

The visualisations include:

* Sales by food item.
* Meal type distribution.
* Daily meal sales.
* Revenue by meal type.
* Distribution of meals sold.
* Actual versus predicted meal sales.

These visualisations help illustrate food preferences, sales patterns and differences in meal demand.

7. Machine Learning and Model Evaluation

Linear Regression was used to predict the quantity of meals sold.

Two models were developed and evaluated using Mean Absolute Error (MAE) and R² Score.

Model 1

* MAE: 22.17
* R² Score: 0.34

Model 2

* MAE: 25.87
* R² Score: -0.07

Model Comparison

Model 1 performed better than Model 2 because it recorded a lower MAE and a higher R² Score.

However, both results indicate that the models have limitations in predicting meal sales accurately.

8. Project Limitations

The project has some limitations:

* The dataset is simulated rather than collected from actual cafeteria transactions.
* The dataset contains only 60 records.
* Randomly generated values limit the ability of the models to identify realistic meal demand patterns.
* The machine learning models may not provide reliable predictions for actual cafeteria operations.

9. Conclusion

The Campus Meal Demand Analysis project demonstrates how Python libraries such as NumPy, Pandas and Matplotlib can be used to organise, analyse and visualise data.

It also demonstrates the application of machine learning through Linear Regression for predicting meal sales.

The analysis provides an understanding of how cafeterias can use data to identify popular food items, monitor sales, estimate revenue and manage food preparation.

Although the current dataset is simulated, using actual cafeteria transaction records with more relevant data could improve the accuracy of future predictions and support better meal preparation decisions.
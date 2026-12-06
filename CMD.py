import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_absolute_error, r2_score


data = {

    "Date": pd.date_range(start="2026-01-01", periods=60),

    "Day": np.random.choice(

        ["Monday", "Tuesday", "Wednesday", "Thursday",

         "Friday", "Saturday", "Sunday"], 60

    ),

    "Meal_Type": np.random.choice(

        ["Breakfast", "Lunch", "Dinner"], 60

    ),

    "Food_Item": np.random.choice(

        ["Rice", "Beans", "Yam", "Spaghetti", "Plantain"], 60

    ),

    "Quantity_Prepared": np.random.randint(40, 151, 60),

    "Unit_Price_NGN": np.random.choice(

        [500, 700, 1000, 1200, 1500], 60

    )

}

# Converting the dictionary into a DataFrame

df = pd.DataFrame(data)

# Generating the quantity sold

df["Quantity_Sold"] = np.minimum(

    df["Quantity_Prepared"],

    np.random.randint(20, 161, 60)

)

# Calculating remaining meals

df["Quantity_Remaining"] = (

    df["Quantity_Prepared"] - df["Quantity_Sold"]

)

# Calculating total revenue

df["Revenue_NGN"] = (

    df["Quantity_Sold"] * df["Unit_Price_NGN"]

)

# Displaying the dataset


# Correctly identify the day of each date

df["Day"] = df["Date"].dt.day_name()

# Create the data folder if it doesn't exist

import os

os.makedirs("data", exist_ok=True)

# Save the dataset

df.to_csv("data/campus_meal_demand.csv", index=False)

print("Dataset saved successfully!")
#DATASET INSPECTION to check for accuracy
print("\nDataset Shape", df.shape)
df=pd.read_csv("data/campus_meal_demand.csv")
print(df.head())
print(df.tail())
print(df.columns)
print(df.info())
print(df.describe())
#Missing values
print(df.isnull().sum())
print("Duplicate Records:")
print(df.duplicated().sum())

df = df.drop_duplicates()


print (df[[
    "Quantity_Prepared",
    "Quantity_Sold",
    "Quantity_Remaining",
    "Unit_Price_NGN"
]].min())

df.to_csv("data/campus_meal_demand.csv", index=False)
print("Data cleaning completed successfully!")

total_prepared = df["Quantity_Prepared"].sum()

print("Total Meals Prepared:", total_prepared)

total_sold = df["Quantity_Sold"].sum()

print("Total Meals Sold:", total_sold)

total_remaining = df["Quantity_Remaining"].sum()

print("Total Remaining Meals:", total_remaining)

total_revenue = df["Revenue_NGN"].sum()

print("Total Revenue: 9 (NGN)", total_revenue)

average_sold = np.mean(df["Quantity_Sold"])

print("Average Meals Sold:", average_sold)

popular_food = df.groupby("Food_Item")["Quantity_Sold"].sum()

print("Sales by Food Item:")

print(popular_food)

print("Most Popular Food:", popular_food.idxmax())

food_sales = df.groupby("Food_Item")["Quantity_Sold"].sum()

plt.figure(figsize=(8, 5))

plt.bar(food_sales.index, food_sales.values)

plt.title("Total Sales by Food Item")

plt.xlabel("Food Item")

plt.ylabel("Quantity Sold")

plt.savefig("visualizations/food_sales.png")

plt.show()

meal_sales = df.groupby("Meal_Type")["Quantity_Sold"].sum()

plt.figure(figsize=(7, 7))

plt.pie(meal_sales, labels=meal_sales.index, autopct="%1.1f%%")

plt.title("Meal Type Demand Distribution")

plt.savefig("visualizations/meal_distribution.png")

plt.show()

daily_sales = df.groupby("Date")["Quantity_Sold"].sum()

plt.figure(figsize=(10, 5))

plt.plot(daily_sales.index, daily_sales.values, marker="o")

plt.title("Daily Meal Sales Trend")

plt.xlabel("Date")

plt.ylabel("Meals Sold")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("visualizations/daily_sales.png")

plt.show()

meal_revenue = df.groupby("Meal_Type")["Revenue_NGN"].sum()

plt.figure(figsize=(8, 5))

plt.bar(meal_revenue.index, meal_revenue.values)

plt.title("Revenue by Meal Type")

plt.xlabel("Meal Type")

plt.ylabel("Revenue (NGN)")

plt.savefig("visualizations/meal_revenue.png")

plt.show()

plt.figure(figsize=(8, 5))

plt.hist(df["Quantity_Sold"], bins=10, edgecolor="black")

plt.title("Distribution of Meals Sold")

plt.xlabel("Quantity Sold")

plt.ylabel("Frequency")

plt.savefig("visualizations/sales_distrinution.png")

plt.show()



food_sales = df.groupby("Food_Item")["Quantity_Sold"].sum()

print("Food Sales Analysis:")

print(food_sales)

print("\nMost Popular Food:", food_sales.idxmax())

meal_demand = df.groupby("Meal_Type")["Quantity_Sold"].sum()

print("Meal Demand:")

print(meal_demand)

print("\nHighest Demand Period:", meal_demand.idxmax())

wastage_percentage = (

    df["Quantity_Remaining"].sum() /

    df["Quantity_Prepared"].sum()

) * 100

print("Food Wastage Percentage:", round(wastage_percentage, 2), "%")

meal_revenue = df.groupby("Meal_Type")["Revenue_NGN"].sum()

print("Revenue by Meal Period:")

print(meal_revenue)

print("\nHighest Revenue Period:", meal_revenue.idxmax())

# Selecting input and output variables

X = df[["Quantity_Prepared"]]

y = df["Quantity_Sold"]

X_train, X_test, y_train, y_test = train_test_split(

    X, y, test_size=0.2, random_state=42

)

model = LinearRegression()

model.fit(X_train, y_train)

print("Model trained successfully!")

predictions = model.predict(X_test)

print("Actual Sales:")

print(y_test.values)

print("Predicted Sales:")

print(predictions)

mae = mean_absolute_error(y_test, predictions)

r2 = r2_score(y_test, predictions)

print("Mean Absolute Error:", round(mae, 2))

print("R2 Score:", round(r2, 2))

mae = mean_absolute_error(y_test, predictions)

r2 = r2_score(y_test, predictions)

print("Mean Absolute Error:", round(mae, 2))

print("R2 Score:", round(r2, 2))

plt.figure(figsize=(8, 5))

plt.scatter(y_test, predictions)

plt.plot(

    [y_test.min(), y_test.max()],

    [y_test.min(), y_test.max()],

    linestyle="--"

)

plt.title("Actual vs Predicted Meal Sales")

plt.xlabel("Actual Meals Sold")

plt.ylabel("Predicted Meals Sold")

plt.savefig("visualizations/actual_vs_predicted.png")

plt.show()

print("\n===== CAMPUS MEAL DEMAND ANALYSIS =====")

print("Total Meals Prepared:", total_prepared)

print("Total Meals Sold:", total_sold)

print("Total Remaining Meals:", total_remaining)

print("Total Revenue (NGN):", total_revenue)

print("Most Popular Food:", popular_food.idxmax())

print("Highest Demand Period:", meal_demand.idxmax())

print("Food Wastage Percentage:", round(wastage_percentage, 2), "%")

print("\n===== MODEL PERFORMANCE =====")

print("MAE:", round(mae, 2))

print("R2 Score:", round(r2, 2))
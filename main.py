import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

print("===================================")
print(" CAR MILEAGE PREDICTION SYSTEM ")
print("===================================")

# Read CSV file
df = pd.read_csv("car_mileage_data.csv")

# Display dataset
print("\nCar Mileage Dataset\n")
print(df)

# Input features
X = df[['Engine', 'Weight', 'Horsepower']]

# Output
y = df['Mileage']

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

print("\nModel trained successfully!\n")

score = model.score(X, y)
print("\nModel Accuracy:", round(score * 100, 2), "%")

# User input
engine = float(input("Enter Engine CC: "))
weight = float(input("Enter Car Weight: "))
horsepower = float(input("Enter Horsepower: "))

# Prediction
prediction = model.predict([[engine, weight, horsepower]])

with open("result.txt", "w") as file:
    file.write("Predicted Mileage: " + str(round(prediction[0], 2)) + " km/l")

# Output result
print("\nPredicted Car Mileage:", round(prediction[0], 2), "km/l")

# Graph
plt.scatter(df['Engine'], df['Mileage'])

plt.xlabel("Engine CC")
plt.ylabel("Mileage")
plt.title("Engine vs Mileage")

plt.show()

#Bar graph
plt.figure()

plt.bar(df['Engine'], df['Mileage'])

plt.xlabel("Engine CC")
plt.ylabel("Mileage")
plt.title("Engine vs Mileage (Bar Graph)")

plt.show()

# Pie Chart
labels = ['Low Engine', 'Medium Engine', 'High Engine']
sizes = [5, 5, 5]

plt.figure()

plt.pie(sizes, labels=labels, autopct='%1.1f%%')

plt.title("Engine Category Distribution")

plt.show()
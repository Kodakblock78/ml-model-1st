# ===============================
# Simple Linear Regression Example
# ===============================

# Step 1: Import libraries
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Step 2: Create example dataset
# (Hours studied vs Exam score)
data = {
    'Hours_Studied': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Exam_Score': [35, 40, 50, 55, 65, 70, 75, 80, 85, 90]
}
df = pd.DataFrame(data)

# Step 3: Define features (X) and target (y)
X = df[['Hours_Studied']]   # Independent variable(s)
y = df['Exam_Score']        # Dependent variable

# Step 4: Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 6: Make predictions
y_pred = model.predict(X_test)

# Step 7: Evaluate model performance
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Step 8: Predict a new value
new_hours = np.array([[7.5]])  # 7.5 hours studied
predicted_score = model.predict(new_hours)
print("Predicted exam score for 7.5 hours studied:", predicted_score[0])

# Step 9: Visualize the regression line
plt.scatter(X, y, color='blue', label='Actual data')
plt.plot(X, model.predict(X), color='red', label='Regression line')
plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.title('Simple Linear Regression')
plt.legend()
plt.show()

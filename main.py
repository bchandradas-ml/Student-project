import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
df = pd.read_csv('data.csv')
print('=== First 5 Rows ===')
print(df.head())
print('\n=== Dataset Info ===')
print(df.info())
print('\n=== Summary Statistics ===')
print(df.describe())
plt.figure(figsize=(8, 5))
plt.scatter(df['study_hours'], df['final_score'],
            color='purple', s=80, alpha=0.7)
plt.xlabel('Study Hours Per Day')
plt.ylabel('Final Score')
plt.title('Study Hours vs Final Score')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('chart1_study_hours.png')   # saves image to your folder
plt.show()
X = df[['study_hours', 'attendance', 'previous_score']]
y = df['final_score']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print('R2 Score :', round(r2_score(y_test, y_pred), 3))

print('MSE      :', round(mean_squared_error(y_test, y_pred), 3))

new_student = pd.DataFrame({
    'study_hours'    : [4],
    'attendance'     : [85],
    'previous_score' : [75]
})
predicted = model.predict(new_student)

print('\nPredicted final score:', round(predicted[0], 2))
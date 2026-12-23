#Importing the Required Libraries
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
#Creating the Sample Data using NumPy array's
x = np.array([[500],[1000],[1500],[2000],[2500]])
y = np.array([22,32,54,61,85])
#Assigning the model variable with LinearRegression class from Sklearn
model = LinearRegression()
model.fit(x,y)
#Making an Prediction
prediction = model.predict([[3000]])
print(prediction)
#Learning Parameters
print(model.coef_)
print(model.intercept_)
#Visualing the Data
sns.scatterplot(x=x.ravel(),y=y,label="Actual Data")
plt.plot(x.ravel(),model.predict(x),color="red",label="Regression Line")
plt.xlabel("House size (sq.ft)")
plt.ylabel("Price (₹ lakhs)")
plt.scatter(3000,prediction[0],color="green",label="Prediction Point")
plt.legend()
plt.show()
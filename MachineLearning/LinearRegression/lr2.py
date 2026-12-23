#Importing the libraries
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
#Creating the Data in this example we are creating the data using NumPy
x = np.array([[500],[1000],[1500],[2000],[2500]])
y = np.array([20,35,50,65,80])
#Assiging the model Variable with LinearRegression class from Sklearn
model = LinearRegression()
model.fit(x,y)
#Making an Prediction
prediction = model.predict([[3000]])
print(prediction)
#Learning parameters
print(model.coef_)
print(model.intercept_)
#Visualizing the Data
sns.scatterplot(x=x.ravel(),y=y,label="Actal Data")
plt.plot(x.ravel(),model.predict(x),color="green",label="RegressionLine")
plt.xlabel("House Size(sq.ft)")
plt.ylabel("Price(₹ lakhs)")
plt.scatter(3000, prediction[0],color="red",label="Predicted Price")
plt.legend()
plt.show()
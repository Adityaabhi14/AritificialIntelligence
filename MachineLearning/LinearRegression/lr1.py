#Import the required libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import seaborn as sns
#Create the data in this example we are using NumPy for creating the sample Data
x = np.array([[1],[2],[3],[4],[5]])
y = np.array([10,20,30,40,50])
#Assigning the model variable with the LinearRegression Function
model = LinearRegression()
model.fit(x,y)
#Making the Prediction
prediction = model.predict([[6]])
print(prediction)
#Viewing the learned Parameters
print(model.coef_) #Weight or Slope
print(model.intercept_) #Bias or intercept
#visualizing the Data
sns.scatterplot(x=x.ravel(),y=y,label="Actual Data")
plt.plot(x.ravel(),model.predict(x),color="red",label="RegressionLine")
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.legend()
plt.show()

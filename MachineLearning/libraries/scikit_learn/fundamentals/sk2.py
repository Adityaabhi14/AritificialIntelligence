import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

def main():
    #Prepare Experience(years) and Annual salary(₹ lakhs)
    X = np.array([
        [1],
        [2],
        [3],
        [4],
        [5],
        [6],
        [7],
        [8]
    ])
    y = np.array([3.2,4.1,4.8,6.0,6.9,7.8,8.5,9.7])

    #Print the shapes
    print(np.shape(X))
    print(np.shape(y))

    #Initialize and train a LinearRegression Model
    model = LinearRegression()
    model.fit(X,y)

    # Predicting the value
    experience_predict = np.array([[4.5],[6.5],[9]])
    predicted_value = model.predict(experience_predict)

    # Displaying the results
    for experience, salary in zip(
        experience_predict.ravel(), predicted_value
    ):
        print(f"{experience} years: ₹{salary:.2f} lakhs")
    print(f"Coefficient: {model.coef_[0]:.4f}")
    print(f"Intercept: {model.intercept_:.4f}")

    #Visualizing the data
    sns.scatterplot(x=X.ravel(),y=y,label="Actual Data")
    plt.plot(X.ravel(),model.predict(X),label="RegressionLine",color="blue")
    plt.xlabel("Experience (years)")
    plt.ylabel("Annual salary (₹ lakhs)")
    plt.scatter(experience_predict.ravel(),predicted_value,label="Predicted Values",color="green")
    plt.legend()
    plt.show()

# calling the main function
if __name__ == "__main__":
    main()
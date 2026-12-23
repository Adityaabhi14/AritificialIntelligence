# Importing libraries
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression


def main():
    # Prepare features and target
    X = np.array([
        [1000],
        [1500],
        [2000],
        [2500],
        [3000]
    ])
    y = np.array([30, 45, 60, 75, 90])

    # Initialize and train the model
    model = LinearRegression()
    model.fit(X, y)

    # Predict the price of a new house
    new_house = np.array([[1800]])
    predicted_price = model.predict(new_house)

    # Displaying the results
    print(f"Predicted price:₹{predicted_price[0]:.2f} lakhs")
    print(f"Coefficient:{model.coef_[0]:.4f}")
    print(f"Intercept: {model.intercept_:.2f}")

    # Visualizing the data
    sns.scatterplot(x=X.ravel(), y=y, label="Actual Data")
    plt.plot(X.ravel(), model.predict(X), label="Regression Line", color="blue")
    plt.xlabel("House size (sq. ft.)")
    plt.ylabel("Price (₹ lakhs)")
    plt.scatter(1800, predicted_price[0], color="green", label="Predicted Price")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

data = pd.read_csv("housing.csv")


class HousingData:
    def __init__(self, file_path):
        self.model1 = None
        self.x = None
        self.y = None
        self.X_train = None
        self.Y_train = None
        self.X_test = None
        self.Y_test = None
        self.y_predict = None
        self.data = pd.read_csv(file_path)
        self.get_data_info()
        self.remove_empty_data()
        self.recheck_new_shape()
        self.get_house_price_stats()
        self.set_x_parameter()
        self.set_y_parameter()
        self.display_x_y_params()
        self.split_paremeters()
        self.Model1()
        self.check_metrics()
        self.Model2()
        self.check_metrics()

    def get_data_info(self):
        print("This is the data's shape", data.shape)
        print("THis is the given rows", data.shape[0])
        print("This is the given number of columns of the dataSet", len(data.columns))
        print(
            "This is the given number of columns with empty data", data.isnull().sum()
        )

    def remove_empty_data(self):
        self.data = self.data.dropna()
        print(
            f"The total number of empty data set is given as,${self.data.isnull().sum()}"
        )

    def recheck_new_shape(self):
        new_shape = self.data.shape
        print(f"The new shape of the data object is given as: ${new_shape}")

    def get_house_price_stats(self):
        current_stats = self.data["median_house_value"].describe()
        print(f"\nHouse Price Statistics")
        print(current_stats)

    def set_x_parameter(self):
        # here we want to omit the median_house_value and ocean proximity
        self.data = pd.get_dummies(
            self.data, columns=["ocean_proximity"], drop_first=True
        )
        self.x = self.data.drop(columns=["median_house_value"], axis=1)

    def set_y_parameter(self):
        # Here we want to set the y parameter to be equals to the median_house_value
        self.y = self.data["median_house_value"]

    def display_x_y_params(self):
        # Print the X and Y parameters to the screen
        print(
            f"The x parameter shape is given as ${self.x.shape}: The y parameter shape is given as {self.y.shape}"
        )

    def split_paremeters(self):
        # here we split the data into training and test data : x_train,x_test,y_train,y_test
        self.X_train, self.X_test, self.Y_train, self.Y_test = train_test_split(
            self.x, self.y, test_size=0.2, random_state=32
        )
        print(f"Training Set for X :{self.X_train.shape}")
        print(f"Training Set for Y :{self.Y_train.shape}")

    def Model1(self):
        # This makes use of the linear regression model
        self.model1 = LinearRegression()
        self.model1.fit(self.X_train, self.Y_train)
        print("Model trained successfully ......")
        self.y_predict = self.model1.predict(self.X_test)
        print(self.y_predict)
        print(f"Made a prediction on {len(self.y_predict)} houses")

    def Model2(self):
        print("\nTraining Random Forest model...")
        self.model2 = RandomForestRegressor(n_estimators=300, random_state=42)
        self.model2.fit(self.X_train, self.Y_train)
        print("✅ Random Forest trained!")
        self.y_predict = self.model2.predict(self.X_test)
        print(self.y_predict)
        print(f"Made a prediction on {len(self.y_predict)} house ")

    def check_metrics(self):
        mae = mean_absolute_error(self.Y_test, self.y_predict)
        rmse = np.sqrt(mean_squared_error(self.Y_test, self.y_predict))
        r2 = r2_score(self.Y_test, self.y_predict)
        print("\n" + "=" * 50)
        print("MODEL PERFORMANCE")
        print("=" * 50)
        print(f"Mean Absolute Error: ${mae:,.2f}")
        print(f"Root Mean Squared Error: ${rmse:,.2f}")
        print(f"R² Score: {r2:.4f}")
        print("\nWhat this means:")
        print(f"- On average, predictions are off by ${mae:,.2f}")
        print(f"- Model explains {r2*100:.2f}% of price variation")


HousingData("housing.csv")
